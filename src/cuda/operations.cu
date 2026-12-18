#include <pernix/cuda/device.hpp>
#include <pernix/detail/codec_contract.hpp>
#include <pernix/detail/layout.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#ifndef PERNIX_CUDA_MIN_COMPUTE_CAPABILITY
#define PERNIX_CUDA_MIN_COMPUTE_CAPABILITY 61
#endif

namespace pernix::cuda {
namespace {
constexpr unsigned threads_per_block = 256;
constexpr unsigned max_grid_x = 65535;

Status runtime_status(const cudaError_t error) noexcept {
    return error == cudaSuccess ? Status{} : Status{StatusCode::RuntimeFailure, error};
}

bool valid_rounding(const RoundingMode mode) noexcept {
    return mode == RoundingMode::NearestEven || mode == RoundingMode::Downward ||
           mode == RoundingMode::Upward || mode == RoundingMode::TowardZero;
}

bool valid_scale(const float value) noexcept { return std::isfinite(value) && value > 0.0F; }
bool valid_scale(const double value) noexcept { return std::isfinite(value) && value > 0.0; }
bool valid_block_bytes(const unsigned bytes) noexcept { return ::pernix::detail::is_valid_block_size(bytes); }
std::size_t codec_values_per_block(const unsigned bits, const unsigned bytes) noexcept {
    return static_cast<std::size_t>(::pernix::detail::elements_per_block(static_cast<u8>(bits), bytes));
}

Status validate_execution(const Execution& execution) noexcept {
    if (!execution.initialized() || execution.device_ordinal() < 0)
        return {StatusCode::InvalidDevice, cudaErrorInvalidDevice};
    int current = -1;
    const auto error = cudaGetDevice(&current);
    if (error != cudaSuccess) return {StatusCode::DeviceUnavailable, error};
    if (current != execution.device_ordinal()) return {StatusCode::InvalidDevice, cudaErrorInvalidDevice};
    return {};
}

bool aligned(const void* pointer, const std::size_t alignment) noexcept {
    return pointer == nullptr || (reinterpret_cast<std::uintptr_t>(pointer) % alignment) == 0;
}

bool checked_multiply(const std::size_t a, const std::size_t b, std::size_t& result) noexcept {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) return false;
    result = a * b;
    return true;
}

unsigned grid_size(const std::size_t count) noexcept {
    const auto needed = count / threads_per_block + (count % threads_per_block != 0 ? 1U : 0U);
    return static_cast<unsigned>(std::min<std::size_t>(needed, max_grid_x));
}

unsigned grid_size_warps(const std::size_t warp_tasks) noexcept {
    constexpr std::size_t warps_per_block = threads_per_block / 32U;
    const auto needed = warp_tasks / warps_per_block + (warp_tasks % warps_per_block != 0 ? 1U : 0U);
    return static_cast<unsigned>(std::min<std::size_t>(needed, max_grid_x));
}

Status launch_status() noexcept {
    // Peek leaves the caller's CUDA last-error state intact. A prior asynchronous
    // failure can therefore also be reported here; completion errors are reported
    // by synchronize() on the operation's stream.
    return runtime_status(cudaPeekAtLastError());
}

template <typename T>
__device__ T multiply_round(const T a, const T b, const RoundingMode mode);

template <>
__device__ float multiply_round(const float a, const float b, const RoundingMode mode) {
    switch (mode) {
        case RoundingMode::NearestEven: return __fmul_rn(a, b);
        case RoundingMode::Downward: return __fmul_rd(a, b);
        case RoundingMode::Upward: return __fmul_ru(a, b);
        case RoundingMode::TowardZero: return __fmul_rz(a, b);
    }
    return __fmul_rn(a, b);
}

template <>
__device__ double multiply_round(const double a, const double b, const RoundingMode mode) {
    switch (mode) {
        case RoundingMode::NearestEven: return __dmul_rn(a, b);
        case RoundingMode::Downward: return __dmul_rd(a, b);
        case RoundingMode::Upward: return __dmul_ru(a, b);
        case RoundingMode::TowardZero: return __dmul_rz(a, b);
    }
    return __dmul_rn(a, b);
}

__device__ int convert_round(const float value, const RoundingMode mode) {
    switch (mode) {
        case RoundingMode::NearestEven: return __float2int_rn(value);
        case RoundingMode::Downward: return __float2int_rd(value);
        case RoundingMode::Upward: return __float2int_ru(value);
        case RoundingMode::TowardZero: return __float2int_rz(value);
    }
    return __float2int_rn(value);
}

__device__ int convert_round(const double value, const RoundingMode mode) {
    switch (mode) {
        case RoundingMode::NearestEven: return __double2int_rn(value);
        case RoundingMode::Downward: return __double2int_rd(value);
        case RoundingMode::Upward: return __double2int_ru(value);
        case RoundingMode::TowardZero: return __double2int_rz(value);
    }
    return __double2int_rn(value);
}

template <typename T, unsigned Bits>
__device__ std::int32_t quantize_value(const T value, const T inverse_scale, const RoundingMode mode) {
    const T scaled = multiply_round(value, inverse_scale, mode);
    if (isnan(scaled)) return 0;
    constexpr std::int64_t lower_i = ::pernix::detail::codec_contract::signed_minimum(Bits);
    constexpr std::int64_t upper_i = ::pernix::detail::codec_contract::signed_maximum(Bits);
    const double scaled_exact = static_cast<double>(scaled);
    if (scaled_exact <= static_cast<double>(lower_i)) return static_cast<std::int32_t>(lower_i);
    if (scaled_exact >= static_cast<double>(upper_i)) return static_cast<std::int32_t>(upper_i);
    return static_cast<std::int32_t>(convert_round(scaled, mode));
}

template <typename T, unsigned Bits>
__global__ void quantize_kernel(const T* input, std::int32_t* output, std::size_t count, T inverse_scale,
                                RoundingMode mode) {
    std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    while (index < count) {
        output[index] = quantize_value<T, Bits>(input[index], inverse_scale, mode);
        if (stride > static_cast<std::size_t>(-1) - index) break;
        index += stride;
    }
}

template <typename FloatT>
__device__ FloatT signed_to_float(const std::int32_t value, const RoundingMode mode);
template <>
__device__ float signed_to_float(const std::int32_t value, const RoundingMode mode) {
    switch (mode) {
        case RoundingMode::NearestEven: return __int2float_rn(value);
        case RoundingMode::Downward: return __int2float_rd(value);
        case RoundingMode::Upward: return __int2float_ru(value);
        case RoundingMode::TowardZero: return __int2float_rz(value);
    }
    return __int2float_rn(value);
}
template <>
__device__ double signed_to_float(const std::int32_t value, const RoundingMode) { return static_cast<double>(value); }

template <typename FloatT>
__device__ FloatT unsigned_to_float(const std::uint32_t value, const RoundingMode mode);
template <>
__device__ float unsigned_to_float(const std::uint32_t value, const RoundingMode mode) {
    switch (mode) {
        case RoundingMode::NearestEven: return __uint2float_rn(value);
        case RoundingMode::Downward: return __uint2float_rd(value);
        case RoundingMode::Upward: return __uint2float_ru(value);
        case RoundingMode::TowardZero: return __uint2float_rz(value);
    }
    return __uint2float_rn(value);
}
template <>
__device__ double unsigned_to_float(const std::uint32_t value, const RoundingMode) { return static_cast<double>(value); }

template <typename FloatT>
__device__ FloatT dequantize_value(const std::uint32_t raw, const bool signed_values, const unsigned bits,
                                   const FloatT scale, const RoundingMode mode) {
    const std::int32_t signed_value = ::pernix::detail::codec_contract::sign_extend(raw, bits);
    const FloatT value = signed_values ? signed_to_float<FloatT>(signed_value, mode)
                                       : unsigned_to_float<FloatT>(raw, mode);
    return multiply_round(value, scale, mode);
}

template <typename InT, typename OutT>
__global__ void dequantize_kernel(const InT* input, OutT* output, std::size_t count, OutT scale,
                                  unsigned bits, bool signed_values, RoundingMode mode) {
    std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    while (index < count) {
        std::uint32_t raw = 0;
        if constexpr (std::is_same_v<InT, std::int32_t>) raw = static_cast<std::uint32_t>(input[index]);
        else raw = input[index];
        output[index] = dequantize_value<OutT>(raw, signed_values, bits, scale, mode);
        if (stride > static_cast<std::size_t>(-1) - index) break;
        index += stride;
    }
}

__host__ __device__ constexpr std::uint64_t low_mask(const unsigned width) {
    return ::pernix::detail::codec_contract::raw_mask(width);
}

template <typename InT>
struct RawInputReader {
    const InT* input;
    std::size_t base;

    __device__ std::uint32_t operator()(const std::size_t local_index) const {
        return static_cast<std::uint32_t>(input[base + local_index]);
    }
};

template <typename FloatT, unsigned Bits>
struct QuantizedInputReader {
    const FloatT* input;
    std::size_t base;
    FloatT inverse_scale;
    RoundingMode rounding;

    __device__ std::uint32_t operator()(const std::size_t local_index) const {
        return static_cast<std::uint32_t>(quantize_value<FloatT, Bits>(input[base + local_index], inverse_scale, rounding));
    }
};

template <unsigned Bits, typename Reader>
__device__ std::uint32_t assemble_output_word(const Reader reader, const std::size_t values_per_block,
                                              const std::size_t local_word) {
    const std::uint64_t word_begin = static_cast<std::uint64_t>(local_word) * 32U;
    const std::uint64_t word_end = word_begin + 32U;
    const std::uint64_t valid_end = static_cast<std::uint64_t>(values_per_block) * Bits;
    const std::uint64_t first_value = word_begin / Bits;
    constexpr unsigned max_intersecting_fields = (Bits + 30U) / Bits + 1U;
    std::uint32_t assembled = 0;

    // Include a partially overlapping first field: an unaligned 32-bit word can
    // intersect one more field than ceil(32 / Bits).
    for (unsigned part = 0; part < max_intersecting_fields; ++part) {
        const std::uint64_t value_index = first_value + part;
        if (value_index >= values_per_block) break;
        const std::uint64_t field_begin = value_index * Bits;
        const std::uint64_t field_end = field_begin + Bits;
        const std::uint64_t overlap_begin = field_begin > word_begin ? field_begin : word_begin;
        std::uint64_t overlap_end = field_end < word_end ? field_end : word_end;
        if (overlap_end > valid_end) overlap_end = valid_end;
        if (overlap_end <= overlap_begin) continue;

        const std::uint32_t raw = reader(static_cast<std::size_t>(value_index));
        const unsigned source_shift = static_cast<unsigned>(overlap_begin - field_begin);
        const unsigned fragment_bits = static_cast<unsigned>(overlap_end - overlap_begin);
        const std::uint32_t fragment = static_cast<std::uint32_t>(
            (static_cast<std::uint64_t>(raw) >> source_shift) & low_mask(fragment_bits));
        assembled |= fragment << static_cast<unsigned>(overlap_begin - word_begin);
    }
    return assembled;
}

__device__ void store_output_word(std::uint8_t* output, std::size_t byte_offset,
                                  std::uint32_t word, bool aligned_output);

__device__ void store_output_word(std::uint8_t* output, const std::size_t byte_offset,
                                  const std::uint32_t word, const bool aligned_output) {
    if (aligned_output) {
        reinterpret_cast<std::uint32_t*>(output)[byte_offset / sizeof(std::uint32_t)] = word;
    } else {
        output[byte_offset + 0U] = static_cast<std::uint8_t>(word);
        output[byte_offset + 1U] = static_cast<std::uint8_t>(word >> 8U);
        output[byte_offset + 2U] = static_cast<std::uint8_t>(word >> 16U);
        output[byte_offset + 3U] = static_cast<std::uint8_t>(word >> 24U);
    }
}

template <unsigned Bits, typename InT>
__global__ void pack_kernel(const InT* input, std::size_t values_per_block, std::uint8_t* output,
                            std::size_t block_bytes, std::size_t total_words, bool aligned_output) {
    std::size_t word_index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const std::size_t words_per_codec = block_bytes / sizeof(std::uint32_t);
    while (word_index < total_words) {
        const std::size_t codec = word_index / words_per_codec;
        const std::size_t local_word = word_index - codec * words_per_codec;
        const auto reader = RawInputReader<InT>{input, codec * values_per_block};
        const auto word = assemble_output_word<Bits>(reader, values_per_block, local_word);
        store_output_word(output, codec * block_bytes + local_word * sizeof(std::uint32_t), word, aligned_output);
        if (stride > static_cast<std::size_t>(-1) - word_index) break;
        word_index += stride;
    }
}

template <unsigned Bits, typename FloatT>
__global__ void fused_compress_kernel(const FloatT* input, FloatT inverse_scale, RoundingMode rounding,
                                      std::size_t values_per_block, std::uint8_t* output,
                                      std::size_t block_bytes, std::size_t total_words, bool aligned_output) {
    std::size_t word_index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const std::size_t words_per_codec = block_bytes / sizeof(std::uint32_t);
    while (word_index < total_words) {
        const std::size_t codec = word_index / words_per_codec;
        const std::size_t local_word = word_index - codec * words_per_codec;
        const auto reader = QuantizedInputReader<FloatT, Bits>{input, codec * values_per_block, inverse_scale, rounding};
        const auto word = assemble_output_word<Bits>(reader, values_per_block, local_word);
        store_output_word(output, codec * block_bytes + local_word * sizeof(std::uint32_t), word, aligned_output);
        if (stride > static_cast<std::size_t>(-1) - word_index) break;
        word_index += stride;
    }
}

template <unsigned Bits>
__device__ std::uint32_t extract_field(const std::uint8_t* input, const std::size_t local_index) {
    if constexpr (Bits == 8) {
        return input[local_index];
    } else if constexpr (Bits == 16) {
        const std::size_t offset = local_index * 2U;
        return static_cast<std::uint32_t>(input[offset]) |
               (static_cast<std::uint32_t>(input[offset + 1U]) << 8U);
    } else if constexpr (Bits == 24) {
        const std::size_t offset = local_index * 3U;
        return static_cast<std::uint32_t>(input[offset]) |
               (static_cast<std::uint32_t>(input[offset + 1U]) << 8U) |
               (static_cast<std::uint32_t>(input[offset + 2U]) << 16U);
    } else if constexpr (Bits == 32) {
        const std::size_t offset = local_index * 4U;
        return static_cast<std::uint32_t>(input[offset]) |
               (static_cast<std::uint32_t>(input[offset + 1U]) << 8U) |
               (static_cast<std::uint32_t>(input[offset + 2U]) << 16U) |
               (static_cast<std::uint32_t>(input[offset + 3U]) << 24U);
    }
    const std::size_t bit_position = local_index * Bits;
    const std::size_t byte_position = bit_position / 8U;
    const unsigned bit_shift = static_cast<unsigned>(bit_position % 8U);
    const unsigned byte_count = (bit_shift + Bits + 7U) / 8U;
    std::uint64_t window = 0;
    // Every local index is below floor(block_bytes * 8 / Bits), so this exact
    // field window is wholly within its codec block, including the final value.
    for (unsigned byte = 0; byte < byte_count; ++byte)
        window |= static_cast<std::uint64_t>(input[byte_position + byte]) << (byte * 8U);
    return static_cast<std::uint32_t>((window >> bit_shift) & low_mask(Bits));
}

template <typename InT>
__global__ void pack_binary_warp_kernel(const InT* input, const std::size_t values_per_block,
                                       std::uint8_t* output, const std::size_t block_bytes,
                                       const std::size_t groups_per_codec, const std::size_t total_groups,
                                       const bool aligned_output) {
    const std::size_t warp_index = static_cast<std::size_t>(blockIdx.x) * (blockDim.x / 32U) + threadIdx.x / 32U;
    const std::size_t warp_stride = static_cast<std::size_t>(gridDim.x) * (blockDim.x / 32U);
    const unsigned lane = threadIdx.x & 31U;
    for (std::size_t task = warp_index; task < total_groups; task += warp_stride) {
        const std::size_t codec = task / groups_per_codec;
        const std::size_t group = task - codec * groups_per_codec;
        const std::size_t local_base = group * 32U;
        const unsigned active = static_cast<unsigned>(
            values_per_block - local_base < 32U ? values_per_block - local_base : 32U);
        const std::uint32_t raw = lane < active
            ? static_cast<std::uint32_t>(input[codec * values_per_block + local_base + lane]) : 0U;
        const auto packed = __ballot_sync(0xffffffffU, (raw & 1U) != 0U);
        if (lane == 0U)
            store_output_word(output, codec * block_bytes + group * sizeof(std::uint32_t), packed, aligned_output);
        if (warp_stride > static_cast<std::size_t>(-1) - task) break;
    }
}

template <typename FloatT>
__global__ void fused_compress_binary_warp_kernel(const FloatT* input, const FloatT inverse_scale,
                                                  const RoundingMode rounding,
                                                  const std::size_t values_per_block, std::uint8_t* output,
                                                  const std::size_t block_bytes,
                                                  const std::size_t groups_per_codec,
                                                  const std::size_t total_groups,
                                                  const bool aligned_output) {
    const std::size_t warp_index = static_cast<std::size_t>(blockIdx.x) * (blockDim.x / 32U) + threadIdx.x / 32U;
    const std::size_t warp_stride = static_cast<std::size_t>(gridDim.x) * (blockDim.x / 32U);
    const unsigned lane = threadIdx.x & 31U;
    for (std::size_t task = warp_index; task < total_groups; task += warp_stride) {
        const std::size_t codec = task / groups_per_codec;
        const std::size_t group = task - codec * groups_per_codec;
        const std::size_t local_base = group * 32U;
        const unsigned active = static_cast<unsigned>(
            values_per_block - local_base < 32U ? values_per_block - local_base : 32U);
        const std::uint32_t quantized = lane < active
            ? static_cast<std::uint32_t>(quantize_value<FloatT, 1>(
                  input[codec * values_per_block + local_base + lane], inverse_scale, rounding))
            : 0U;
        const auto packed = __ballot_sync(0xffffffffU, (quantized & 1U) != 0U);
        if (lane == 0U)
            store_output_word(output, codec * block_bytes + group * sizeof(std::uint32_t), packed, aligned_output);
        if (warp_stride > static_cast<std::size_t>(-1) - task) break;
    }
}

template <unsigned Bits>
__global__ void unpack_kernel(const std::uint8_t* input, std::size_t block_bytes,
                              std::size_t values_per_block, std::size_t blocks,
                              std::uint32_t* output, std::size_t count) {
    std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    while (index < count) {
        const std::size_t codec = index / values_per_block;
        const std::size_t local = index - codec * values_per_block;
        const std::uint8_t* source = input + codec * block_bytes;
        output[index] = extract_field<Bits>(source, local);
        if (stride > static_cast<std::size_t>(-1) - index) break;
        index += stride;
    }
    (void)blocks;
}

template <unsigned Bits, typename FloatT>
__global__ void fused_decompress_kernel(const std::uint8_t* input, FloatT scale, bool signed_values,
                                        RoundingMode rounding, FloatT* output, std::size_t block_bytes,
                                        std::size_t values_per_block, std::size_t count) {
    std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    while (index < count) {
        const std::size_t codec = index / values_per_block;
        const std::size_t local = index - codec * values_per_block;
        const auto raw = extract_field<Bits>(input + codec * block_bytes, local);
        output[index] = dequantize_value<FloatT>(raw, signed_values, Bits, scale, rounding);
        if (stride > static_cast<std::size_t>(-1) - index) break;
        index += stride;
    }
}

template <unsigned Bits, typename T>
Status launch_quantize(const T* input, std::size_t count, T inverse, std::int32_t* output,
                       RoundingMode mode, const Execution& execution) noexcept {
    if (count == 0) return {};
    quantize_kernel<T, Bits><<<grid_size(count), threads_per_block, 0, execution.stream()>>>(input, output, count, inverse, mode);
    return launch_status();
}

template <typename T>
Status dispatch_quantize(const unsigned bits, const T* input, std::size_t count, T inverse, std::int32_t* output,
                         RoundingMode mode, const Execution& execution) noexcept {
    if (count == 0) return {};
    switch (bits) {
            case 1: return launch_quantize<1>(input, count, inverse, output, mode, execution);
            case 2: return launch_quantize<2>(input, count, inverse, output, mode, execution);
            case 3: return launch_quantize<3>(input, count, inverse, output, mode, execution);
            case 4: return launch_quantize<4>(input, count, inverse, output, mode, execution);
            case 5: return launch_quantize<5>(input, count, inverse, output, mode, execution);
            case 6: return launch_quantize<6>(input, count, inverse, output, mode, execution);
            case 7: return launch_quantize<7>(input, count, inverse, output, mode, execution);
            case 8: return launch_quantize<8>(input, count, inverse, output, mode, execution);
            case 9: return launch_quantize<9>(input, count, inverse, output, mode, execution);
            case 10: return launch_quantize<10>(input, count, inverse, output, mode, execution);
            case 11: return launch_quantize<11>(input, count, inverse, output, mode, execution);
            case 12: return launch_quantize<12>(input, count, inverse, output, mode, execution);
            case 13: return launch_quantize<13>(input, count, inverse, output, mode, execution);
            case 14: return launch_quantize<14>(input, count, inverse, output, mode, execution);
            case 15: return launch_quantize<15>(input, count, inverse, output, mode, execution);
            case 16: return launch_quantize<16>(input, count, inverse, output, mode, execution);
            case 17: return launch_quantize<17>(input, count, inverse, output, mode, execution);
            case 18: return launch_quantize<18>(input, count, inverse, output, mode, execution);
            case 19: return launch_quantize<19>(input, count, inverse, output, mode, execution);
            case 20: return launch_quantize<20>(input, count, inverse, output, mode, execution);
            case 21: return launch_quantize<21>(input, count, inverse, output, mode, execution);
            case 22: return launch_quantize<22>(input, count, inverse, output, mode, execution);
            case 23: return launch_quantize<23>(input, count, inverse, output, mode, execution);
            case 24: return launch_quantize<24>(input, count, inverse, output, mode, execution);
            case 25: return launch_quantize<25>(input, count, inverse, output, mode, execution);
            case 26: return launch_quantize<26>(input, count, inverse, output, mode, execution);
            case 27: return launch_quantize<27>(input, count, inverse, output, mode, execution);
            case 28: return launch_quantize<28>(input, count, inverse, output, mode, execution);
            case 29: return launch_quantize<29>(input, count, inverse, output, mode, execution);
            case 30: return launch_quantize<30>(input, count, inverse, output, mode, execution);
            case 31: return launch_quantize<31>(input, count, inverse, output, mode, execution);
            case 32: return launch_quantize<32>(input, count, inverse, output, mode, execution);
            default: return {StatusCode::UnsupportedBitWidth, cudaSuccess};
    }
    return {StatusCode::UnsupportedBitWidth, cudaSuccess};
}

template <unsigned Bits, typename InT>
Status launch_pack(const InT* input, std::size_t count, std::uint8_t* output, unsigned block_bytes,
                   const Execution& execution) noexcept {
    if (count == 0) return {};
    const std::size_t per_block = codec_values_per_block(Bits, block_bytes);
    const std::size_t blocks = count / per_block;
    const bool aligned_output = (reinterpret_cast<std::uintptr_t>(output) % alignof(std::uint32_t)) == 0;
    if constexpr (Bits == 1) {
        const std::size_t groups_per_codec = per_block / 32U + (per_block % 32U != 0U ? 1U : 0U);
        const std::size_t total_groups = blocks * groups_per_codec;
        pack_binary_warp_kernel<InT><<<grid_size_warps(total_groups), threads_per_block, 0, execution.stream()>>>(
            input, per_block, output, block_bytes, groups_per_codec, total_groups, aligned_output);
    } else {
        const std::size_t words_per_codec = block_bytes / sizeof(std::uint32_t);
        const std::size_t total_words = blocks * words_per_codec;
        pack_kernel<Bits, InT><<<grid_size(total_words), threads_per_block, 0, execution.stream()>>>(
            input, per_block, output, block_bytes, total_words, aligned_output);
    }
    return launch_status();
}

template <unsigned Bits, typename FloatT>
Status launch_fused_compress(const FloatT* input, const std::size_t count, const FloatT inverse_scale,
                             std::uint8_t* output, const unsigned block_bytes, const RoundingMode rounding,
                             const Execution& execution) noexcept {
    if (count == 0) return {};
    const std::size_t per_block = codec_values_per_block(Bits, block_bytes);
    const std::size_t blocks = count / per_block;
    const bool aligned_output = (reinterpret_cast<std::uintptr_t>(output) % alignof(std::uint32_t)) == 0;
    if constexpr (Bits == 1) {
        const std::size_t groups_per_codec = per_block / 32U + (per_block % 32U != 0U ? 1U : 0U);
        const std::size_t total_groups = blocks * groups_per_codec;
        fused_compress_binary_warp_kernel<FloatT><<<grid_size_warps(total_groups), threads_per_block, 0, execution.stream()>>>(
            input, inverse_scale, rounding, per_block, output, block_bytes,
            groups_per_codec, total_groups, aligned_output);
    } else {
        const std::size_t words_per_codec = block_bytes / sizeof(std::uint32_t);
        const std::size_t total_words = blocks * words_per_codec;
        fused_compress_kernel<Bits, FloatT><<<grid_size(total_words), threads_per_block, 0, execution.stream()>>>(
            input, inverse_scale, rounding, per_block, output, block_bytes, total_words, aligned_output);
    }
    return launch_status();
}

template <typename FloatT>
Status dispatch_fused_compress(const unsigned bits, const FloatT* input, const std::size_t count,
                               const FloatT inverse_scale, std::uint8_t* output, const unsigned block_bytes,
                               const RoundingMode rounding, const Execution& execution) noexcept {
#define PERNIX_FUSED_COMPRESS_CASE(Bits) \
    case Bits: return launch_fused_compress<Bits, FloatT>(input, count, inverse_scale, output, block_bytes, rounding, execution)
    switch (bits) {
        PERNIX_FUSED_COMPRESS_CASE(1); PERNIX_FUSED_COMPRESS_CASE(2); PERNIX_FUSED_COMPRESS_CASE(3);
        PERNIX_FUSED_COMPRESS_CASE(4); PERNIX_FUSED_COMPRESS_CASE(5); PERNIX_FUSED_COMPRESS_CASE(6);
        PERNIX_FUSED_COMPRESS_CASE(7); PERNIX_FUSED_COMPRESS_CASE(8); PERNIX_FUSED_COMPRESS_CASE(9);
        PERNIX_FUSED_COMPRESS_CASE(10); PERNIX_FUSED_COMPRESS_CASE(11); PERNIX_FUSED_COMPRESS_CASE(12);
        PERNIX_FUSED_COMPRESS_CASE(13); PERNIX_FUSED_COMPRESS_CASE(14); PERNIX_FUSED_COMPRESS_CASE(15);
        PERNIX_FUSED_COMPRESS_CASE(16); PERNIX_FUSED_COMPRESS_CASE(17); PERNIX_FUSED_COMPRESS_CASE(18);
        PERNIX_FUSED_COMPRESS_CASE(19); PERNIX_FUSED_COMPRESS_CASE(20); PERNIX_FUSED_COMPRESS_CASE(21);
        PERNIX_FUSED_COMPRESS_CASE(22); PERNIX_FUSED_COMPRESS_CASE(23); PERNIX_FUSED_COMPRESS_CASE(24);
        PERNIX_FUSED_COMPRESS_CASE(25); PERNIX_FUSED_COMPRESS_CASE(26); PERNIX_FUSED_COMPRESS_CASE(27);
        PERNIX_FUSED_COMPRESS_CASE(28); PERNIX_FUSED_COMPRESS_CASE(29); PERNIX_FUSED_COMPRESS_CASE(30);
        PERNIX_FUSED_COMPRESS_CASE(31); PERNIX_FUSED_COMPRESS_CASE(32);
        default: return {StatusCode::UnsupportedBitWidth, cudaSuccess};
    }
#undef PERNIX_FUSED_COMPRESS_CASE
}

template <unsigned Bits, typename FloatT>
Status launch_fused_decompress(const std::uint8_t* input, const std::size_t packed_bytes, const FloatT scale,
                               FloatT* output, const unsigned block_bytes, const bool signed_values,
                               const RoundingMode rounding, const Execution& execution) noexcept {
    if (packed_bytes == 0) return {};
    const std::size_t blocks = packed_bytes / block_bytes;
    const std::size_t per_block = codec_values_per_block(Bits, block_bytes);
    const std::size_t count = blocks * per_block;
    fused_decompress_kernel<Bits, FloatT><<<grid_size(count), threads_per_block, 0, execution.stream()>>>(
        input, scale, signed_values, rounding, output, block_bytes, per_block, count);
    return launch_status();
}

template <typename FloatT>
Status dispatch_fused_decompress(const unsigned bits, const std::uint8_t* input, const std::size_t packed_bytes,
                                 const FloatT scale, FloatT* output, const unsigned block_bytes,
                                 const bool signed_values, const RoundingMode rounding,
                                 const Execution& execution) noexcept {
#define PERNIX_FUSED_DECOMPRESS_CASE(Bits) \
    case Bits: return launch_fused_decompress<Bits, FloatT>(input, packed_bytes, scale, output, block_bytes, signed_values, rounding, execution)
    switch (bits) {
        PERNIX_FUSED_DECOMPRESS_CASE(1); PERNIX_FUSED_DECOMPRESS_CASE(2); PERNIX_FUSED_DECOMPRESS_CASE(3);
        PERNIX_FUSED_DECOMPRESS_CASE(4); PERNIX_FUSED_DECOMPRESS_CASE(5); PERNIX_FUSED_DECOMPRESS_CASE(6);
        PERNIX_FUSED_DECOMPRESS_CASE(7); PERNIX_FUSED_DECOMPRESS_CASE(8); PERNIX_FUSED_DECOMPRESS_CASE(9);
        PERNIX_FUSED_DECOMPRESS_CASE(10); PERNIX_FUSED_DECOMPRESS_CASE(11); PERNIX_FUSED_DECOMPRESS_CASE(12);
        PERNIX_FUSED_DECOMPRESS_CASE(13); PERNIX_FUSED_DECOMPRESS_CASE(14); PERNIX_FUSED_DECOMPRESS_CASE(15);
        PERNIX_FUSED_DECOMPRESS_CASE(16); PERNIX_FUSED_DECOMPRESS_CASE(17); PERNIX_FUSED_DECOMPRESS_CASE(18);
        PERNIX_FUSED_DECOMPRESS_CASE(19); PERNIX_FUSED_DECOMPRESS_CASE(20); PERNIX_FUSED_DECOMPRESS_CASE(21);
        PERNIX_FUSED_DECOMPRESS_CASE(22); PERNIX_FUSED_DECOMPRESS_CASE(23); PERNIX_FUSED_DECOMPRESS_CASE(24);
        PERNIX_FUSED_DECOMPRESS_CASE(25); PERNIX_FUSED_DECOMPRESS_CASE(26); PERNIX_FUSED_DECOMPRESS_CASE(27);
        PERNIX_FUSED_DECOMPRESS_CASE(28); PERNIX_FUSED_DECOMPRESS_CASE(29); PERNIX_FUSED_DECOMPRESS_CASE(30);
        PERNIX_FUSED_DECOMPRESS_CASE(31); PERNIX_FUSED_DECOMPRESS_CASE(32);
        default: return {StatusCode::UnsupportedBitWidth, cudaSuccess};
    }
#undef PERNIX_FUSED_DECOMPRESS_CASE
}

template <typename InT>
Status dispatch_pack(const unsigned bits, const InT* input, std::size_t count, std::uint8_t* output, unsigned block_bytes,
                     const Execution& execution) noexcept {
    switch (bits) {
        case 1: return launch_pack<1>(input, count, output, block_bytes, execution);
        case 2: return launch_pack<2>(input, count, output, block_bytes, execution);
        case 3: return launch_pack<3>(input, count, output, block_bytes, execution);
        case 4: return launch_pack<4>(input, count, output, block_bytes, execution);
        case 5: return launch_pack<5>(input, count, output, block_bytes, execution);
        case 6: return launch_pack<6>(input, count, output, block_bytes, execution);
        case 7: return launch_pack<7>(input, count, output, block_bytes, execution);
        case 8: return launch_pack<8>(input, count, output, block_bytes, execution);
        case 9: return launch_pack<9>(input, count, output, block_bytes, execution);
        case 10: return launch_pack<10>(input, count, output, block_bytes, execution);
        case 11: return launch_pack<11>(input, count, output, block_bytes, execution);
        case 12: return launch_pack<12>(input, count, output, block_bytes, execution);
        case 13: return launch_pack<13>(input, count, output, block_bytes, execution);
        case 14: return launch_pack<14>(input, count, output, block_bytes, execution);
        case 15: return launch_pack<15>(input, count, output, block_bytes, execution);
        case 16: return launch_pack<16>(input, count, output, block_bytes, execution);
        case 17: return launch_pack<17>(input, count, output, block_bytes, execution);
        case 18: return launch_pack<18>(input, count, output, block_bytes, execution);
        case 19: return launch_pack<19>(input, count, output, block_bytes, execution);
        case 20: return launch_pack<20>(input, count, output, block_bytes, execution);
        case 21: return launch_pack<21>(input, count, output, block_bytes, execution);
        case 22: return launch_pack<22>(input, count, output, block_bytes, execution);
        case 23: return launch_pack<23>(input, count, output, block_bytes, execution);
        case 24: return launch_pack<24>(input, count, output, block_bytes, execution);
        case 25: return launch_pack<25>(input, count, output, block_bytes, execution);
        case 26: return launch_pack<26>(input, count, output, block_bytes, execution);
        case 27: return launch_pack<27>(input, count, output, block_bytes, execution);
        case 28: return launch_pack<28>(input, count, output, block_bytes, execution);
        case 29: return launch_pack<29>(input, count, output, block_bytes, execution);
        case 30: return launch_pack<30>(input, count, output, block_bytes, execution);
        case 31: return launch_pack<31>(input, count, output, block_bytes, execution);
        case 32: return launch_pack<32>(input, count, output, block_bytes, execution);
        default: return {StatusCode::UnsupportedBitWidth, cudaSuccess};
    }
}

template <unsigned Bits>
Status launch_unpack(const std::uint8_t* input, std::size_t packed_bytes, std::uint32_t* output,
                     unsigned block_bytes, const Execution& execution) noexcept {
    if (packed_bytes == 0) return {};
    const std::size_t blocks = packed_bytes / block_bytes;
    const std::size_t per_block = codec_values_per_block(Bits, block_bytes);
    const std::size_t count = blocks * per_block;
    unpack_kernel<Bits><<<grid_size(count), threads_per_block, 0, execution.stream()>>>(
        input, block_bytes, per_block, blocks, output, count);
    return launch_status();
}

Status dispatch_unpack(const unsigned bits, const std::uint8_t* input, std::size_t packed_bytes, std::uint32_t* output,
                       unsigned block_bytes, const Execution& execution) noexcept {
    switch (bits) {
        case 1: return launch_unpack<1>(input, packed_bytes, output, block_bytes, execution);
        case 2: return launch_unpack<2>(input, packed_bytes, output, block_bytes, execution);
        case 3: return launch_unpack<3>(input, packed_bytes, output, block_bytes, execution);
        case 4: return launch_unpack<4>(input, packed_bytes, output, block_bytes, execution);
        case 5: return launch_unpack<5>(input, packed_bytes, output, block_bytes, execution);
        case 6: return launch_unpack<6>(input, packed_bytes, output, block_bytes, execution);
        case 7: return launch_unpack<7>(input, packed_bytes, output, block_bytes, execution);
        case 8: return launch_unpack<8>(input, packed_bytes, output, block_bytes, execution);
        case 9: return launch_unpack<9>(input, packed_bytes, output, block_bytes, execution);
        case 10: return launch_unpack<10>(input, packed_bytes, output, block_bytes, execution);
        case 11: return launch_unpack<11>(input, packed_bytes, output, block_bytes, execution);
        case 12: return launch_unpack<12>(input, packed_bytes, output, block_bytes, execution);
        case 13: return launch_unpack<13>(input, packed_bytes, output, block_bytes, execution);
        case 14: return launch_unpack<14>(input, packed_bytes, output, block_bytes, execution);
        case 15: return launch_unpack<15>(input, packed_bytes, output, block_bytes, execution);
        case 16: return launch_unpack<16>(input, packed_bytes, output, block_bytes, execution);
        case 17: return launch_unpack<17>(input, packed_bytes, output, block_bytes, execution);
        case 18: return launch_unpack<18>(input, packed_bytes, output, block_bytes, execution);
        case 19: return launch_unpack<19>(input, packed_bytes, output, block_bytes, execution);
        case 20: return launch_unpack<20>(input, packed_bytes, output, block_bytes, execution);
        case 21: return launch_unpack<21>(input, packed_bytes, output, block_bytes, execution);
        case 22: return launch_unpack<22>(input, packed_bytes, output, block_bytes, execution);
        case 23: return launch_unpack<23>(input, packed_bytes, output, block_bytes, execution);
        case 24: return launch_unpack<24>(input, packed_bytes, output, block_bytes, execution);
        case 25: return launch_unpack<25>(input, packed_bytes, output, block_bytes, execution);
        case 26: return launch_unpack<26>(input, packed_bytes, output, block_bytes, execution);
        case 27: return launch_unpack<27>(input, packed_bytes, output, block_bytes, execution);
        case 28: return launch_unpack<28>(input, packed_bytes, output, block_bytes, execution);
        case 29: return launch_unpack<29>(input, packed_bytes, output, block_bytes, execution);
        case 30: return launch_unpack<30>(input, packed_bytes, output, block_bytes, execution);
        case 31: return launch_unpack<31>(input, packed_bytes, output, block_bytes, execution);
        case 32: return launch_unpack<32>(input, packed_bytes, output, block_bytes, execution);
        default: return {StatusCode::UnsupportedBitWidth, cudaSuccess};
    }
}

template <typename InT, typename OutT>
Status launch_dequantize(const InT* input, std::size_t count, OutT scale, OutT* output, unsigned bits,
                         bool signed_values, RoundingMode mode, const Execution& execution) noexcept {
    if (count == 0) return {};
    dequantize_kernel<InT, OutT><<<grid_size(count), threads_per_block, 0, execution.stream()>>>(
        input, output, count, scale, bits, signed_values, mode);
    return launch_status();
}

template <typename InT, typename OutT>
Status validate_stage(const InT* input, const std::size_t count, OutT* output, const unsigned bits,
                      const bool signed_values, const RoundingMode mode, const Execution& execution) noexcept {
    if (bits == 0 || bits > 32) return {StatusCode::UnsupportedBitWidth, cudaSuccess};
    if (!valid_rounding(mode)) return {StatusCode::InvalidArgument, cudaSuccess};
    if (count != 0 && (input == nullptr || output == nullptr)) return {StatusCode::InvalidArgument, cudaSuccess};
    if (!aligned(input, alignof(InT)) || !aligned(output, alignof(OutT))) return {StatusCode::InvalidArgument, cudaSuccess};
    (void)signed_values;
    return count == 0 ? Status{} : validate_execution(execution);
}

template <typename InT, typename OutT>
Status run_dequantize(const InT* input, std::size_t count, OutT scale, OutT* output, unsigned bits,
                      bool signed_values, RoundingMode mode, const Execution& execution) noexcept {
    if (!valid_scale(scale)) return {StatusCode::InvalidArgument, cudaSuccess};
    const auto validation = validate_stage(input, count, output, bits, signed_values, mode, execution);
    if (!validation || count == 0) return validation;
    return launch_dequantize(input, count, scale, output, bits, signed_values, mode, execution);
}
}  // namespace

const char* Status::message() const noexcept {
    switch (code) {
        case StatusCode::Success: return "success";
        case StatusCode::InvalidArgument: return "invalid CUDA operation argument";
        case StatusCode::UnsupportedBitWidth: return "unsupported PERNIX bit width";
        case StatusCode::UnsupportedBlockSize: return "unsupported PERNIX compressed block size";
        case StatusCode::BufferTooSmall: return "CUDA input or output device span is too small";
        case StatusCode::ScratchTooSmall: return "CUDA pipeline workspace is too small";
        case StatusCode::InvalidDevice: return "CUDA device does not match the execution context";
        case StatusCode::DeviceUnavailable: return "CUDA device or runtime is unavailable";
        case StatusCode::UnsupportedArchitecture: return "CUDA device architecture is below the compiled minimum";
        case StatusCode::RuntimeFailure: return cudaGetErrorString(cuda_error);
        case StatusCode::AllocationFailure: return "CUDA device allocation failed";
        case StatusCode::PinnedAllocationFailure: return "CUDA pinned host allocation failed";
        case StatusCode::OperationPending: return "CUDA operation has not completed";
        case StatusCode::UnsupportedMemoryDomain: return "unsupported CUDA memory domain";
        case StatusCode::MemoryBudgetExceeded: return "CUDA execution memory budget is too small";
    }
    return "unknown CUDA status";
}

Status device_count(int& count) noexcept {
    count = 0;
    const auto error = cudaGetDeviceCount(&count);
    if (error == cudaErrorNoDevice || error == cudaErrorInsufficientDriver) return {StatusCode::DeviceUnavailable, error};
    return runtime_status(error);
}

bool compiled() noexcept { return true; }
int minimum_compute_capability() noexcept { return PERNIX_CUDA_MIN_COMPUTE_CAPABILITY; }

Status device_properties(const int ordinal, DeviceProperties& properties) noexcept {
    int count = 0;
    const auto count_status = device_count(count);
    if (!count_status) return count_status;
    if (ordinal < 0 || ordinal >= count) return {StatusCode::InvalidDevice, cudaErrorInvalidDevice};
    cudaDeviceProp native{};
    const auto error = cudaGetDeviceProperties(&native, ordinal);
    if (error != cudaSuccess) return {StatusCode::DeviceUnavailable, error};
    properties = {};
    properties.ordinal = ordinal;
    properties.major = native.major;
    properties.minor = native.minor;
    properties.total_memory_bytes = native.totalGlobalMem;
    std::size_t name_size = 0;
    while (name_size + 1U < sizeof(properties.name) && native.name[name_size] != '\0') {
        properties.name[name_size] = native.name[name_size];
        ++name_size;
    }
    properties.name[name_size] = '\0';
    return {};
}

Status current_execution(Execution& execution, const cudaStream_t stream) noexcept {
    execution.device_ordinal_ = -1;
    execution.stream_ = nullptr;
    execution.initialized_ = false;
    int ordinal = -1;
    int count = 0;
    const auto count_status = device_count(count);
    if (!count_status) return count_status;
    if (count == 0) return {StatusCode::DeviceUnavailable, cudaErrorNoDevice};
    auto error = cudaGetDevice(&ordinal);
    if (error != cudaSuccess) return {StatusCode::DeviceUnavailable, error};
    if (ordinal < 0 || ordinal >= count) return {StatusCode::InvalidDevice, cudaErrorInvalidDevice};
    cudaDeviceProp native{};
    error = cudaGetDeviceProperties(&native, ordinal);
    if (error != cudaSuccess) return {StatusCode::DeviceUnavailable, error};
    if (native.major * 10 + native.minor < PERNIX_CUDA_MIN_COMPUTE_CAPABILITY)
        return {StatusCode::UnsupportedArchitecture, cudaErrorNotSupported};
    execution.device_ordinal_ = ordinal;
    execution.stream_ = stream;
    execution.initialized_ = true;
    return {};
}

Status synchronize(const Execution& execution) noexcept {
    const auto validation = validate_execution(execution);
    if (!validation) return validation;
    return runtime_status(cudaStreamSynchronize(execution.stream()));
}

namespace detail {
Status quantize_f32(const float* input, const std::size_t count, const float inverse_scale, std::int32_t* output,
                    const unsigned bits, const RoundingMode mode, const Execution& execution) noexcept {
    if (!valid_scale(inverse_scale) || !valid_rounding(mode)) return {StatusCode::InvalidArgument, cudaSuccess};
    if (count != 0 && (input == nullptr || output == nullptr)) return {StatusCode::InvalidArgument, cudaSuccess};
    if (!aligned(input, alignof(float)) || !aligned(output, alignof(std::int32_t))) return {StatusCode::InvalidArgument, cudaSuccess};
    if (bits == 0 || bits > 32) return {StatusCode::UnsupportedBitWidth, cudaSuccess};
    if (count == 0) return {};
    const auto valid = validate_execution(execution);
    if (!valid) return valid;
    return dispatch_quantize(bits, input, count, inverse_scale, output, mode, execution);
}

Status quantize_f64(const double* input, const std::size_t count, const double inverse_scale, std::int32_t* output,
                    const unsigned bits, const RoundingMode mode, const Execution& execution) noexcept {
    if (!valid_scale(inverse_scale) || !valid_rounding(mode)) return {StatusCode::InvalidArgument, cudaSuccess};
    if (count != 0 && (input == nullptr || output == nullptr)) return {StatusCode::InvalidArgument, cudaSuccess};
    if (!aligned(input, alignof(double)) || !aligned(output, alignof(std::int32_t))) return {StatusCode::InvalidArgument, cudaSuccess};
    if (bits == 0 || bits > 32) return {StatusCode::UnsupportedBitWidth, cudaSuccess};
    if (count == 0) return {};
    const auto valid = validate_execution(execution);
    if (!valid) return valid;
    return dispatch_quantize(bits, input, count, inverse_scale, output, mode, execution);
}

Status dequantize_i32_f32(const std::int32_t* input, const std::size_t count, const float scale, float* output,
                          const RoundingMode mode, const Execution& execution) noexcept {
    return run_dequantize(input, count, scale, output, 32, true, mode, execution);
}
Status dequantize_i32_f64(const std::int32_t* input, const std::size_t count, const double scale, double* output,
                          const RoundingMode mode, const Execution& execution) noexcept {
    return run_dequantize(input, count, scale, output, 32, true, mode, execution);
}
Status dequantize_u32_f32(const std::uint32_t* input, const std::size_t count, const float scale, float* output,
                          const RoundingMode mode, const Execution& execution) noexcept {
    return run_dequantize(input, count, scale, output, 32, false, mode, execution);
}
Status dequantize_u32_f64(const std::uint32_t* input, const std::size_t count, const double scale, double* output,
                          const RoundingMode mode, const Execution& execution) noexcept {
    return run_dequantize(input, count, scale, output, 32, false, mode, execution);
}

Status pack_i32(const std::int32_t* input, const std::size_t count, std::uint8_t* output,
                const std::size_t output_bytes, const unsigned bits, const unsigned block_bytes,
                const Execution& execution) noexcept {
    if (bits == 0 || bits > 32) return {StatusCode::UnsupportedBitWidth, cudaSuccess};
    if (!valid_block_bytes(block_bytes))
        return {StatusCode::UnsupportedBlockSize, cudaSuccess};
    const auto per_block = codec_values_per_block(bits, block_bytes);
    if (count % per_block != 0) return {StatusCode::InvalidArgument, cudaSuccess};
    if (count != 0 && (input == nullptr || output == nullptr)) return {StatusCode::InvalidArgument, cudaSuccess};
    if (!aligned(input, alignof(std::int32_t))) return {StatusCode::InvalidArgument, cudaSuccess};
    const std::size_t blocks = count / per_block;
    std::size_t required_bytes = 0;
    if (!checked_multiply(blocks, block_bytes, required_bytes)) return {StatusCode::InvalidArgument, cudaSuccess};
    if (output_bytes < required_bytes) return {StatusCode::BufferTooSmall, cudaSuccess};
    if (count == 0) return {};
    const auto valid = validate_execution(execution);
    if (!valid) return valid;
    return dispatch_pack(bits, input, count, output, block_bytes, execution);
}

Status pack_u32(const std::uint32_t* input, const std::size_t count, std::uint8_t* output,
                const std::size_t output_span_bytes, const unsigned bits, const unsigned block_bytes,
                const Execution& execution) noexcept {
    if (bits == 0 || bits > 32) return {StatusCode::UnsupportedBitWidth, cudaSuccess};
    if (!valid_block_bytes(block_bytes))
        return {StatusCode::UnsupportedBlockSize, cudaSuccess};
    const auto per_block = codec_values_per_block(bits, block_bytes);
    if (count % per_block != 0) return {StatusCode::InvalidArgument, cudaSuccess};
    if (count != 0 && (input == nullptr || output == nullptr)) return {StatusCode::InvalidArgument, cudaSuccess};
    if (!aligned(input, alignof(std::uint32_t))) return {StatusCode::InvalidArgument, cudaSuccess};
    std::size_t required_bytes = 0;
    if (!checked_multiply(count / per_block, block_bytes, required_bytes)) return {StatusCode::InvalidArgument, cudaSuccess};
    if (output_span_bytes < required_bytes) return {StatusCode::BufferTooSmall, cudaSuccess};
    if (count == 0) return {};
    const auto valid = validate_execution(execution);
    if (!valid) return valid;
    return dispatch_pack(bits, input, count, output, block_bytes, execution);
}

Status unpack_u32(const std::uint8_t* input, const std::size_t packed_bytes, std::uint32_t* output,
                  const std::size_t output_count, const unsigned bits, const unsigned block_bytes,
                  const Execution& execution) noexcept {
    if (bits == 0 || bits > 32) return {StatusCode::UnsupportedBitWidth, cudaSuccess};
    if (!valid_block_bytes(block_bytes))
        return {StatusCode::UnsupportedBlockSize, cudaSuccess};
    if (packed_bytes % block_bytes != 0) return {StatusCode::InvalidArgument, cudaSuccess};
    if (packed_bytes != 0 && (input == nullptr || output == nullptr)) return {StatusCode::InvalidArgument, cudaSuccess};
    if (!aligned(output, alignof(std::uint32_t))) return {StatusCode::InvalidArgument, cudaSuccess};
    const auto per_block = codec_values_per_block(bits, block_bytes);
    std::size_t count = 0;
    if (!checked_multiply(packed_bytes / block_bytes, per_block, count)) return {StatusCode::InvalidArgument, cudaSuccess};
    if (output_count < count) return {StatusCode::BufferTooSmall, cudaSuccess};
    if (packed_bytes == 0) return {};
    const auto valid = validate_execution(execution);
    if (!valid) return valid;
    return dispatch_unpack(bits, input, packed_bytes, output, block_bytes, execution);
}

Status dequantize_raw_f32(const std::uint32_t* input, const std::size_t count, const unsigned bits, const bool signed_values,
                          const float scale, float* output, const RoundingMode mode, const Execution& execution) noexcept {
    return run_dequantize(input, count, scale, output, bits, signed_values, mode, execution);
}
Status dequantize_raw_f64(const std::uint32_t* input, const std::size_t count, const unsigned bits, const bool signed_values,
                          const double scale, double* output, const RoundingMode mode, const Execution& execution) noexcept {
    return run_dequantize(input, count, scale, output, bits, signed_values, mode, execution);
}

Status compress_f32(const float* input, const std::size_t count, const float inverse_scale, std::uint8_t* output,
                    std::byte* workspace, const std::size_t workspace_bytes, const unsigned bits,
                    const unsigned block_bytes, const RoundingMode mode, const Execution& execution) noexcept {
    if (!valid_scale(inverse_scale) || !valid_rounding(mode)) return {StatusCode::InvalidArgument, cudaSuccess};
    if (bits == 0 || bits > 32) return {StatusCode::UnsupportedBitWidth, cudaSuccess};
    if (!valid_block_bytes(block_bytes))
        return {StatusCode::UnsupportedBlockSize, cudaSuccess};
    const auto per_block = codec_values_per_block(bits, block_bytes);
    if (count % per_block != 0) return {StatusCode::InvalidArgument, cudaSuccess};
    const auto blocks = count / per_block;
    std::size_t packed = 0;
    std::size_t required_scratch = 0;
    if (!checked_multiply(blocks, block_bytes, packed) || !checked_multiply(count, sizeof(std::int32_t), required_scratch))
        return {StatusCode::InvalidArgument, cudaSuccess};
    if (count != 0 && (input == nullptr || output == nullptr || workspace == nullptr)) return {StatusCode::InvalidArgument, cudaSuccess};
    if (workspace_bytes < required_scratch) return {StatusCode::ScratchTooSmall, cudaSuccess};
    if (!aligned(input, alignof(float)) || !aligned(workspace, alignof(std::int32_t))) return {StatusCode::InvalidArgument, cudaSuccess};
    if (count == 0) return {};
    const auto valid = validate_execution(execution);
    if (!valid) return valid;
    auto* integers = reinterpret_cast<std::int32_t*>(workspace);
    auto status = dispatch_quantize(bits, input, count, inverse_scale, integers, mode, execution);
    if (!status) return status;
    status = dispatch_pack(bits, integers, count, output, block_bytes, execution);
    return status;
}

Status compress_f64(const double* input, const std::size_t count, const double inverse_scale, std::uint8_t* output,
                    std::byte* workspace, const std::size_t workspace_bytes, const unsigned bits,
                    const unsigned block_bytes, const RoundingMode mode, const Execution& execution) noexcept {
    if (!valid_scale(inverse_scale) || !valid_rounding(mode)) return {StatusCode::InvalidArgument, cudaSuccess};
    if (bits == 0 || bits > 32) return {StatusCode::UnsupportedBitWidth, cudaSuccess};
    if (!valid_block_bytes(block_bytes))
        return {StatusCode::UnsupportedBlockSize, cudaSuccess};
    const auto per_block = codec_values_per_block(bits, block_bytes);
    if (count % per_block != 0) return {StatusCode::InvalidArgument, cudaSuccess};
    const auto blocks = count / per_block;
    std::size_t packed = 0;
    std::size_t required_scratch = 0;
    if (!checked_multiply(blocks, block_bytes, packed) || !checked_multiply(count, sizeof(std::int32_t), required_scratch))
        return {StatusCode::InvalidArgument, cudaSuccess};
    if (count != 0 && (input == nullptr || output == nullptr || workspace == nullptr)) return {StatusCode::InvalidArgument, cudaSuccess};
    if (workspace_bytes < required_scratch) return {StatusCode::ScratchTooSmall, cudaSuccess};
    if (!aligned(input, alignof(double)) || !aligned(workspace, alignof(std::int32_t))) return {StatusCode::InvalidArgument, cudaSuccess};
    if (count == 0) return {};
    const auto valid = validate_execution(execution);
    if (!valid) return valid;
    auto* integers = reinterpret_cast<std::int32_t*>(workspace);
    auto status = dispatch_quantize(bits, input, count, inverse_scale, integers, mode, execution);
    if (!status) return status;
    status = dispatch_pack(bits, integers, count, output, block_bytes, execution);
    return status;
}

Status decompress_f32(const std::uint8_t* input, const std::size_t packed_bytes, const float scale, float* output,
                      std::uint32_t* workspace, const std::size_t workspace_bytes, const unsigned bits,
                      const unsigned block_bytes, const bool sign_values, const RoundingMode mode,
                      const Execution& execution) noexcept {
    if (!valid_scale(scale) || !valid_rounding(mode)) return {StatusCode::InvalidArgument, cudaSuccess};
    if (bits == 0 || bits > 32) return {StatusCode::UnsupportedBitWidth, cudaSuccess};
    if (!valid_block_bytes(block_bytes))
        return {StatusCode::UnsupportedBlockSize, cudaSuccess};
    if (packed_bytes % block_bytes != 0) return {StatusCode::InvalidArgument, cudaSuccess};
    const auto blocks = packed_bytes / block_bytes;
    const auto per_block = codec_values_per_block(bits, block_bytes);
    std::size_t count = 0;
    std::size_t needed = 0;
    if (!checked_multiply(blocks, per_block, count) || !checked_multiply(count, sizeof(std::uint32_t), needed))
        return {StatusCode::InvalidArgument, cudaSuccess};
    if (count != 0 && (input == nullptr || output == nullptr || workspace == nullptr)) return {StatusCode::InvalidArgument, cudaSuccess};
    if (workspace_bytes < needed) return {StatusCode::ScratchTooSmall, cudaSuccess};
    if (!aligned(output, alignof(float)) || !aligned(workspace, alignof(std::uint32_t))) return {StatusCode::InvalidArgument, cudaSuccess};
    if (count == 0) return {};
    const auto valid = validate_execution(execution);
    if (!valid) return valid;
    auto status = dispatch_unpack(bits, input, packed_bytes, workspace, block_bytes, execution);
    if (!status) return status;
    return launch_dequantize(workspace, count, scale, output, bits, sign_values, mode, execution);
}

Status decompress_f64(const std::uint8_t* input, const std::size_t packed_bytes, const double scale, double* output,
                      std::uint32_t* workspace, const std::size_t workspace_bytes, const unsigned bits,
                      const unsigned block_bytes, const bool sign_values, const RoundingMode mode,
                      const Execution& execution) noexcept {
    if (!valid_scale(scale) || !valid_rounding(mode)) return {StatusCode::InvalidArgument, cudaSuccess};
    if (bits == 0 || bits > 32) return {StatusCode::UnsupportedBitWidth, cudaSuccess};
    if (!valid_block_bytes(block_bytes))
        return {StatusCode::UnsupportedBlockSize, cudaSuccess};
    if (packed_bytes % block_bytes != 0) return {StatusCode::InvalidArgument, cudaSuccess};
    const auto blocks = packed_bytes / block_bytes;
    const auto per_block = codec_values_per_block(bits, block_bytes);
    std::size_t count = 0;
    std::size_t needed = 0;
    if (!checked_multiply(blocks, per_block, count) || !checked_multiply(count, sizeof(std::uint32_t), needed))
        return {StatusCode::InvalidArgument, cudaSuccess};
    if (count != 0 && (input == nullptr || output == nullptr || workspace == nullptr)) return {StatusCode::InvalidArgument, cudaSuccess};
    if (workspace_bytes < needed) return {StatusCode::ScratchTooSmall, cudaSuccess};
    if (!aligned(output, alignof(double)) || !aligned(workspace, alignof(std::uint32_t))) return {StatusCode::InvalidArgument, cudaSuccess};
    if (count == 0) return {};
    const auto valid = validate_execution(execution);
    if (!valid) return valid;
    auto status = dispatch_unpack(bits, input, packed_bytes, workspace, block_bytes, execution);
    if (!status) return status;
    return launch_dequantize(workspace, count, scale, output, bits, sign_values, mode, execution);
}

Status compress_fused_f32(const float* input, const std::size_t count, const float inverse_scale,
                          std::uint8_t* output, const std::size_t output_bytes, const unsigned bits,
                          const unsigned block_bytes, const RoundingMode rounding,
                          const Execution& execution) noexcept {
    if (!valid_scale(inverse_scale) || !valid_rounding(rounding)) return {StatusCode::InvalidArgument, cudaSuccess};
    if (bits == 0 || bits > 32) return {StatusCode::UnsupportedBitWidth, cudaSuccess};
    if (!valid_block_bytes(block_bytes)) return {StatusCode::UnsupportedBlockSize, cudaSuccess};
    const auto values_per_block = codec_values_per_block(bits, block_bytes);
    if (count % values_per_block != 0) return {StatusCode::InvalidArgument, cudaSuccess};
    const std::size_t blocks = count / values_per_block;
    std::size_t required_bytes = 0;
    if (!checked_multiply(blocks, block_bytes, required_bytes)) return {StatusCode::InvalidArgument, cudaSuccess};
    if (count != 0 && (input == nullptr || output == nullptr)) return {StatusCode::InvalidArgument, cudaSuccess};
    if (output_bytes < required_bytes) return {StatusCode::BufferTooSmall, cudaSuccess};
    if (!aligned(input, alignof(float))) return {StatusCode::InvalidArgument, cudaSuccess};
    if (count == 0) return {};
    const auto valid = validate_execution(execution);
    if (!valid) return valid;
    return dispatch_fused_compress(bits, input, count, inverse_scale, output, block_bytes, rounding, execution);
}

Status compress_fused_f64(const double* input, const std::size_t count, const double inverse_scale,
                          std::uint8_t* output, const std::size_t output_bytes, const unsigned bits,
                          const unsigned block_bytes, const RoundingMode rounding,
                          const Execution& execution) noexcept {
    if (!valid_scale(inverse_scale) || !valid_rounding(rounding)) return {StatusCode::InvalidArgument, cudaSuccess};
    if (bits == 0 || bits > 32) return {StatusCode::UnsupportedBitWidth, cudaSuccess};
    if (!valid_block_bytes(block_bytes)) return {StatusCode::UnsupportedBlockSize, cudaSuccess};
    const auto values_per_block = codec_values_per_block(bits, block_bytes);
    if (count % values_per_block != 0) return {StatusCode::InvalidArgument, cudaSuccess};
    const std::size_t blocks = count / values_per_block;
    std::size_t required_bytes = 0;
    if (!checked_multiply(blocks, block_bytes, required_bytes)) return {StatusCode::InvalidArgument, cudaSuccess};
    if (count != 0 && (input == nullptr || output == nullptr)) return {StatusCode::InvalidArgument, cudaSuccess};
    if (output_bytes < required_bytes) return {StatusCode::BufferTooSmall, cudaSuccess};
    if (!aligned(input, alignof(double))) return {StatusCode::InvalidArgument, cudaSuccess};
    if (count == 0) return {};
    const auto valid = validate_execution(execution);
    if (!valid) return valid;
    return dispatch_fused_compress(bits, input, count, inverse_scale, output, block_bytes, rounding, execution);
}

Status decompress_fused_f32(const std::uint8_t* input, const std::size_t packed_bytes, const float scale,
                            float* output, const unsigned bits, const unsigned block_bytes,
                            const bool signed_values, const RoundingMode rounding,
                            const Execution& execution) noexcept {
    if (!valid_scale(scale) || !valid_rounding(rounding)) return {StatusCode::InvalidArgument, cudaSuccess};
    if (bits == 0 || bits > 32) return {StatusCode::UnsupportedBitWidth, cudaSuccess};
    if (!valid_block_bytes(block_bytes)) return {StatusCode::UnsupportedBlockSize, cudaSuccess};
    if (packed_bytes % block_bytes != 0) return {StatusCode::InvalidArgument, cudaSuccess};
    const std::size_t blocks = packed_bytes / block_bytes;
    const auto values_per_block = codec_values_per_block(bits, block_bytes);
    std::size_t count = 0;
    if (!checked_multiply(blocks, values_per_block, count)) return {StatusCode::InvalidArgument, cudaSuccess};
    if (count != 0 && (input == nullptr || output == nullptr)) return {StatusCode::InvalidArgument, cudaSuccess};
    if (!aligned(output, alignof(float))) return {StatusCode::InvalidArgument, cudaSuccess};
    if (count == 0) return {};
    const auto valid = validate_execution(execution);
    if (!valid) return valid;
    return dispatch_fused_decompress(bits, input, packed_bytes, scale, output, block_bytes,
                                      signed_values, rounding, execution);
}

Status decompress_fused_f64(const std::uint8_t* input, const std::size_t packed_bytes, const double scale,
                            double* output, const unsigned bits, const unsigned block_bytes,
                            const bool signed_values, const RoundingMode rounding,
                            const Execution& execution) noexcept {
    if (!valid_scale(scale) || !valid_rounding(rounding)) return {StatusCode::InvalidArgument, cudaSuccess};
    if (bits == 0 || bits > 32) return {StatusCode::UnsupportedBitWidth, cudaSuccess};
    if (!valid_block_bytes(block_bytes)) return {StatusCode::UnsupportedBlockSize, cudaSuccess};
    if (packed_bytes % block_bytes != 0) return {StatusCode::InvalidArgument, cudaSuccess};
    const std::size_t blocks = packed_bytes / block_bytes;
    const auto values_per_block = codec_values_per_block(bits, block_bytes);
    std::size_t count = 0;
    if (!checked_multiply(blocks, values_per_block, count)) return {StatusCode::InvalidArgument, cudaSuccess};
    if (count != 0 && (input == nullptr || output == nullptr)) return {StatusCode::InvalidArgument, cudaSuccess};
    if (!aligned(output, alignof(double))) return {StatusCode::InvalidArgument, cudaSuccess};
    if (count == 0) return {};
    const auto valid = validate_execution(execution);
    if (!valid) return valid;
    return dispatch_fused_decompress(bits, input, packed_bytes, scale, output, block_bytes,
                                      signed_values, rounding, execution);
}

}  // namespace detail
}  // namespace pernix::cuda
