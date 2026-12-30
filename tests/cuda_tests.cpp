#include <pernix/cuda/cuda.hpp>
#include <pernix/compressor.hpp>
#include <pernix/decompressor.hpp>
#include <pernix/operations.hpp>

#include "../validation/oracle.hpp"

#include <gtest/gtest.h>

#include <array>
#include <algorithm>
#include <bit>
#include <cfenv>
#include <cmath>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <vector>

namespace {
using pernix::cuda::DeviceSpan;
using pernix::cuda::Execution;
using pernix::cuda::RoundingMode;

template <typename T>
struct DeviceBuffer {
    T* pointer{};
    std::size_t count{};
    explicit DeviceBuffer(const std::size_t size) : count(size) {
        if (size != 0) {
            EXPECT_EQ(cudaMalloc(reinterpret_cast<void**>(&pointer), size * sizeof(T)), cudaSuccess);
        }
    }
    ~DeviceBuffer() {
        if (pointer != nullptr) {
            cudaDeviceSynchronize();
            cudaFree(pointer);
        }
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    [[nodiscard]] bool valid() const noexcept { return count == 0 || pointer != nullptr; }
};

template <typename T>
bool to_device(T* destination, const std::vector<T>& source) {
    return source.empty() || cudaMemcpy(destination, source.data(), source.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess;
}
template <typename T>
bool to_host(std::vector<T>& destination, const T* source) {
    return destination.empty() || cudaMemcpy(destination.data(), source, destination.size() * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess;
}

bool available(Execution& execution) {
    int count = 0;
    return pernix::cuda::device_count(count).ok() && count > 0 && pernix::cuda::current_execution(execution).ok();
}

constexpr const auto& block_sizes = pernix::detail::supported_block_sizes;
constexpr std::array<RoundingMode, 4> rounding_modes{
    RoundingMode::NearestEven, RoundingMode::Downward, RoundingMode::Upward, RoundingMode::TowardZero};

struct RoundingEnvironmentGuard {
    int saved_mode{std::fegetround()};
    ~RoundingEnvironmentGuard() {
        if (saved_mode != -1) static_cast<void>(std::fesetround(saved_mode));
    }
};

template <unsigned Bits, unsigned BlockBytes>
void integer_case(const Execution& execution) {
    const std::size_t values_per_block = static_cast<std::size_t>(BlockBytes) * 8U / Bits;
    constexpr std::size_t blocks = 2;
    const std::size_t count = values_per_block * blocks;
    std::vector<std::uint32_t> raw(count);
    std::vector<std::int32_t> signed_values(count);
    std::uint32_t state = 0x9e3779b9U + Bits * 19U + BlockBytes;
    for (std::size_t i = 0; i < count; ++i) {
        state ^= state << 13U;
        state ^= state >> 17U;
        state ^= state << 5U;
        raw[i] = state;
        signed_values[i] = std::bit_cast<std::int32_t>(state);
    }
    std::vector<std::uint8_t> expected(BlockBytes * blocks);
    ASSERT_TRUE(pernix::validation::pack_raw_values(raw, Bits, BlockBytes, expected));
    std::vector<std::uint32_t> expected_unpacked(count);
    ASSERT_TRUE(pernix::validation::unpack_raw_values(expected, Bits, BlockBytes, blocks, expected_unpacked));
    std::vector<std::uint8_t> scalar_bytes(expected.size());
    ASSERT_EQ((pernix::Packer<pernix::backend::Scalar, Bits, BlockBytes>::pack_blocks(
        std::span<const std::uint32_t>{raw}, std::span<std::uint8_t>{scalar_bytes}, blocks)), PERNIX_STATUS_OK);
    EXPECT_EQ(scalar_bytes, expected);
    std::vector<std::uint32_t> scalar_unpacked(count);
    ASSERT_EQ((pernix::Unpacker<pernix::backend::Scalar, Bits, BlockBytes>::unpack_blocks(
        std::span<const std::uint8_t>{expected}, std::span<std::uint32_t>{scalar_unpacked}, blocks)), PERNIX_STATUS_OK);
    EXPECT_EQ(scalar_unpacked, expected_unpacked);

    DeviceBuffer<std::uint32_t> d_raw(count);
    DeviceBuffer<std::int32_t> d_signed(count);
    DeviceBuffer<std::uint8_t> d_bytes(expected.size() + 2U);
    DeviceBuffer<std::uint32_t> d_unpacked(count + 2U);
    ASSERT_TRUE(d_raw.valid() && d_signed.valid() && d_bytes.valid() && d_unpacked.valid());
    ASSERT_EQ(cudaMemset(d_unpacked.pointer, 0, d_unpacked.count * sizeof(std::uint32_t)), cudaSuccess);
    ASSERT_TRUE(to_device(d_raw.pointer, raw));
    ASSERT_TRUE(to_device(d_signed.pointer, signed_values));
    ASSERT_EQ(cudaMemset(d_bytes.pointer, 0xa5, d_bytes.count), cudaSuccess);

    auto status = pernix::cuda::Packer<Bits, BlockBytes, std::uint32_t>::enqueue(
        DeviceSpan<const std::uint32_t>{d_raw.pointer, count},
        DeviceSpan<std::uint8_t>{d_bytes.pointer + 1U, expected.size()}, execution);
    ASSERT_TRUE(status) << status.message();
    ASSERT_TRUE(pernix::cuda::synchronize(execution));
    std::vector<std::uint8_t> actual_bytes(d_bytes.count);
    ASSERT_TRUE(to_host(actual_bytes, d_bytes.pointer));
    EXPECT_EQ(actual_bytes.front(), 0xa5U);
    EXPECT_EQ(actual_bytes.back(), 0xa5U);
    EXPECT_TRUE(std::equal(expected.begin(), expected.end(), actual_bytes.begin() + 1));

    std::vector<std::uint32_t> cpu_decoded(count);
    ASSERT_EQ((pernix::Unpacker<pernix::backend::Scalar, Bits, BlockBytes>::unpack_blocks(
        std::span<const std::uint8_t>{actual_bytes.data() + 1U, expected.size()},
        std::span<std::uint32_t>{cpu_decoded}, blocks)), PERNIX_STATUS_OK);
    EXPECT_EQ(cpu_decoded, expected_unpacked);

    ASSERT_EQ(cudaMemset(d_bytes.pointer + 1U, 0, expected.size()), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_bytes.pointer + 1U, scalar_bytes.data(), expected.size(), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_TRUE((pernix::cuda::Unpacker<Bits, BlockBytes>::enqueue(
        DeviceSpan<const std::uint8_t>{d_bytes.pointer + 1U, expected.size()},
        DeviceSpan<std::uint32_t>{d_unpacked.pointer + 1U, count}, execution)));
    ASSERT_TRUE(pernix::cuda::synchronize(execution));
    std::vector<std::uint32_t> from_cpu_bytes(count + 2U);
    ASSERT_TRUE(to_host(from_cpu_bytes, d_unpacked.pointer));
    EXPECT_TRUE(std::equal(expected_unpacked.begin(), expected_unpacked.end(), from_cpu_bytes.begin() + 1));

    ASSERT_EQ(cudaMemset(d_bytes.pointer + 1U, 0, expected.size()), cudaSuccess);
    status = pernix::cuda::Packer<Bits, BlockBytes, std::int32_t>::enqueue(
        DeviceSpan<const std::int32_t>{d_signed.pointer, count},
        DeviceSpan<std::uint8_t>{d_bytes.pointer + 1U, expected.size()}, execution);
    ASSERT_TRUE(status) << status.message();
    status = pernix::cuda::Unpacker<Bits, BlockBytes>::enqueue(
        DeviceSpan<const std::uint8_t>{d_bytes.pointer + 1U, expected.size()},
        DeviceSpan<std::uint32_t>{d_unpacked.pointer + 1U, count}, execution);
    ASSERT_TRUE(status) << status.message();
    ASSERT_TRUE(pernix::cuda::synchronize(execution));
    std::vector<std::uint32_t> actual_values(count + 2U);
    ASSERT_TRUE(to_host(actual_values, d_unpacked.pointer));
    EXPECT_EQ(actual_values.front(), 0U);
    EXPECT_EQ(actual_values.back(), 0U);
    EXPECT_TRUE(std::equal(expected_unpacked.begin(), expected_unpacked.end(), actual_values.begin() + 1))
        << "width=" << Bits << " block=" << BlockBytes;

    status = pernix::cuda::Packer<Bits, BlockBytes, std::uint32_t>::enqueue(
        DeviceSpan<const std::uint32_t>{d_raw.pointer, count},
        DeviceSpan<std::uint8_t>{d_bytes.pointer, expected.size() - 1U}, execution);
    EXPECT_EQ(status.code, pernix::cuda::StatusCode::BufferTooSmall);
}

template <std::size_t... I>
void all_integer_widths(const Execution& execution, std::index_sequence<I...>) {
    (integer_case<static_cast<unsigned>(I + 1U), 64>(execution), ...);
    (integer_case<static_cast<unsigned>(I + 1U), 128>(execution), ...);
    (integer_case<static_cast<unsigned>(I + 1U), 256>(execution), ...);
    (integer_case<static_cast<unsigned>(I + 1U), 512>(execution), ...);
    (integer_case<static_cast<unsigned>(I + 1U), 1024>(execution), ...);
}

template <typename FloatT>
void pipeline_matrix(const Execution& execution) {
    for (unsigned bits = 1; bits <= 32; ++bits) {
        for (const auto block_bytes : block_sizes) {
            constexpr std::size_t blocks = 2;
            const auto values_per_block = static_cast<std::size_t>(block_bytes) * 8U / bits;
            std::vector<FloatT> input(values_per_block * blocks);
            const FloatT signed_limit = bits == 1 ? FloatT{1} : std::ldexp(FloatT{1}, static_cast<int>(bits - 1U));
            for (std::size_t i = 0; i < input.size(); ++i) {
                const int centered = static_cast<int>((i * 13U) % 31U) - 15;
                input[i] = static_cast<FloatT>(centered) * signed_limit / FloatT{16};
            }
            std::vector<std::uint8_t> expected(block_bytes * blocks);
            ASSERT_TRUE(pernix::validation::compress_oracle<FloatT>(input, bits, block_bytes, FloatT{1}, expected));
            std::vector<FloatT> expected_decoded(input.size());

            DeviceBuffer<FloatT> d_input(input.size());
            DeviceBuffer<std::uint8_t> d_packed(expected.size() + 2U);
            DeviceBuffer<std::uint8_t> d_fused_packed(expected.size() + 2U);
            DeviceBuffer<FloatT> d_output(input.size());
            DeviceBuffer<std::byte> d_scratch(input.size() * sizeof(std::uint32_t));
            ASSERT_TRUE(d_input.valid() && d_packed.valid() && d_fused_packed.valid() && d_output.valid() && d_scratch.valid());
            ASSERT_TRUE(to_device(d_input.pointer, input));
            auto status = pernix::cuda::RuntimePipeline<FloatT>::compress(
                DeviceSpan<const FloatT>{d_input.pointer, input.size()}, FloatT{1},
                DeviceSpan<std::uint8_t>{d_packed.pointer, expected.size()},
                DeviceSpan<std::byte>{d_scratch.pointer, d_scratch.count}, bits, block_bytes, blocks, execution);
            ASSERT_TRUE(status) << status.message() << " width=" << bits << " block=" << block_bytes;
            ASSERT_TRUE(pernix::cuda::synchronize(execution));
            std::vector<std::uint8_t> actual(expected.size());
            ASSERT_TRUE(to_host(actual, d_packed.pointer));
            EXPECT_EQ(actual, expected) << "width=" << bits << " block=" << block_bytes;

            ASSERT_EQ(cudaMemset(d_fused_packed.pointer, 0xa5, d_fused_packed.count), cudaSuccess);
            status = pernix::cuda::RuntimePipeline<FloatT>::compress(
                DeviceSpan<const FloatT>{d_input.pointer, input.size()}, FloatT{1},
                DeviceSpan<std::uint8_t>{d_fused_packed.pointer + 1U, expected.size()}, DeviceSpan<std::byte>{},
                bits, block_bytes, blocks, execution, RoundingMode::NearestEven,
                pernix::cuda::PipelineStrategy::Fused);
            ASSERT_TRUE(status) << status.message() << " fused width=" << bits << " block=" << block_bytes;
            ASSERT_TRUE(pernix::cuda::synchronize(execution));
            std::vector<std::uint8_t> actual_fused(d_fused_packed.count);
            ASSERT_TRUE(to_host(actual_fused, d_fused_packed.pointer));
            EXPECT_EQ(actual_fused.front(), 0xa5U);
            EXPECT_EQ(actual_fused.back(), 0xa5U);
            EXPECT_TRUE(std::equal(expected.begin(), expected.end(), actual_fused.begin() + 1))
                << "fused width=" << bits << " block=" << block_bytes;

            for (const bool signed_values : {false, true}) {
                ASSERT_TRUE(pernix::validation::dequantize_oracle<FloatT>(expected, bits, block_bytes, blocks,
                                                                           FloatT{0.25}, signed_values, expected_decoded));
                status = pernix::cuda::RuntimePipeline<FloatT>::decompress(
                    DeviceSpan<const std::uint8_t>{d_packed.pointer, expected.size()}, FloatT{0.25},
                    DeviceSpan<FloatT>{d_output.pointer, input.size()},
                    DeviceSpan<std::byte>{d_scratch.pointer, d_scratch.count}, bits, block_bytes, blocks,
                    signed_values, execution);
                ASSERT_TRUE(status) << status.message();
                ASSERT_TRUE(pernix::cuda::synchronize(execution));
                std::vector<FloatT> decoded(input.size());
                ASSERT_TRUE(to_host(decoded, d_output.pointer));
                EXPECT_EQ(decoded, expected_decoded) << "width=" << bits << " block=" << block_bytes
                                                      << " signed=" << signed_values;

                status = pernix::cuda::RuntimePipeline<FloatT>::decompress(
                    DeviceSpan<const std::uint8_t>{d_fused_packed.pointer + 1U, expected.size()}, FloatT{0.25},
                    DeviceSpan<FloatT>{d_output.pointer, input.size()}, DeviceSpan<std::byte>{},
                    bits, block_bytes, blocks, signed_values, execution, RoundingMode::NearestEven,
                    pernix::cuda::PipelineStrategy::Fused);
                ASSERT_TRUE(status) << status.message() << " fused width=" << bits << " block=" << block_bytes;
                ASSERT_TRUE(pernix::cuda::synchronize(execution));
                ASSERT_TRUE(to_host(decoded, d_output.pointer));
                EXPECT_EQ(decoded, expected_decoded) << "fused width=" << bits << " block=" << block_bytes
                                                     << " signed=" << signed_values;
            }
        }
    }
}

template <typename FloatT>
void fused_rounding_matrix(const Execution& execution) {
    constexpr unsigned block_bytes = 64;
    constexpr std::array<int, 4> host_modes{FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO};
    const RoundingEnvironmentGuard rounding_guard{};
    for (unsigned bits = 1; bits <= 32; ++bits) {
        const auto values_per_block = static_cast<std::size_t>(block_bytes) * 8U / bits;
        std::vector<FloatT> input(values_per_block);
        std::vector<std::uint32_t> raw(values_per_block);
        std::uint32_t state = 0x243f6a88U ^ (bits * 0x9e3779b9U);
        for (std::size_t i = 0; i < values_per_block; ++i) {
            input[i] = static_cast<FloatT>(static_cast<int>(i % 19U) - 9) + FloatT{0.5};
            state ^= state << 13U;
            state ^= state >> 17U;
            state ^= state << 5U;
            raw[i] = state;
        }
        input[0] = FloatT{0.5};
        if (input.size() > 1) input[1] = FloatT{-0.5};
        if (input.size() > 2) input[2] = std::numeric_limits<FloatT>::quiet_NaN();
        if (input.size() > 3) input[3] = std::numeric_limits<FloatT>::infinity();
        if (input.size() > 4) input[4] = -std::numeric_limits<FloatT>::infinity();
        if (input.size() > 5) input[5] = std::numeric_limits<FloatT>::denorm_min();

        DeviceBuffer<FloatT> d_input(input.size());
        DeviceBuffer<std::uint8_t> d_packed(block_bytes + 2U);
        DeviceBuffer<FloatT> d_output(values_per_block);
        ASSERT_TRUE(d_input.valid() && d_packed.valid() && d_output.valid());
        ASSERT_TRUE(to_device(d_input.pointer, input));
        for (std::size_t mode_index = 0; mode_index < rounding_modes.size(); ++mode_index) {
            ASSERT_EQ(std::fesetround(host_modes[mode_index]), 0);
            std::vector<std::uint8_t> expected(block_bytes);
            ASSERT_TRUE(pernix::validation::compress_oracle<FloatT>(input, bits, block_bytes, FloatT{1}, expected));
            ASSERT_EQ(cudaMemset(d_packed.pointer, 0xa5, d_packed.count), cudaSuccess);
            const auto status = pernix::cuda::RuntimePipeline<FloatT>::compress_fused(
                DeviceSpan<const FloatT>{d_input.pointer, input.size()}, FloatT{1},
                DeviceSpan<std::uint8_t>{d_packed.pointer + 1U, expected.size()}, bits, block_bytes, 1,
                execution, rounding_modes[mode_index]);
            ASSERT_TRUE(status) << status.message() << " width=" << bits << " mode=" << mode_index;
            ASSERT_TRUE(pernix::cuda::synchronize(execution));
            std::vector<std::uint8_t> actual(d_packed.count);
            ASSERT_TRUE(to_host(actual, d_packed.pointer));
            EXPECT_EQ(actual.front(), 0xa5U);
            EXPECT_EQ(actual.back(), 0xa5U);
            EXPECT_TRUE(std::equal(expected.begin(), expected.end(), actual.begin() + 1))
                << "compression width=" << bits << " mode=" << mode_index;

            std::vector<std::uint8_t> raw_packed(block_bytes);
            ASSERT_TRUE(pernix::validation::pack_raw_values(raw, bits, block_bytes, raw_packed));
            ASSERT_EQ(cudaMemcpy(d_packed.pointer + 1U, raw_packed.data(), raw_packed.size(), cudaMemcpyHostToDevice), cudaSuccess);
            for (const bool signed_values : {false, true}) {
                std::vector<FloatT> expected_values(values_per_block);
                ASSERT_TRUE(pernix::validation::dequantize_oracle<FloatT>(raw_packed, bits, block_bytes, 1,
                    static_cast<FloatT>(0.1), signed_values, expected_values));
                const auto decode_status = pernix::cuda::RuntimePipeline<FloatT>::decompress_fused(
                    DeviceSpan<const std::uint8_t>{d_packed.pointer + 1U, block_bytes}, static_cast<FloatT>(0.1),
                    DeviceSpan<FloatT>{d_output.pointer, values_per_block}, bits, block_bytes, 1,
                    signed_values, execution, rounding_modes[mode_index]);
                ASSERT_TRUE(decode_status) << decode_status.message() << " width=" << bits << " mode=" << mode_index;
                ASSERT_TRUE(pernix::cuda::synchronize(execution));
                std::vector<FloatT> actual_values(values_per_block);
                ASSERT_TRUE(to_host(actual_values, d_output.pointer));
                EXPECT_EQ(actual_values, expected_values)
                    << "decompression width=" << bits << " mode=" << mode_index << " signed=" << signed_values;
            }
        }
    }
}

template <typename FloatT>
void dequantize_rounding_modes(const Execution& execution) {
    const std::array<std::int32_t, 7> signed_values{
        INT32_MIN, -16777217, -3, -1, 1, 16777217, INT32_MAX};
    const std::array<std::uint32_t, 7> unsigned_values{
        0U, 1U, 0x7fffffffU, 0x80000000U, 0x80000001U, 0xfffffffdU, UINT32_MAX};
    constexpr FloatT scale = static_cast<FloatT>(0.1);
    DeviceBuffer<std::int32_t> d_signed(signed_values.size());
    DeviceBuffer<std::uint32_t> d_unsigned(unsigned_values.size());
    DeviceBuffer<FloatT> d_signed_output(signed_values.size());
    DeviceBuffer<FloatT> d_unsigned_output(unsigned_values.size());
    ASSERT_TRUE(d_signed.valid() && d_unsigned.valid() && d_signed_output.valid() && d_unsigned_output.valid());
    ASSERT_EQ(cudaMemcpy(d_signed.pointer, signed_values.data(), sizeof(signed_values), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_unsigned.pointer, unsigned_values.data(), sizeof(unsigned_values), cudaMemcpyHostToDevice), cudaSuccess);

    constexpr std::array<int, 4> host_modes{FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO};
    const RoundingEnvironmentGuard rounding_guard{};
    for (std::size_t mode_index = 0; mode_index < rounding_modes.size(); ++mode_index) {
        ASSERT_EQ(std::fesetround(host_modes[mode_index]), 0);
        ASSERT_TRUE(pernix::cuda::Dequantizer<FloatT>::signed_values(
            DeviceSpan<const std::int32_t>{d_signed.pointer, signed_values.size()}, scale,
            DeviceSpan<FloatT>{d_signed_output.pointer, signed_values.size()}, execution, rounding_modes[mode_index]));
        ASSERT_TRUE(pernix::cuda::Dequantizer<FloatT>::unsigned_values(
            DeviceSpan<const std::uint32_t>{d_unsigned.pointer, unsigned_values.size()}, scale,
            DeviceSpan<FloatT>{d_unsigned_output.pointer, unsigned_values.size()}, execution, rounding_modes[mode_index]));
        ASSERT_TRUE(pernix::cuda::synchronize(execution));

        std::array<FloatT, signed_values.size()> actual_signed{};
        std::array<FloatT, unsigned_values.size()> actual_unsigned{};
        ASSERT_EQ(cudaMemcpy(actual_signed.data(), d_signed_output.pointer, sizeof(actual_signed), cudaMemcpyDeviceToHost), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(actual_unsigned.data(), d_unsigned_output.pointer, sizeof(actual_unsigned), cudaMemcpyDeviceToHost), cudaSuccess);
        for (std::size_t i = 0; i < signed_values.size(); ++i) {
            volatile FloatT converted = static_cast<FloatT>(signed_values[i]);
            volatile FloatT expected = converted * scale;
            EXPECT_EQ(actual_signed[i], static_cast<FloatT>(expected)) << "mode=" << mode_index << " index=" << i;
        }
        for (std::size_t i = 0; i < unsigned_values.size(); ++i) {
            volatile FloatT converted = static_cast<FloatT>(unsigned_values[i]);
            volatile FloatT expected = converted * scale;
            EXPECT_EQ(actual_unsigned[i], static_cast<FloatT>(expected)) << "mode=" << mode_index << " index=" << i;
        }
    }
}

template <typename FloatT>
void rounding_matrix(const Execution& execution) {
    const std::array<FloatT, 10> values{FloatT{1.5}, FloatT{2.5}, FloatT{-1.5}, FloatT{-2.5},
        FloatT{0.5}, FloatT{-0.5}, FloatT{3.25}, FloatT{-3.25}, FloatT{0}, FloatT{-0.0}};
    DeviceBuffer<FloatT> d_input(values.size());
    DeviceBuffer<std::int32_t> d_output(values.size());
    ASSERT_TRUE(d_input.valid() && d_output.valid());
    ASSERT_EQ(cudaMemcpy(d_input.pointer, values.data(), sizeof(values), cudaMemcpyHostToDevice), cudaSuccess);
    const std::array<int, 4> host_modes{FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO};
    const RoundingEnvironmentGuard rounding_guard{};
    for (std::size_t m = 0; m < rounding_modes.size(); ++m) {
        ASSERT_EQ(std::fesetround(host_modes[m]), 0);
        for (unsigned bits = 1; bits <= 32; ++bits) {
            ASSERT_TRUE(pernix::cuda::RuntimeQuantizer<FloatT>::enqueue(
                DeviceSpan<const FloatT>{d_input.pointer, values.size()}, FloatT{1}, bits,
                DeviceSpan<std::int32_t>{d_output.pointer, values.size()}, execution, rounding_modes[m]));
            ASSERT_TRUE(pernix::cuda::synchronize(execution));
            std::array<std::int32_t, values.size()> actual{};
            ASSERT_EQ(cudaMemcpy(actual.data(), d_output.pointer, sizeof(actual), cudaMemcpyDeviceToHost), cudaSuccess);
            for (std::size_t i = 0; i < values.size(); ++i)
                EXPECT_EQ(actual[i], pernix::validation::quantize_oracle(values[i], FloatT{1}, bits))
                    << "width=" << bits << " mode=" << m << " index=" << i;
        }
    }
    dequantize_rounding_modes<FloatT>(execution);
}

TEST(CudaDevice, DetectsDeviceAndQueuesExplicitStreamWork) {
    int count = 0;
    auto status = pernix::cuda::device_count(count);
    if (!status) GTEST_SKIP() << "CUDA device discovery unavailable: " << status.message();
    if (count == 0) GTEST_SKIP() << "No CUDA device is visible to the test process";
    pernix::cuda::DeviceProperties properties{};
    ASSERT_TRUE(pernix::cuda::device_properties(0, properties));
    EXPECT_GE(properties.major * 10 + properties.minor, 61);
    Execution execution{};
    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    ASSERT_TRUE(pernix::cuda::current_execution(execution, stream));
    DeviceBuffer<float> d_input(3);
    DeviceBuffer<std::int32_t> d_output(3);
    ASSERT_TRUE(d_input.valid() && d_output.valid());
    const std::array<float, 3> input{1.5F, -2.5F, 4.0F};
    ASSERT_EQ(cudaMemcpyAsync(d_input.pointer, input.data(), sizeof(input), cudaMemcpyHostToDevice, stream), cudaSuccess);
    status = pernix::cuda::Quantizer<12, float>::enqueue(
        DeviceSpan<const float>{d_input.pointer, input.size()}, 1.0F,
        DeviceSpan<std::int32_t>{d_output.pointer, input.size()}, execution);
    ASSERT_TRUE(status) << status.message();
    ASSERT_TRUE(pernix::cuda::synchronize(execution));
    std::array<std::int32_t, 3> actual{};
    ASSERT_EQ(cudaMemcpy(actual.data(), d_output.pointer, sizeof(actual), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(actual, (std::array<std::int32_t, 3>{2, -2, 4}));

    cudaStream_t second_stream{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&second_stream, cudaStreamNonBlocking), cudaSuccess);
    Execution second_execution{};
    ASSERT_TRUE(pernix::cuda::current_execution(second_execution, second_stream));
    DeviceBuffer<float> second_input(input.size());
    DeviceBuffer<std::int32_t> second_output(input.size());
    ASSERT_TRUE(second_input.valid() && second_output.valid());
    const std::array<float, 3> second_values{-7.5F, 0.5F, 9.0F};
    ASSERT_EQ(cudaMemcpyAsync(d_input.pointer, input.data(), sizeof(input), cudaMemcpyHostToDevice, stream), cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(second_input.pointer, second_values.data(), sizeof(second_values),
                              cudaMemcpyHostToDevice, second_stream), cudaSuccess);
    ASSERT_TRUE((pernix::cuda::Quantizer<12, float>::enqueue(
        DeviceSpan<const float>{d_input.pointer, input.size()}, 1.0F,
        DeviceSpan<std::int32_t>{d_output.pointer, input.size()}, execution)));
    ASSERT_TRUE((pernix::cuda::Quantizer<12, float>::enqueue(
        DeviceSpan<const float>{second_input.pointer, second_values.size()}, 1.0F,
        DeviceSpan<std::int32_t>{second_output.pointer, second_values.size()}, second_execution)));
    ASSERT_TRUE(pernix::cuda::synchronize(execution));
    ASSERT_TRUE(pernix::cuda::synchronize(second_execution));
    std::array<std::int32_t, 3> second_actual{};
    ASSERT_EQ(cudaMemcpy(second_actual.data(), second_output.pointer, sizeof(second_actual), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(second_actual, (std::array<std::int32_t, 3>{-8, 0, 9}));
    EXPECT_EQ(cudaStreamDestroy(second_stream), cudaSuccess);
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(CudaInteger, EveryWidthAndCompressedBlockMatchesIndependentOracle) {
    Execution execution{};
    if (!available(execution)) GTEST_SKIP() << "CUDA device unavailable";
    all_integer_widths(execution, std::make_index_sequence<32>{});
}

TEST(CudaInterop, Avx2AndCudaSharePackedBytes) {
    Execution execution{};
    if (!available(execution)) GTEST_SKIP() << "CUDA device unavailable";
    if (!pernix::detail::backend_available<pernix::backend::AVX2>())
        GTEST_SKIP() << "AVX2 is not compiled or available on this host";

    constexpr unsigned bits = 12;
    constexpr unsigned block_bytes = 128;
    constexpr std::size_t codec_blocks = 2;
    constexpr std::size_t values_per_block = block_bytes * 8U / bits;
    constexpr std::size_t value_count = codec_blocks * values_per_block;
    constexpr std::size_t packed_bytes = codec_blocks * block_bytes;
    std::vector<std::uint32_t> values(value_count);
    std::uint32_t state = 0x7f4a7c15U;
    for (auto& value : values) {
        state ^= state << 13U;
        state ^= state >> 17U;
        state ^= state << 5U;
        value = state;
    }

    std::vector<std::uint8_t> expected(packed_bytes);
    ASSERT_TRUE(pernix::validation::pack_raw_values(values, bits, block_bytes, expected));
    std::vector<std::uint32_t> expected_unpacked(value_count);
    for (std::size_t i = 0; i < value_count; ++i) expected_unpacked[i] = values[i] & 0x0fffU;
    std::vector<std::uint8_t> avx2_bytes(packed_bytes);
    ASSERT_EQ((pernix::Packer<pernix::backend::AVX2, bits, block_bytes, std::uint32_t>::pack_blocks(
        values, avx2_bytes, static_cast<std::uint32_t>(codec_blocks))), PERNIX_STATUS_OK);
    EXPECT_EQ(avx2_bytes, expected);

    DeviceBuffer<std::uint32_t> device_values(value_count);
    DeviceBuffer<std::uint32_t> device_unpacked(value_count);
    DeviceBuffer<std::uint8_t> device_avx2_bytes(packed_bytes);
    DeviceBuffer<std::uint8_t> device_cuda_bytes(packed_bytes);
    ASSERT_TRUE(device_values.valid() && device_unpacked.valid() && device_avx2_bytes.valid() && device_cuda_bytes.valid());
    ASSERT_EQ(cudaMemcpy(device_avx2_bytes.pointer, avx2_bytes.data(), packed_bytes, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_TRUE((pernix::cuda::Unpacker<bits, block_bytes>::enqueue(
        {device_avx2_bytes.pointer, packed_bytes}, {device_unpacked.pointer, value_count}, execution)));
    ASSERT_TRUE(pernix::cuda::synchronize(execution));
    std::vector<std::uint32_t> cuda_decoded(value_count);
    ASSERT_EQ(cudaMemcpy(cuda_decoded.data(), device_unpacked.pointer, value_count * sizeof(std::uint32_t),
                         cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cuda_decoded, expected_unpacked);

    ASSERT_EQ(cudaMemcpy(device_values.pointer, values.data(), value_count * sizeof(std::uint32_t),
                         cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_TRUE((pernix::cuda::Packer<bits, block_bytes, std::uint32_t>::enqueue(
        {device_values.pointer, value_count}, {device_cuda_bytes.pointer, packed_bytes}, execution)));
    ASSERT_TRUE(pernix::cuda::synchronize(execution));
    std::vector<std::uint8_t> cuda_bytes(packed_bytes);
    ASSERT_EQ(cudaMemcpy(cuda_bytes.data(), device_cuda_bytes.pointer, packed_bytes, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cuda_bytes, expected);

    std::vector<std::uint32_t> avx2_decoded(value_count);
    ASSERT_EQ((pernix::Unpacker<pernix::backend::AVX2, bits, block_bytes>::unpack_blocks(
        cuda_bytes, avx2_decoded, static_cast<std::uint32_t>(codec_blocks))), PERNIX_STATUS_OK);
    EXPECT_EQ(avx2_decoded, expected_unpacked);
}

TEST(CudaInterop, ScalarCompressionAndFusedDevicePipelinesShareBytes) {
    Execution execution{};
    if (!available(execution)) GTEST_SKIP() << "CUDA device unavailable";

    constexpr unsigned bits = 12;
    constexpr unsigned block_bytes = 128;
    constexpr std::uint32_t codec_blocks = 3;
    constexpr std::size_t values_per_block = block_bytes * 8U / bits;
    constexpr std::size_t value_count = codec_blocks * values_per_block;
    constexpr std::size_t packed_bytes = codec_blocks * block_bytes;
    using CpuCompressor = pernix::Compressor<pernix::backend::Scalar, bits, block_bytes, float>;
    using CpuDecompressor = pernix::Decompressor<pernix::backend::Scalar, bits, block_bytes, float>;

    std::vector<float> input(value_count);
    for (std::size_t i = 0; i < value_count; ++i)
        input[i] = static_cast<float>(static_cast<int>((i * 17U) % 61U) - 30) * 0.125F;
    std::vector<std::uint8_t> cpu_bytes(packed_bytes);
    ASSERT_EQ(CpuCompressor::compress_blocks(input, 1.0F, cpu_bytes, codec_blocks), PERNIX_STATUS_OK);
    std::vector<float> cpu_decoded(value_count);
    ASSERT_EQ(CpuDecompressor::decompress_blocks(cpu_bytes, 0.25F, cpu_decoded, codec_blocks, true),
              PERNIX_STATUS_OK);

    DeviceBuffer<float> device_input(value_count);
    DeviceBuffer<float> device_output(value_count);
    DeviceBuffer<std::uint8_t> device_cpu_bytes(packed_bytes);
    DeviceBuffer<std::uint8_t> device_fused_bytes(packed_bytes);
    ASSERT_TRUE(device_input.valid() && device_output.valid() && device_cpu_bytes.valid() && device_fused_bytes.valid());
    ASSERT_TRUE(to_device(device_input.pointer, input));
    ASSERT_EQ(cudaMemcpy(device_cpu_bytes.pointer, cpu_bytes.data(), packed_bytes, cudaMemcpyHostToDevice), cudaSuccess);

    ASSERT_TRUE(pernix::cuda::RuntimePipeline<float>::compress_fused(
        DeviceSpan<const float>{device_input.pointer, value_count}, 1.0F,
        DeviceSpan<std::uint8_t>{device_fused_bytes.pointer, packed_bytes}, bits, block_bytes, codec_blocks,
        execution));
    ASSERT_TRUE(pernix::cuda::synchronize(execution));
    std::vector<std::uint8_t> fused_bytes(packed_bytes);
    ASSERT_TRUE(to_host(fused_bytes, device_fused_bytes.pointer));
    EXPECT_EQ(fused_bytes, cpu_bytes);

    ASSERT_TRUE(pernix::cuda::RuntimePipeline<float>::decompress_fused(
        DeviceSpan<const std::uint8_t>{device_cpu_bytes.pointer, packed_bytes}, 0.25F,
        DeviceSpan<float>{device_output.pointer, value_count}, bits, block_bytes, codec_blocks, true, execution));
    ASSERT_TRUE(pernix::cuda::synchronize(execution));
    std::vector<float> decoded_from_cpu_bytes(value_count);
    ASSERT_TRUE(to_host(decoded_from_cpu_bytes, device_output.pointer));
    EXPECT_EQ(decoded_from_cpu_bytes, cpu_decoded);

    std::vector<float> cpu_decoded_cuda_bytes(value_count);
    ASSERT_EQ(CpuDecompressor::decompress_blocks(fused_bytes, 0.25F, cpu_decoded_cuda_bytes, codec_blocks, true),
              PERNIX_STATUS_OK);
    EXPECT_EQ(cpu_decoded_cuda_bytes, cpu_decoded);
}

TEST(CudaPipeline, F32AllWidthsAndLayoutsMatchCpuBytesAndDecode) {
    Execution execution{};
    if (!available(execution)) GTEST_SKIP() << "CUDA device unavailable";
    pipeline_matrix<float>(execution);
}

TEST(CudaPipeline, F64AllWidthsAndLayoutsMatchCpuBytesAndDecode) {
    Execution execution{};
    if (!available(execution)) GTEST_SKIP() << "CUDA device unavailable";
    pipeline_matrix<double>(execution);
}

TEST(CudaPipeline, FusedCompressionAndDecompressionHonorAllRoundingModes) {
    Execution execution{};
    if (!available(execution)) GTEST_SKIP() << "CUDA device unavailable";
    fused_rounding_matrix<float>(execution);
    fused_rounding_matrix<double>(execution);
}

TEST(CudaPipeline, FusedStrategyAdvertisesZeroGlobalWorkspace) {
    std::size_t runtime_workspace = 123U;
    ASSERT_TRUE(pernix::cuda::RuntimePipeline<float>::workspace_bytes(
        pernix::cuda::PipelineStrategy::Fused, 12, 128, 7, runtime_workspace));
    EXPECT_EQ(runtime_workspace, 0U);
    std::size_t typed_workspace = 123U;
    ASSERT_TRUE((pernix::cuda::FusedPipeline<12, 128, float>::workspace_bytes(7, typed_workspace)));
    EXPECT_EQ(typed_workspace, 0U);
    const auto capability = std::find_if(pernix::cuda::pipeline_capabilities.begin(),
        pernix::cuda::pipeline_capabilities.end(), [](const auto& entry) {
            return entry.strategy == pernix::cuda::PipelineStrategy::Fused;
        });
    ASSERT_NE(capability, pernix::cuda::pipeline_capabilities.end());
    EXPECT_FALSE(capability->requires_global_workspace);
    EXPECT_TRUE(capability->supports_compression && capability->supports_decompression);
    EXPECT_EQ(pernix::cuda::RuntimePipeline<float>::workspace_bytes(
        static_cast<pernix::cuda::PipelineStrategy>(0xffU), 12, 128, 7, runtime_workspace).code,
        pernix::cuda::StatusCode::InvalidArgument);
}

TEST(CudaPipeline, TypedFusedPipelineRunsDeviceResidentStages) {
    Execution execution{};
    if (!available(execution)) GTEST_SKIP() << "CUDA device unavailable";
    constexpr unsigned bits = 12;
    constexpr unsigned block_bytes = 128;
    constexpr std::size_t blocks = 2;
    constexpr std::size_t values = blocks * block_bytes * 8U / bits;
    std::vector<float> input(values);
    for (std::size_t i = 0; i < values; ++i)
        input[i] = static_cast<float>(static_cast<int>(i % 23U) - 11) * 0.25F;
    std::vector<std::uint8_t> expected(blocks * block_bytes);
    ASSERT_TRUE(pernix::validation::compress_oracle<float>(input, bits, block_bytes, 1.0F, expected));
    DeviceBuffer<float> d_input(values);
    DeviceBuffer<std::uint8_t> d_packed(expected.size());
    DeviceBuffer<float> d_output(values);
    ASSERT_TRUE(d_input.valid() && d_packed.valid() && d_output.valid());
    ASSERT_TRUE(to_device(d_input.pointer, input));
    ASSERT_TRUE((pernix::cuda::FusedPipeline<bits, block_bytes, float>::compress(
        DeviceSpan<const float>{d_input.pointer, values}, 1.0F,
        DeviceSpan<std::uint8_t>{d_packed.pointer, expected.size()}, blocks, execution)));
    ASSERT_TRUE(pernix::cuda::synchronize(execution));
    std::vector<std::uint8_t> actual(expected.size());
    ASSERT_TRUE(to_host(actual, d_packed.pointer));
    EXPECT_EQ(actual, expected);
    ASSERT_TRUE((pernix::cuda::FusedPipeline<bits, block_bytes, float>::decompress(
        DeviceSpan<const std::uint8_t>{d_packed.pointer, expected.size()}, 0.5F,
        DeviceSpan<float>{d_output.pointer, values}, blocks, true, execution)));
    ASSERT_TRUE(pernix::cuda::synchronize(execution));
    std::vector<float> decoded(values);
    ASSERT_TRUE(to_host(decoded, d_output.pointer));
    std::vector<float> expected_decoded(values);
    ASSERT_TRUE(pernix::validation::dequantize_oracle<float>(expected, bits, block_bytes, blocks,
        0.5F, true, expected_decoded));
    EXPECT_EQ(decoded, expected_decoded);
}

TEST(CudaNumerics, F32RoundingModes) {
    Execution execution{};
    if (!available(execution)) GTEST_SKIP() << "CUDA device unavailable";
    rounding_matrix<float>(execution);
}

TEST(CudaNumerics, F64RoundingModes) {
    Execution execution{};
    if (!available(execution)) GTEST_SKIP() << "CUDA device unavailable";
    rounding_matrix<double>(execution);
}

TEST(CudaNumerics, HandlesExceptionalQuantizationAndFullUnsignedDomain) {
    Execution execution{};
    if (!available(execution)) GTEST_SKIP() << "CUDA device unavailable";
    const std::array<float, 5> exceptional{0.0F, -0.0F, std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
    DeviceBuffer<float> d_exceptional(exceptional.size());
    DeviceBuffer<std::int32_t> d_quantized(exceptional.size());
    ASSERT_TRUE(d_exceptional.valid() && d_quantized.valid());
    ASSERT_EQ(cudaMemcpy(d_exceptional.pointer, exceptional.data(), sizeof(exceptional), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_TRUE((pernix::cuda::Quantizer<32, float>::enqueue(
        DeviceSpan<const float>{d_exceptional.pointer, exceptional.size()}, 1.0F,
        DeviceSpan<std::int32_t>{d_quantized.pointer, exceptional.size()}, execution)));
    ASSERT_TRUE(pernix::cuda::synchronize(execution));
    std::array<std::int32_t, exceptional.size()> quantized{};
    ASSERT_EQ(cudaMemcpy(quantized.data(), d_quantized.pointer, sizeof(quantized), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(quantized, (std::array<std::int32_t, 5>{0, 0, 0, INT32_MAX, INT32_MIN}));

    const std::array<std::uint32_t, 8> values{0U, 1U, 0x7fffffffU, 0x80000000U,
        0x80000001U, 0xffffff00U, 0xfffffffeU, 0xffffffffU};
    DeviceBuffer<std::uint32_t> d_values(values.size());
    DeviceBuffer<float> d_decoded(values.size());
    ASSERT_TRUE(d_values.valid() && d_decoded.valid());
    ASSERT_EQ(cudaMemcpy(d_values.pointer, values.data(), sizeof(values), cudaMemcpyHostToDevice), cudaSuccess);
    for (const auto mode : rounding_modes) {
        ASSERT_TRUE(pernix::cuda::Dequantizer<float>::unsigned_values(
            DeviceSpan<const std::uint32_t>{d_values.pointer, values.size()}, 0.125F,
            DeviceSpan<float>{d_decoded.pointer, values.size()}, execution, mode));
        ASSERT_TRUE(pernix::cuda::synchronize(execution));
        std::array<float, values.size()> decoded{};
        ASSERT_EQ(cudaMemcpy(decoded.data(), d_decoded.pointer, sizeof(decoded), cudaMemcpyDeviceToHost), cudaSuccess);
        const auto host_mode = mode == RoundingMode::NearestEven ? FE_TONEAREST :
            mode == RoundingMode::Downward ? FE_DOWNWARD : mode == RoundingMode::Upward ? FE_UPWARD : FE_TOWARDZERO;
        const int saved_mode = std::fegetround();
        ASSERT_EQ(std::fesetround(host_mode), 0);
        for (std::size_t i = 0; i < values.size(); ++i) {
            const float expected = static_cast<float>(values[i]) * 0.125F;
            EXPECT_EQ(decoded[i], expected) << "mode=" << static_cast<int>(mode) << " index=" << i;
        }
        ASSERT_EQ(std::fesetround(saved_mode), 0);
    }
}

TEST(CudaValidation, RejectsInvalidInputBeforeChangingOutput) {
    Execution execution{};
    if (!available(execution)) GTEST_SKIP() << "CUDA device unavailable";
    constexpr std::int32_t marker = 0x12345678;
    DeviceBuffer<std::int32_t> d_output(1);
    ASSERT_TRUE(d_output.valid());
    ASSERT_EQ(cudaMemcpy(d_output.pointer, &marker, sizeof(marker), cudaMemcpyHostToDevice), cudaSuccess);
    DeviceBuffer<float> d_valid_input(1);
    ASSERT_TRUE(d_valid_input.valid());
    const float valid_value = 2.0F;
    ASSERT_EQ(cudaMemcpy(d_valid_input.pointer, &valid_value, sizeof(valid_value), cudaMemcpyHostToDevice), cudaSuccess);
    const Execution invalid_execution{};
    const auto invalid_context = pernix::cuda::Quantizer<12, float>::enqueue(
        DeviceSpan<const float>{d_valid_input.pointer, 1}, 1.0F,
        DeviceSpan<std::int32_t>{d_output.pointer, 1}, invalid_execution);
    EXPECT_EQ(invalid_context.code, pernix::cuda::StatusCode::InvalidDevice);
    std::int32_t actual = 0;
    ASSERT_EQ(cudaMemcpy(&actual, d_output.pointer, sizeof(actual), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(actual, marker);
    const auto status = pernix::cuda::Quantizer<12, float>::enqueue(
        DeviceSpan<const float>{nullptr, 1}, 1.0F, DeviceSpan<std::int32_t>{d_output.pointer, 1}, execution);
    EXPECT_EQ(status.code, pernix::cuda::StatusCode::InvalidArgument);
    ASSERT_EQ(cudaMemcpy(&actual, d_output.pointer, sizeof(actual), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(actual, marker);

    DeviceBuffer<float> shared(2);
    ASSERT_TRUE(shared.valid());
    const auto overlap = pernix::cuda::RuntimeQuantizer<float>::enqueue(
        DeviceSpan<const float>{shared.pointer, 1}, 1.0F, 12,
        DeviceSpan<std::int32_t>{reinterpret_cast<std::int32_t*>(shared.pointer), 1}, execution);
    EXPECT_EQ(overlap.code, pernix::cuda::StatusCode::InvalidArgument);

    std::array<std::uint8_t, 64> packed_host{};
    DeviceBuffer<std::uint8_t> packed(64);
    DeviceBuffer<float> pipeline_output(64);
    DeviceBuffer<std::byte> scratch(257);
    ASSERT_TRUE(packed.valid() && pipeline_output.valid() && scratch.valid());
    ASSERT_EQ(cudaMemcpy(packed.pointer, packed_host.data(), packed_host.size(), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemset(pipeline_output.pointer, 0x7b, pipeline_output.count * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMemset(scratch.pointer, 0x5a, scratch.count), cudaSuccess);
    const auto misaligned_workspace = pernix::cuda::RuntimePipeline<float>::decompress(
        DeviceSpan<const std::uint8_t>{packed.pointer, packed.count}, 1.0F,
        DeviceSpan<float>{pipeline_output.pointer, pipeline_output.count},
        DeviceSpan<std::byte>{scratch.pointer + 1U, scratch.count - 1U}, 8, 64, 1, true, execution);
    EXPECT_EQ(misaligned_workspace.code, pernix::cuda::StatusCode::InvalidArgument);

    const auto invalid_rounding = pernix::cuda::RuntimePipeline<float>::decompress(
        DeviceSpan<const std::uint8_t>{packed.pointer, packed.count}, 1.0F,
        DeviceSpan<float>{pipeline_output.pointer, pipeline_output.count},
        DeviceSpan<std::byte>{scratch.pointer, scratch.count}, 8, 64, 1, true, execution,
        static_cast<RoundingMode>(0xffU));
    EXPECT_EQ(invalid_rounding.code, pernix::cuda::StatusCode::InvalidArgument);
    std::array<std::byte, 257> scratch_after{};
    ASSERT_EQ(cudaMemcpy(scratch_after.data(), scratch.pointer, scratch_after.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_TRUE(std::all_of(scratch_after.begin(), scratch_after.end(), [](const std::byte value) {
        return value == std::byte{0x5a};
    }));
}
}  // namespace
