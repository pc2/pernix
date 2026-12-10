#ifndef PERNIX_BENCHMARKS_OPERATIONS_STAGE_SUPPORT_HPP
#define PERNIX_BENCHMARKS_OPERATIONS_STAGE_SUPPORT_HPP

#include <pernix/pernix.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>

#include <benchmark/benchmark.h>
#include <validation/metrics.hpp>

#include "../common/benchmark_case.hpp"
#include "../common/metrics.hpp"

namespace pernix::benchmarks::stage_support {
template <typename FloatT>
using QuantizeFunction = pernix_status (*)(std::span<const FloatT>, FloatT, std::span<detail::SignedQuantizedValue>);

template <typename FloatT>
using DequantizeSignedFunction = pernix_status (*)(std::span<const detail::SignedQuantizedValue>, FloatT, std::span<FloatT>);

template <typename FloatT>
using DequantizeUnsignedFunction = pernix_status (*)(std::span<const detail::RawPackedValue>, FloatT, std::span<FloatT>);

template <typename IntegerT>
using PackFunction = pernix_status (*)(std::span<const IntegerT>, std::span<u8>);

template <typename IntegerT>
using PackBatchFunction = pernix_status (*)(std::span<const IntegerT>, std::span<u8>, u32);

using UnpackFunction      = pernix_status (*)(std::span<const u8>, std::span<detail::RawPackedValue>);
using UnpackBatchFunction = pernix_status (*)(std::span<const u8>, std::span<detail::RawPackedValue>, u32);

template <typename FloatT>
struct UnaryFloatStage {
    QuantizeFunction<FloatT> kernel;
    QuantizeFunction<FloatT> api;
};

template <typename FloatT>
struct DequantizeStages {
    DequantizeSignedFunction<FloatT> signed_kernel;
    DequantizeSignedFunction<FloatT> signed_api;
    DequantizeUnsignedFunction<FloatT> unsigned_kernel;
    DequantizeUnsignedFunction<FloatT> unsigned_api;
};

template <typename IntegerT>
struct PackStages {
    PackFunction<IntegerT> single_kernel;
    PackFunction<IntegerT> single_api;
    PackBatchFunction<IntegerT> batch_kernel;
    PackBatchFunction<IntegerT> batch_api;
};

struct UnpackStages {
    UnpackFunction single_kernel;
    UnpackFunction single_api;
    UnpackBatchFunction batch_kernel;
    UnpackBatchFunction batch_api;
};

template <unsigned Bits, typename FloatT>
pernix_status quantize_kernel(const std::span<const FloatT> input, const FloatT inverse_scale,
                              const std::span<detail::SignedQuantizedValue> output) {
    detail::backend_implementation<backend::Scalar>::template quantize_unchecked<Bits>(input, inverse_scale, output);
    return PERNIX_STATUS_OK;
}

template <unsigned Bits, typename FloatT>
pernix_status quantize_api(const std::span<const FloatT> input, const FloatT inverse_scale,
                           const std::span<detail::SignedQuantizedValue> output) {
    return Quantizer<backend::Scalar, Bits, FloatT>::quantize(input, inverse_scale, output);
}

template <unsigned Bits, typename FloatT>
pernix_status dequantize_signed_kernel(const std::span<const detail::SignedQuantizedValue> input, const FloatT scale,
                                      const std::span<FloatT> output) {
    detail::backend_implementation<backend::Scalar>::template dequantize_unchecked<Bits>(input, scale, output);
    return PERNIX_STATUS_OK;
}

template <unsigned Bits, typename FloatT>
pernix_status dequantize_signed_api(const std::span<const detail::SignedQuantizedValue> input, const FloatT scale,
                                   const std::span<FloatT> output) {
    return Dequantizer<backend::Scalar, Bits, FloatT>::template dequantize<detail::SignedQuantizedValue>(input, scale, output);
}

template <unsigned Bits, typename FloatT>
pernix_status dequantize_unsigned_kernel(const std::span<const detail::RawPackedValue> input, const FloatT scale,
                                        const std::span<FloatT> output) {
    detail::backend_implementation<backend::Scalar>::template dequantize_unchecked<Bits>(input, scale, output);
    return PERNIX_STATUS_OK;
}

template <unsigned Bits, typename FloatT>
pernix_status dequantize_unsigned_api(const std::span<const detail::RawPackedValue> input, const FloatT scale,
                                     const std::span<FloatT> output) {
    return Dequantizer<backend::Scalar, Bits, FloatT>::template dequantize<detail::RawPackedValue>(input, scale, output);
}

template <unsigned Bits, usize BlockBytes, typename IntegerT>
pernix_status pack_kernel(const std::span<const IntegerT> input, const std::span<u8> output) {
    detail::backend_implementation<backend::Scalar>::template pack_unchecked<Bits, BlockBytes>(input, output);
    return PERNIX_STATUS_OK;
}

template <unsigned Bits, usize BlockBytes, typename IntegerT>
pernix_status pack_api(const std::span<const IntegerT> input, const std::span<u8> output) {
    return Packer<backend::Scalar, Bits, BlockBytes, IntegerT>::pack(input, output);
}

template <unsigned Bits, usize BlockBytes, typename IntegerT>
pernix_status pack_blocks_kernel(const std::span<const IntegerT> input, const std::span<u8> output, const u32 blocks) {
    detail::backend_implementation<backend::Scalar>::template pack_blocks_unchecked<Bits, BlockBytes>(input, output, blocks);
    return PERNIX_STATUS_OK;
}

template <unsigned Bits, usize BlockBytes, typename IntegerT>
pernix_status pack_blocks_api(const std::span<const IntegerT> input, const std::span<u8> output, const u32 blocks) {
    return Packer<backend::Scalar, Bits, BlockBytes, IntegerT>::pack_blocks(input, output, blocks);
}

template <unsigned Bits, usize BlockBytes>
pernix_status unpack_kernel(const std::span<const u8> input, const std::span<detail::RawPackedValue> output) {
    detail::backend_implementation<backend::Scalar>::template unpack_unchecked<Bits, BlockBytes>(input, output);
    return PERNIX_STATUS_OK;
}

template <unsigned Bits, usize BlockBytes>
pernix_status unpack_api(const std::span<const u8> input, const std::span<detail::RawPackedValue> output) {
    return Unpacker<backend::Scalar, Bits, BlockBytes>::unpack(input, output);
}

template <unsigned Bits, usize BlockBytes>
pernix_status unpack_blocks_kernel(const std::span<const u8> input, const std::span<detail::RawPackedValue> output, const u32 blocks) {
    detail::backend_implementation<backend::Scalar>::template unpack_blocks_unchecked<Bits, BlockBytes>(input, output, blocks);
    return PERNIX_STATUS_OK;
}

template <unsigned Bits, usize BlockBytes>
pernix_status unpack_blocks_api(const std::span<const u8> input, const std::span<detail::RawPackedValue> output, const u32 blocks) {
    return Unpacker<backend::Scalar, Bits, BlockBytes>::unpack_blocks(input, output, blocks);
}

template <typename FloatT, std::size_t... Indices>
constexpr auto make_quantize_table(std::index_sequence<Indices...>) {
    return std::array<UnaryFloatStage<FloatT>, sizeof...(Indices)>{
        UnaryFloatStage<FloatT>{&quantize_kernel<static_cast<unsigned>(Indices + 1U), FloatT>,
                                &quantize_api<static_cast<unsigned>(Indices + 1U), FloatT>}...};
}

template <typename FloatT>
const UnaryFloatStage<FloatT>* select_quantize(const u8 bit_width) noexcept {
    static constexpr auto table = make_quantize_table<FloatT>(std::make_index_sequence<32>{});
    return bit_width >= 1 && bit_width <= table.size() ? &table[bit_width - 1U] : nullptr;
}

template <typename FloatT, std::size_t... Indices>
constexpr auto make_dequantize_table(std::index_sequence<Indices...>) {
    return std::array<DequantizeStages<FloatT>, sizeof...(Indices)>{
        DequantizeStages<FloatT>{&dequantize_signed_kernel<static_cast<unsigned>(Indices + 1U), FloatT>,
                                 &dequantize_signed_api<static_cast<unsigned>(Indices + 1U), FloatT>,
                                 &dequantize_unsigned_kernel<static_cast<unsigned>(Indices + 1U), FloatT>,
                                 &dequantize_unsigned_api<static_cast<unsigned>(Indices + 1U), FloatT>}...};
}

template <typename FloatT>
const DequantizeStages<FloatT>* select_dequantize(const u8 bit_width) noexcept {
    static constexpr auto table = make_dequantize_table<FloatT>(std::make_index_sequence<32>{});
    return bit_width >= 1 && bit_width <= table.size() ? &table[bit_width - 1U] : nullptr;
}

template <typename IntegerT, usize BlockBytes, std::size_t... Indices>
constexpr auto make_pack_table(std::index_sequence<Indices...>) {
    return std::array<PackStages<IntegerT>, sizeof...(Indices)>{
        PackStages<IntegerT>{&pack_kernel<static_cast<unsigned>(Indices + 1U), BlockBytes, IntegerT>,
                             &pack_api<static_cast<unsigned>(Indices + 1U), BlockBytes, IntegerT>,
                             &pack_blocks_kernel<static_cast<unsigned>(Indices + 1U), BlockBytes, IntegerT>,
                             &pack_blocks_api<static_cast<unsigned>(Indices + 1U), BlockBytes, IntegerT>}...};
}

template <typename IntegerT, usize BlockBytes>
const PackStages<IntegerT>* select_pack_width(const u8 bit_width) noexcept {
    static constexpr auto table = make_pack_table<IntegerT, BlockBytes>(std::make_index_sequence<32>{});
    return bit_width >= 1 && bit_width <= table.size() ? &table[bit_width - 1U] : nullptr;
}

template <usize BlockBytes, std::size_t... Indices>
constexpr auto make_unpack_table(std::index_sequence<Indices...>) {
    return std::array<UnpackStages, sizeof...(Indices)>{
        UnpackStages{&unpack_kernel<static_cast<unsigned>(Indices + 1U), BlockBytes>,
                     &unpack_api<static_cast<unsigned>(Indices + 1U), BlockBytes>,
                     &unpack_blocks_kernel<static_cast<unsigned>(Indices + 1U), BlockBytes>,
                     &unpack_blocks_api<static_cast<unsigned>(Indices + 1U), BlockBytes>}...};
}

template <usize BlockBytes>
const UnpackStages* select_unpack_width(const u8 bit_width) noexcept {
    static constexpr auto table = make_unpack_table<BlockBytes>(std::make_index_sequence<32>{});
    return bit_width >= 1 && bit_width <= table.size() ? &table[bit_width - 1U] : nullptr;
}

template <typename IntegerT>
const PackStages<IntegerT>* select_pack(const u8 bit_width, const u32 block_bytes) noexcept {
    switch (block_bytes) {
        case 64:
            return select_pack_width<IntegerT, 64>(bit_width);
        case 128:
            return select_pack_width<IntegerT, 128>(bit_width);
        case 256:
            return select_pack_width<IntegerT, 256>(bit_width);
        case 512:
            return select_pack_width<IntegerT, 512>(bit_width);
        case 1024:
            return select_pack_width<IntegerT, 1024>(bit_width);
        default:
            return nullptr;
    }
}

inline const UnpackStages* select_unpack(const u8 bit_width, const u32 block_bytes) noexcept {
    switch (block_bytes) {
        case 64:
            return select_unpack_width<64>(bit_width);
        case 128:
            return select_unpack_width<128>(bit_width);
        case 256:
            return select_unpack_width<256>(bit_width);
        case 512:
            return select_unpack_width<512>(bit_width);
        case 1024:
            return select_unpack_width<1024>(bit_width);
        default:
            return nullptr;
    }
}

template <typename SingleCall, typename RangeCall>
void execute(benchmark::State& state, const BenchmarkCase& benchmark_case, const validation::Workload& workload,
             SingleCall&& single_call, RangeCall&& range_call, const void* output) {
    unsigned actual_threads = 1;
    int warmup_status       = 0;
    if (benchmark_case.execution_policy == validation::ExecutionPolicy::OpenMp) {
        warmup_status = validation::execute_block_ranges(benchmark_case.execution_policy, workload.blocks,
                                                         benchmark_case.requested_threads, range_call, &actual_threads);
    } else if (benchmark_case.size.single_block) {
        warmup_status = single_call();
    } else {
        warmup_status = range_call(0, workload.blocks);
    }
    if (warmup_status != 0) {
        state.SkipWithError("stage operation warm-up failed");
        return;
    }

    for (auto _ : state) {
        static_cast<void>(_);
        int status = 0;
        if (benchmark_case.execution_policy == validation::ExecutionPolicy::OpenMp) {
            status = validation::execute_block_ranges(benchmark_case.execution_policy, workload.blocks,
                                                      benchmark_case.requested_threads, range_call);
        } else if (benchmark_case.size.single_block) {
            status = single_call();
        } else {
            status = range_call(0, workload.blocks);
        }
        if (status != 0) {
            state.SkipWithError("stage operation returned a non-success status");
            break;
        }
        benchmark::DoNotOptimize(output);
        benchmark::ClobberMemory();
    }
    add_counters(state, workload,
                 benchmark_case.execution_policy == validation::ExecutionPolicy::OpenMp ? benchmark_case.requested_threads : 1,
                 actual_threads, benchmark_case.operation);
}
}  // namespace pernix::benchmarks::stage_support

#endif  // PERNIX_BENCHMARKS_OPERATIONS_STAGE_SUPPORT_HPP
