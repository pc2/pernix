#include <pernix/pernix.hpp>

#include <array>
#include <cstddef>
#include <iostream>
#include <vector>

namespace {
constexpr unsigned bits = 12;
constexpr std::size_t block_bytes = 64;
using Layout = pernix::detail::BlockLayout<bits, block_bytes>;

template <typename NumericBackend, typename QuantBackend, typename PackBackend,
          typename UnpackBackend, typename DequantBackend, typename FloatT>
using CpuPipeline = pernix::Pipeline<NumericBackend, bits, block_bytes, FloatT,
    QuantBackend, PackBackend, pernix::ScalarQuantizationPolicy, pernix::ScalarPackingPolicy,
    UnpackBackend, DequantBackend, pernix::ScalarUnpackingPolicy, pernix::ScalarDequantizationPolicy>;

template <typename Pipeline, typename FloatT>
bool compare_strategies() {
    std::vector<FloatT> input(Layout::values);
    for (std::size_t index = 0; index < input.size(); ++index)
        input[index] = static_cast<FloatT>(static_cast<int>(index * 19U % 127U) - 63) / FloatT{8};
    std::array<u8, block_bytes> fused_bytes{}, staged_bytes{};
    std::array<FloatT, Layout::values> fused_values{}, staged_values{};
    pernix::PipelineReport report{};
    if (Pipeline::compress(input, FloatT{4}, fused_bytes, pernix::PipelineStrategy::Fused,
                           pernix::execution::Sequential{}, &report) != PERNIX_STATUS_OK ||
        report.actual != pernix::PipelineStrategy::Fused)
        return false;
    if (Pipeline::compress(input, FloatT{4}, staged_bytes, pernix::PipelineStrategy::Staged) != PERNIX_STATUS_OK ||
        fused_bytes != staged_bytes)
        return false;
    if (Pipeline::decompress(fused_bytes, FloatT{0.25}, fused_values, true,
                             pernix::PipelineStrategy::Fused, pernix::execution::Sequential{}, &report) != PERNIX_STATUS_OK ||
        report.actual != pernix::PipelineStrategy::Fused)
        return false;
    if (Pipeline::decompress(fused_bytes, FloatT{0.25}, staged_values, true,
                             pernix::PipelineStrategy::Staged) != PERNIX_STATUS_OK ||
        fused_values != staged_values)
        return false;
    return true;
}
}  // namespace

int main() {
    using NEON = pernix::backend::NEON;
    using SVE = pernix::backend::SVE;
    using SVE2 = pernix::backend::SVE2;
    bool ran = false;

    if (pernix::detail::backend_implementation<NEON>::available()) {
        ran = true;
        if (!compare_strategies<CpuPipeline<NEON, NEON, NEON, NEON, NEON, float>, float>() ||
            !compare_strategies<CpuPipeline<NEON, NEON, NEON, NEON, NEON, double>, double>()) return 1;
        std::cout << "NEON/NEON fused compression and decompression passed.\n";
    }
    if (pernix::detail::backend_implementation<SVE>::available()) {
        ran = true;
        if (!compare_strategies<CpuPipeline<SVE, SVE, SVE, SVE, SVE, float>, float>() ||
            !compare_strategies<CpuPipeline<SVE, SVE, SVE, SVE, SVE, double>, double>()) return 2;
        std::cout << "SVE/SVE fused compression and decompression passed.\n";
    }
    if (pernix::detail::backend_implementation<SVE2>::available()) {
        ran = true;
        if (!compare_strategies<CpuPipeline<SVE, SVE, SVE2, SVE2, SVE, float>, float>() ||
            !compare_strategies<CpuPipeline<SVE, SVE, SVE2, SVE2, SVE, double>, double>()) return 3;
        std::cout << "SVE/SVE2 fused compression and decompression passed.\n";
    }
    if (!ran) std::cout << "No compiled ARM fusion backend is available on this CPU.\n";
    return 0;
}
