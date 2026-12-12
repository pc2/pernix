#include <pernix/pernix.hpp>

#include <cstddef>
#include <array>
#include <vector>

int main() {
    constexpr unsigned bits = 12;
    constexpr std::size_t block_bytes = 64;
    constexpr std::size_t values_per_block = block_bytes * 8 / bits;
    constexpr u32 blocks = 8;

    if (!pernix::execution::openmp_available()) return 1;

    std::vector<float> input(values_per_block * blocks, 0.25F);
    std::vector<u8> output(block_bytes * blocks);
    pernix::execution::Report report;
    const auto policy = pernix::execution::OpenMP{
        .threads = 2,
        .min_bytes_per_thread = 0,
        .force_parallel = true,
    };
    using Codec = pernix::Compressor<pernix::backend::Scalar, bits, block_bytes, float>;
    const auto status = Codec::compress_blocks(input, 4.0F, output, blocks, policy, &report);
    if (status != PERNIX_STATUS_OK) return 2;
    if (report.effective != pernix::execution::EffectivePolicy::OpenMPExecution) return 3;
    if (report.actual_threads == 0 || report.actual_threads > 2) return 4;
#if defined(PERNIX_BUILD_X86_AVX2_STAGES)
    if (pernix::detail::backend_available<pernix::backend::AVX2>()) {
        std::array<float, 8> stage_input{0.25F, -0.5F, 1.0F, -1.5F, 2.0F, -2.5F, 3.0F, -3.5F};
        std::array<i32, 8> scalar_quantized{}, avx2_quantized{};
        std::array<float, 8> scalar_values{}, avx2_values{};
        if (pernix::Quantizer<pernix::backend::Scalar, 12, float>::quantize(stage_input, 4.0F, scalar_quantized) !=
                PERNIX_STATUS_OK ||
            pernix::Quantizer<pernix::backend::AVX2, 12, float>::quantize(stage_input, 4.0F, avx2_quantized) !=
                PERNIX_STATUS_OK ||
            scalar_quantized != avx2_quantized) return 5;
        if (pernix::Dequantizer<pernix::backend::Scalar, 12, float>::dequantize<i32>(
                scalar_quantized, 0.25F, scalar_values) != PERNIX_STATUS_OK ||
            pernix::Dequantizer<pernix::backend::AVX2, 12, float>::dequantize<i32>(
                avx2_quantized, 0.25F, avx2_values) != PERNIX_STATUS_OK ||
            scalar_values != avx2_values) return 6;
    }
#endif
    return 0;
}
