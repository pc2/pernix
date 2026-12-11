#include <pernix/pernix.hpp>

#include <cstddef>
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
    return 0;
}
