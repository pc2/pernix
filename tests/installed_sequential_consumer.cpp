#include <pernix/pernix.hpp>

#include <vector>

int main() {
    constexpr unsigned bits = 12;
    constexpr std::size_t block_bytes = 64;
    constexpr std::size_t values_per_block = block_bytes * 8 / bits;
    constexpr u32 blocks = 2;

    if (pernix::execution::openmp_available()) return 1;

    std::vector<float> input(values_per_block * blocks, 0.25F);
    std::vector<u8> output(block_bytes * blocks);
    using Codec = pernix::Compressor<pernix::backend::Scalar, bits, block_bytes, float>;
    return Codec::compress_blocks(input, 4.0F, output, blocks) == PERNIX_STATUS_OK ? 0 : 2;
}
