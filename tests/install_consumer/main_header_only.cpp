#include <pernix/compressor.hpp>
#include <pernix/decompressor.hpp>

#include <array>
#include <cmath>

int main() {
    using Encoder = pernix::Compressor<pernix::backend::Scalar, 8, 64, float>;
    using Decoder = pernix::Decompressor<pernix::backend::Scalar, 8, 64, float>;

    std::array<float, Encoder::layout_type::values> input{};
    std::array<std::uint8_t, Encoder::layout_type::bytes> compressed{};
    std::array<float, Decoder::layout_type::values> restored{};
    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(static_cast<int>(i % 17U) - 8) * 0.125F;
    }
    if (Encoder::compress(input, 8.0F, compressed) != PERNIX_STATUS_OK ||
        Decoder::decompress(compressed, 0.125F, restored) != PERNIX_STATUS_OK) {
        return 1;
    }
    for (std::size_t i = 0; i < input.size(); ++i) {
        if (std::abs(input[i] - restored[i]) > 0.0F) {
            return 2;
        }
    }
    return 0;
}
