#include <pernix/compressor.hpp>
#include <pernix/decompressor.hpp>

#include <array>
#include <iostream>

int main() {
    using Encoder = pernix::Compressor<pernix::backend::Scalar, 12, 64, float>;
    using Decoder = pernix::Decompressor<pernix::backend::Scalar, 12, 64, float>;

    std::array<float, Encoder::layout_type::values> input{};
    std::array<std::uint8_t, Encoder::layout_type::bytes> compressed{};
    std::array<float, Decoder::layout_type::values> output{};
    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(i) / 8.0F;
    }

    if (Encoder::compress(input, 16.0F, compressed) != PERNIX_STATUS_OK ||
        Decoder::decompress(compressed, 1.0F / 16.0F, output) != PERNIX_STATUS_OK) {
        return 1;
    }

    std::cout << "Typed scalar codec processed " << input.size() << " f32 values in one 64-byte block.\n";
    return 0;
}
