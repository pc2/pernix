#include <pernix/pernix.hpp>

#include <array>
#include <cstddef>
#include <span>

int main() {
    constexpr unsigned bits = 12;
    constexpr std::size_t block_bytes = 64;
    using Layout = pernix::detail::BlockLayout<bits, block_bytes>;
    using NEON = pernix::backend::NEON;

    std::array<float, Layout::values> input{};
    for (std::size_t index = 0; index < input.size(); ++index)
        input[index] = static_cast<float>(static_cast<int>(index % 31U) - 15) / 4.0F;

    std::array<pernix::detail::SignedQuantizedValue, Layout::values> quantized{};
    std::array<std::uint8_t, block_bytes> compressed{};
    std::array<pernix::detail::RawPackedValue, Layout::values> raw{};
    std::array<float, Layout::values> restored{};
    constexpr float inverse_scale = 128.0F;
    constexpr float scale = 1.0F / inverse_scale;

    using Quantizer = pernix::Quantizer<NEON, bits, float>;
    using SignedPacker = pernix::Packer<NEON, bits, block_bytes, pernix::detail::SignedQuantizedValue>;
    using Unpacker = pernix::Unpacker<NEON, bits, block_bytes>;
    using Dequantizer = pernix::Dequantizer<NEON, bits, float>;
    if (Quantizer::quantize(input, inverse_scale, quantized) != PERNIX_STATUS_OK ||
        SignedPacker::pack(quantized, compressed) != PERNIX_STATUS_OK ||
        Unpacker::unpack(compressed, raw) != PERNIX_STATUS_OK)
        return 1;

    std::array<pernix::detail::RawPackedValue, 4> unsigned_codes{0U, 1U, 0x80000000U, 0xffffffffU};
    std::array<float, unsigned_codes.size()> unsigned_values{};
    if (Dequantizer::template dequantize<pernix::detail::RawPackedValue>(unsigned_codes, scale, unsigned_values) !=
        PERNIX_STATUS_OK)
        return 2;

    for (std::size_t index = 0; index < raw.size(); ++index)
        quantized[index] = pernix::detail::sign_extend<bits>(raw[index]);
    if (Dequantizer::template dequantize<pernix::detail::SignedQuantizedValue>(quantized, scale, restored) != PERNIX_STATUS_OK)
        return 3;

    using Compressor = pernix::StagedCompressor<NEON, NEON, pernix::ScalarQuantizationPolicy,
                                                 pernix::ScalarPackingPolicy, bits, block_bytes, float>;
    using Decompressor = pernix::StagedDecompressor<NEON, NEON, pernix::ScalarUnpackingPolicy,
                                                     pernix::ScalarDequantizationPolicy, bits, block_bytes, float>;
    std::array<std::uint8_t, block_bytes> pipeline_bytes{};
    std::array<float, Layout::values> pipeline_values{};
    if (Compressor::compress(input, inverse_scale, pipeline_bytes) != PERNIX_STATUS_OK ||
        Decompressor::decompress(pipeline_bytes, scale, pipeline_values, true) != PERNIX_STATUS_OK)
        return 4;

    return pipeline_bytes == compressed ? 0 : 5;
}
