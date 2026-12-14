#include <pernix/pernix.hpp>

#include <array>
#include <cstddef>
#include <cstdint>

int main() {
    constexpr unsigned bits = 12;
    constexpr std::size_t block_bytes = 64;
    using Layout = pernix::detail::BlockLayout<bits, block_bytes>;
    using SVE = pernix::backend::SVE;

    if (!pernix::detail::backend_implementation<SVE>::available()) return 0;

    std::array<float, Layout::values> input{};
    for (std::size_t index = 0; index < input.size(); ++index)
        input[index] = static_cast<float>(static_cast<int>(index % 31U) - 15) / 4.0F;

    std::array<pernix::detail::SignedQuantizedValue, Layout::values> quantized{};
    std::array<std::uint8_t, block_bytes> signed_bytes{};
    std::array<pernix::detail::RawPackedValue, Layout::values> raw{};
    std::array<pernix::detail::SignedQuantizedValue, Layout::values> signed_codes{};
    std::array<float, Layout::values> restored{};
    constexpr float inverse_scale = 128.0F;
    constexpr float scale = 1.0F / inverse_scale;

    using Quantizer = pernix::Quantizer<SVE, bits, float>;
    using SignedPacker = pernix::Packer<SVE, bits, block_bytes, pernix::detail::SignedQuantizedValue>;
    using RawPacker = pernix::Packer<SVE, bits, block_bytes, pernix::detail::RawPackedValue>;
    using Unpacker = pernix::Unpacker<SVE, bits, block_bytes>;
    using Dequantizer = pernix::Dequantizer<SVE, bits, float>;
    if (Quantizer::quantize(input, inverse_scale, quantized) != PERNIX_STATUS_OK ||
        SignedPacker::pack(quantized, signed_bytes) != PERNIX_STATUS_OK ||
        Unpacker::unpack(signed_bytes, raw) != PERNIX_STATUS_OK)
        return 1;

    for (std::size_t index = 0; index < raw.size(); ++index)
        signed_codes[index] = pernix::detail::sign_extend<bits>(raw[index]);
    if (Dequantizer::template dequantize<pernix::detail::SignedQuantizedValue>(signed_codes, scale, restored) !=
        PERNIX_STATUS_OK)
        return 2;

    std::array<pernix::detail::RawPackedValue, Layout::values> raw_codes{};
    std::array<pernix::detail::RawPackedValue, Layout::values> raw_roundtrip{};
    std::array<std::uint8_t, block_bytes> raw_bytes{};
    for (std::size_t index = 0; index < raw_codes.size(); ++index)
        raw_codes[index] = 0x80000000U + static_cast<std::uint32_t>(index * 13U);
    if (RawPacker::pack(raw_codes, raw_bytes) != PERNIX_STATUS_OK ||
        Unpacker::unpack(raw_bytes, raw_roundtrip) != PERNIX_STATUS_OK)
        return 3;
    constexpr std::uint32_t raw_mask = (std::uint32_t{1} << bits) - 1U;
    for (std::size_t index = 0; index < raw_codes.size(); ++index)
        if (raw_roundtrip[index] != (raw_codes[index] & raw_mask)) return 4;

    std::array<double, Layout::values> double_input{};
    std::array<pernix::detail::SignedQuantizedValue, Layout::values> double_codes{};
    std::array<double, Layout::values> double_restored{};
    for (std::size_t index = 0; index < double_input.size(); ++index)
        double_input[index] = static_cast<double>(static_cast<int>(index % 17U) - 8) / 8.0;
    using DoubleQuantizer = pernix::Quantizer<SVE, bits, double>;
    using DoubleDequantizer = pernix::Dequantizer<SVE, bits, double>;
    if (DoubleQuantizer::quantize(double_input, 64.0, double_codes) != PERNIX_STATUS_OK ||
        DoubleDequantizer::template dequantize<pernix::detail::SignedQuantizedValue>(double_codes, 1.0 / 64.0,
                                                                                    double_restored) != PERNIX_STATUS_OK)
        return 5;

    using Compressor = pernix::StagedCompressor<SVE, SVE, pernix::ScalarQuantizationPolicy,
                                                 pernix::ScalarPackingPolicy, bits, block_bytes, float>;
    using Decompressor = pernix::StagedDecompressor<SVE, SVE, pernix::ScalarUnpackingPolicy,
                                                     pernix::ScalarDequantizationPolicy, bits, block_bytes, float>;
    using ScalarQuantizerSvePacker = pernix::StagedCompressor<pernix::backend::Scalar, SVE,
                                                               pernix::ScalarQuantizationPolicy,
                                                               pernix::ScalarPackingPolicy, bits, block_bytes, float>;
    std::array<std::uint8_t, block_bytes> pipeline_bytes{}, mixed_bytes{};
    std::array<float, Layout::values> pipeline_values{};
    if (Compressor::compress(input, inverse_scale, pipeline_bytes) != PERNIX_STATUS_OK ||
        Decompressor::decompress(pipeline_bytes, scale, pipeline_values, true) != PERNIX_STATUS_OK ||
        ScalarQuantizerSvePacker::compress(input, inverse_scale, mixed_bytes) != PERNIX_STATUS_OK)
        return 6;
    if (pipeline_bytes != signed_bytes || mixed_bytes != signed_bytes) return 7;

    if (pernix::detail::backend_implementation<pernix::backend::NEON>::available()) {
        using NeonQuantizerSvePacker = pernix::StagedCompressor<pernix::backend::NEON, SVE,
                                                                 pernix::ScalarQuantizationPolicy,
                                                                 pernix::ScalarPackingPolicy, bits, block_bytes, float>;
        std::array<std::uint8_t, block_bytes> neon_mixed_bytes{};
        if (NeonQuantizerSvePacker::compress(input, inverse_scale, neon_mixed_bytes) != PERNIX_STATUS_OK ||
            neon_mixed_bytes != signed_bytes)
            return 8;
    }
    return 0;
}
