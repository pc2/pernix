#include <pernix/pernix.hpp>

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <vector>

int main() {
    constexpr unsigned kBits = 12;
    constexpr std::size_t kBlockBytes = 64;
    using Layout = pernix::detail::BlockLayout<kBits, kBlockBytes>;
    if (!pernix::detail::backend_implementation<pernix::backend::SVE2>::available()) {
        std::cout << "SVE2 stages are unavailable on this CPU; example skipped\n";
        return 0;
    }

    std::vector<std::uint32_t> raw(Layout::values);
    std::vector<std::int32_t> signed_values(Layout::values);
    for (std::size_t index = 0; index < raw.size(); ++index) {
        raw[index] = static_cast<std::uint32_t>((index * 97U) & 0xfffU);
        signed_values[index] = static_cast<std::int32_t>(raw[index]) - 2048;
    }
    std::vector<std::uint8_t> raw_bytes(Layout::bytes), signed_bytes(Layout::bytes);
    std::vector<std::uint32_t> raw_output(Layout::values);
    if (pernix::Packer<pernix::backend::SVE2, kBits, kBlockBytes, std::uint32_t>::pack(raw, raw_bytes) != PERNIX_STATUS_OK ||
        pernix::Packer<pernix::backend::SVE2, kBits, kBlockBytes, std::int32_t>::pack(signed_values, signed_bytes) != PERNIX_STATUS_OK ||
        pernix::Unpacker<pernix::backend::SVE2, kBits, kBlockBytes>::unpack(raw_bytes, raw_output) != PERNIX_STATUS_OK)
        return 1;

    std::vector<float> signal(Layout::values);
    for (std::size_t index = 0; index < signal.size(); ++index)
        signal[index] = static_cast<float>(static_cast<int>(index % 31U) - 15) / 15.0F;
    std::vector<float> decoded(Layout::values);
    std::vector<std::uint8_t> pipeline_bytes(Layout::bytes);

    if (pernix::detail::backend_implementation<pernix::backend::SVE>::available()) {
        using SveCompressor = pernix::StagedCompressor<pernix::backend::SVE, pernix::backend::SVE2,
            pernix::ScalarQuantizationPolicy, pernix::ScalarPackingPolicy, kBits, kBlockBytes, float>;
        using SveDecompressor = pernix::StagedDecompressor<pernix::backend::SVE2, pernix::backend::SVE,
            pernix::ScalarUnpackingPolicy, pernix::ScalarDequantizationPolicy, kBits, kBlockBytes, float>;
        if (SveCompressor::compress(signal, 2047.0F, pipeline_bytes) != PERNIX_STATUS_OK ||
            SveDecompressor::decompress(pipeline_bytes, 1.0F / 2047.0F, decoded, true) != PERNIX_STATUS_OK)
            return 1;
    }

    using ScalarCompressor = pernix::StagedCompressor<pernix::backend::Scalar, pernix::backend::SVE2,
        pernix::ScalarQuantizationPolicy, pernix::ScalarPackingPolicy, kBits, kBlockBytes, float>;
    using ScalarDecompressor = pernix::StagedDecompressor<pernix::backend::SVE2, pernix::backend::Scalar,
        pernix::ScalarUnpackingPolicy, pernix::ScalarDequantizationPolicy, kBits, kBlockBytes, float>;
    if (ScalarCompressor::compress(signal, 2047.0F, pipeline_bytes) != PERNIX_STATUS_OK ||
        ScalarDecompressor::decompress(pipeline_bytes, 1.0F / 2047.0F, decoded, true) != PERNIX_STATUS_OK)
        return 1;

    std::cout << "SVE2 raw, signed, and Scalar+SVE2 examples passed";
    if (pernix::detail::backend_implementation<pernix::backend::SVE>::available())
        std::cout << "; SVE+SVE2 pipeline passed";
    std::cout << '\n';
    return 0;
}
