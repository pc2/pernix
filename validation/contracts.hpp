#ifndef PERNIX_VALIDATION_CONTRACTS_HPP
#define PERNIX_VALIDATION_CONTRACTS_HPP

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>

#include <pernix/detail/integer_representation.hpp>

namespace pernix::validation {
using SignedQuantizedValue   = pernix::detail::SignedQuantizedValue;
using UnsignedQuantizedValue = pernix::detail::UnsignedQuantizedValue;
using RawPackedValue         = UnsignedQuantizedValue;

template <typename IntegerT>
concept QuantizedIntegerRepresentation = std::same_as<IntegerT, SignedQuantizedValue> || std::same_as<IntegerT, UnsignedQuantizedValue>;

template <unsigned Bits>
concept FrameworkBitWidth = Bits >= 1 && Bits <= 32;

template <typename Adapter, unsigned Bits, typename FloatT>
concept QuantizerContract =
    FrameworkBitWidth<Bits> && std::floating_point<FloatT> &&
    requires(const Adapter& adapter, std::span<const FloatT> input, FloatT inverse_scale, std::span<SignedQuantizedValue> output) {
        { adapter.template quantize<Bits>(input, inverse_scale, output) } -> std::same_as<void>;
    };

template <typename Adapter, unsigned Bits, typename IntegerT, typename FloatT>
concept DequantizerContract = FrameworkBitWidth<Bits> && QuantizedIntegerRepresentation<IntegerT> && std::floating_point<FloatT> &&
                              requires(const Adapter& adapter, std::span<const IntegerT> input, FloatT scale, std::span<FloatT> output) {
                                  { adapter.template dequantize<Bits>(input, scale, output) } -> std::same_as<void>;
                              };

template <typename Adapter, unsigned Bits, std::size_t BlockBytes>
concept PackerContract = FrameworkBitWidth<Bits> && (BlockBytes > 0) &&
                         requires(const Adapter& adapter, std::span<const RawPackedValue> input, std::span<std::uint8_t> output) {
                             { adapter.template pack<Bits, BlockBytes>(input, output) } -> std::same_as<void>;
                         };

template <typename Adapter, unsigned Bits, std::size_t BlockBytes>
concept UnpackerContract = FrameworkBitWidth<Bits> && (BlockBytes > 0) &&
                           requires(const Adapter& adapter, std::span<const std::uint8_t> input, std::span<RawPackedValue> output) {
                               { adapter.template unpack<Bits, BlockBytes>(input, output) } -> std::same_as<void>;
                           };

template <typename Adapter, unsigned Bits, std::size_t BlockBytes, typename FloatT>
concept CompressorContract = FrameworkBitWidth<Bits> && (BlockBytes > 0) && std::floating_point<FloatT> &&
                             requires(const Adapter& adapter, std::span<const FloatT> input, FloatT inverse_scale,
                                      std::span<std::uint8_t> output, std::uint32_t blocks) {
                                 {
                                     adapter.template compress_blocks<Bits, BlockBytes>(input, inverse_scale, output, blocks)
                                 } -> std::same_as<int>;
                             };

template <typename Adapter, unsigned Bits, std::size_t BlockBytes, typename FloatT>
concept DecompressorContract = FrameworkBitWidth<Bits> && (BlockBytes > 0) && std::floating_point<FloatT> &&
                               requires(const Adapter& adapter, std::span<const std::uint8_t> input, FloatT scale, std::span<FloatT> output,
                                        std::uint32_t blocks, bool sign_values) {
                                   {
                                       adapter.template decompress_blocks<Bits, BlockBytes>(input, scale, output, blocks, sign_values)
                                   } -> std::same_as<int>;
                               };
}  // namespace pernix::validation

#endif  // PERNIX_VALIDATION_CONTRACTS_HPP
