#ifndef PERNIX_OPERATIONS_HPP
#define PERNIX_OPERATIONS_HPP

#include <pernix/backend/scalar.hpp>

#include <span>
#include <type_traits>

namespace pernix {
template <typename BackendTag, unsigned Bits, typename FloatT = f32>
class Quantizer {
    static_assert(Bits >= 1 && Bits <= detail::max_bit_width, "PERNIX supports bit widths 1 through 32");
    static_assert(std::is_same_v<FloatT, f32> || std::is_same_v<FloatT, f64>, "PERNIX supports f32 and f64 values");

public:
    using value_type = FloatT;

    static pernix_status quantize(const std::span<const FloatT> input, const FloatT inverse_scale,
                                 const std::span<detail::SignedQuantizedValue> output) {
        return detail::backend_implementation<BackendTag>::template quantize<Bits>(input, inverse_scale, output);
    }
};

template <typename BackendTag, unsigned Bits, typename FloatT = f32>
class Dequantizer {
    static_assert(Bits >= 1 && Bits <= detail::max_bit_width, "PERNIX supports bit widths 1 through 32");
    static_assert(std::is_same_v<FloatT, f32> || std::is_same_v<FloatT, f64>, "PERNIX supports f32 and f64 values");

public:
    using value_type = FloatT;

    template <typename IntegerT>
        requires(std::is_same_v<IntegerT, detail::SignedQuantizedValue> || std::is_same_v<IntegerT, detail::UnsignedQuantizedValue>)
    static pernix_status dequantize(const std::span<const IntegerT> input, const FloatT scale, const std::span<FloatT> output) {
        return detail::backend_implementation<BackendTag>::template dequantize<Bits>(input, scale, output);
    }
};

template <typename BackendTag, unsigned Bits, usize BlockBytes = detail::fixed_block_size,
          typename IntegerT = detail::RawPackedValue>
class Packer {
    static_assert(Bits >= 1 && Bits <= detail::max_bit_width, "PERNIX supports bit widths 1 through 32");
    static_assert(detail::is_valid_block_size(static_cast<u32>(BlockBytes)), "unsupported PERNIX block size");
    static_assert(std::is_same_v<IntegerT, detail::SignedQuantizedValue> || std::is_same_v<IntegerT, detail::RawPackedValue>,
                  "PERNIX packing accepts signed quantized values or raw uint32 values");

public:
    using value_type  = IntegerT;
    using layout_type = detail::BlockLayout<Bits, BlockBytes>;

    static pernix_status pack(const std::span<const IntegerT> input, const std::span<u8> output) {
        return detail::backend_implementation<BackendTag>::template pack<Bits, BlockBytes>(input, output);
    }

    static pernix_status pack_blocks(const std::span<const IntegerT> input, const std::span<u8> output, const u32 blocks) {
        return detail::backend_implementation<BackendTag>::template pack_blocks<Bits, BlockBytes>(input, output, blocks);
    }
};

template <typename BackendTag, unsigned Bits, usize BlockBytes = detail::fixed_block_size>
class Unpacker {
    static_assert(Bits >= 1 && Bits <= detail::max_bit_width, "PERNIX supports bit widths 1 through 32");
    static_assert(detail::is_valid_block_size(static_cast<u32>(BlockBytes)), "unsupported PERNIX block size");

public:
    using value_type  = detail::RawPackedValue;
    using layout_type = detail::BlockLayout<Bits, BlockBytes>;

    static pernix_status unpack(const std::span<const u8> input, const std::span<detail::RawPackedValue> output) {
        return detail::backend_implementation<BackendTag>::template unpack<Bits, BlockBytes>(input, output);
    }

    static pernix_status unpack_blocks(const std::span<const u8> input, const std::span<detail::RawPackedValue> output, const u32 blocks) {
        return detail::backend_implementation<BackendTag>::template unpack_blocks<Bits, BlockBytes>(input, output, blocks);
    }
};
}  // namespace pernix

#endif  // PERNIX_OPERATIONS_HPP
