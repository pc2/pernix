#ifndef PERNIX_DECOMPRESSOR_HPP
#define PERNIX_DECOMPRESSOR_HPP

#include <pernix/backend/scalar.hpp>

#include <span>
#include <type_traits>

namespace pernix {
template <typename BackendTag, unsigned Bits, usize BlockBytes = detail::fixed_block_size, typename FloatT = f32>
class Decompressor {
    static_assert(std::is_same_v<FloatT, f32> || std::is_same_v<FloatT, f64>, "PERNIX supports f32 and f64 values");
    using Layout = detail::BlockLayout<Bits, BlockBytes>;

public:
    using backend_type = BackendTag;
    using value_type   = FloatT;
    using layout_type  = Layout;

    static pernix_status decompress(const std::span<const u8> input, const FloatT scale, const std::span<FloatT> output,
                                    const bool sign_values = true) {
        return detail::backend_implementation<BackendTag>::template decompress_block<Bits, BlockBytes>(input, scale, output, sign_values);
    }

    static pernix_status decompress_blocks(const std::span<const u8> input, const FloatT scale, const std::span<FloatT> output,
                                           const u32 blocks, const bool sign_values = true) {
        return detail::backend_implementation<BackendTag>::template decompress_blocks<Bits, BlockBytes>(input, scale, output, blocks,
                                                                                                        sign_values);
    }
};
}  // namespace pernix

#endif  // PERNIX_DECOMPRESSOR_HPP
