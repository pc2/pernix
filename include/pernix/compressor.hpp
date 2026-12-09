#ifndef PERNIX_COMPRESSOR_HPP
#define PERNIX_COMPRESSOR_HPP

#include <pernix/backend/scalar.hpp>

#include <span>
#include <type_traits>

namespace pernix {
template <typename BackendTag, unsigned Bits, usize BlockBytes = detail::fixed_block_size, typename FloatT = f32>
class Compressor {
    static_assert(std::is_same_v<FloatT, f32> || std::is_same_v<FloatT, f64>, "PERNIX supports f32 and f64 values");
    using Layout = detail::BlockLayout<Bits, BlockBytes>;

public:
    using backend_type = BackendTag;
    using value_type   = FloatT;
    using layout_type  = Layout;

    static pernix_status compress(const std::span<const FloatT> input, const FloatT inverse_scale, const std::span<u8> output) {
        return detail::backend_implementation<BackendTag>::template compress_block<Bits, BlockBytes>(input, inverse_scale, output);
    }

    static pernix_status compress_blocks(const std::span<const FloatT> input, const FloatT inverse_scale, const std::span<u8> output,
                                         const u32 blocks) {
        return detail::backend_implementation<BackendTag>::template compress_blocks<Bits, BlockBytes>(input, inverse_scale, output, blocks);
    }
};
}  // namespace pernix

#endif  // PERNIX_COMPRESSOR_HPP
