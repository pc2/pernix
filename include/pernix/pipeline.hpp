#ifndef PERNIX_PIPELINE_HPP
#define PERNIX_PIPELINE_HPP

#include <pernix/compressor.hpp>
#include <pernix/decompressor.hpp>

namespace pernix {
template <typename BackendTag, unsigned Bits, usize BlockBytes = detail::fixed_block_size, typename FloatT = f32>
struct Pipeline {
    using Compressor   = pernix::Compressor<BackendTag, Bits, BlockBytes, FloatT>;
    using Decompressor = pernix::Decompressor<BackendTag, Bits, BlockBytes, FloatT>;
};
}  // namespace pernix

#endif  // PERNIX_PIPELINE_HPP
