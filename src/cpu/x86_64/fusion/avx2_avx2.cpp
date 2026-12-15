#include "avx2_common.hpp"

namespace pernix::internal::x86_fusion {
using namespace avx2_detail;

pernix_status avx2_avx2_compress_f32(const u8 bits, const u32 block_bytes, const f32* input, const f32 inverse_scale,
                                    u8* output, const u32 blocks) noexcept {
    return compress_width<f32, Avx2PackWriter>(bits, block_bytes, input, inverse_scale, output, blocks);
}

pernix_status avx2_avx2_compress_f64(const u8 bits, const u32 block_bytes, const f64* input, const f64 inverse_scale,
                                    u8* output, const u32 blocks) noexcept {
    return compress_width<f64, Avx2PackWriter>(bits, block_bytes, input, inverse_scale, output, blocks);
}

pernix_status avx2_avx2_decompress_f32(const u8 bits, const u32 block_bytes, const u8* input, const f32 scale,
                                      f32* output, const u32 blocks, const bool sign_values) noexcept {
    return decompress_width<f32, Avx2Unpacker>(bits, block_bytes, input, scale, output, blocks, sign_values);
}

pernix_status avx2_avx2_decompress_f64(const u8 bits, const u32 block_bytes, const u8* input, const f64 scale,
                                      f64* output, const u32 blocks, const bool sign_values) noexcept {
    return decompress_width<f64, Avx2Unpacker>(bits, block_bytes, input, scale, output, blocks, sign_values);
}
}  // namespace pernix::internal::x86_fusion
