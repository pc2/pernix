#ifndef PERNIX_ARM64_SVE2_REGISTER_PRIMITIVES_HPP
#define PERNIX_ARM64_SVE2_REGISTER_PRIMITIVES_HPP

#include <pernix/detail/integer_representation.hpp>

#include <arm_sve.h>

namespace pernix::internal::sve2_register {

inline svuint8_t narrow_exact_byte(const svuint32_t values) noexcept {
    const svuint16_t even_halfwords = svqxtnb_u32(values);
    const svuint16_t compact_halfwords = svuzp1_u16(even_halfwords, even_halfwords);
    const svuint8_t even_bytes = svqxtnb_u16(compact_halfwords);
    return svuzp1_u8(even_bytes, even_bytes);
}

template <unsigned Bits>
inline svuint32_t unpack_word_window(const svbool_t pg, const svuint32x2_t source_words,
                                     const svuint32_t absolute_word_index,
                                     const svuint32_t shift,
                                     const u32 first_word) noexcept {
    const svuint32_t relative_word = svsub_n_u32_x(pg, absolute_word_index, first_word);
    const svuint32_t low_word = svtbl2_u32(source_words, relative_word);
    const svuint32_t low = svlsr_u32_x(pg, low_word, shift);
    const svbool_t crosses_word = svcmpgt_n_u32(pg, shift, 32U - Bits);
    const svuint32_t high_index = svadd_n_u32_x(pg, relative_word, 1U);
    const svuint32_t high_word = svtbl2_u32(source_words, high_index);
    const svuint32_t left_shift = svsub_u32_x(pg, svdup_n_u32(32U), shift);
    const svuint32_t safe_left_shift = svsel_u32(crosses_word, left_shift, svdup_n_u32(0));
    svuint32_t high = svlsl_u32_x(pg, high_word, safe_left_shift);
    high = svsel_u32(crosses_word, high, svdup_n_u32(0));
    return svand_n_u32_x(pg, svorr_u32_x(pg, low, high), detail::bit_mask<Bits>());
}

}  // namespace pernix::internal::sve2_register

#endif  // PERNIX_ARM64_SVE2_REGISTER_PRIMITIVES_HPP
