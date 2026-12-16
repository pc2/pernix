#ifndef PERNIX_ARM64_SVE_REGISTER_PRIMITIVES_HPP
#define PERNIX_ARM64_SVE_REGISTER_PRIMITIVES_HPP

#include <pernix/detail/integer_representation.hpp>

#include <arm_sve.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

namespace pernix::internal::sve_register {

template <unsigned Bits>
inline constexpr i64 minimum = Bits == 1U ? i64{0} : -(i64{1} << (Bits - 1U));
template <unsigned Bits>
inline constexpr i64 maximum = Bits == 1U ? i64{1} : (i64{1} << (Bits - 1U)) - 1;

template <unsigned Bits>
constexpr float upper_bound_f32() noexcept {
    if constexpr (Bits > static_cast<unsigned>(std::numeric_limits<float>::digits + 1))
        return static_cast<float>(u64{1} << (Bits - 1U));
    else
        return static_cast<float>(maximum<Bits>);
}

template <unsigned Bits>
inline svint32_t quantize_f32(const svbool_t pg, svfloat32_t values, const float inverse_scale) noexcept {
    svfloat32_t scaled = svmul_n_f32_x(pg, values, inverse_scale);
    const svbool_t nan = svcmpuo_f32(pg, scaled, scaled);
    scaled = svsel_f32(nan, svdup_n_f32(0.0F), scaled);
    const svbool_t high = svcmpge_n_f32(pg, scaled, upper_bound_f32<Bits>());
    const svbool_t low = svcmple_n_f32(pg, scaled, static_cast<float>(minimum<Bits>));
    svfloat32_t safe = svsel_f32(high, svdup_n_f32(0.0F), scaled);
    safe = svsel_f32(low, svdup_n_f32(0.0F), safe);
    const svfloat32_t rounded = svrinti_f32_x(pg, safe);
    svint32_t result = svcvt_s32_f32_x(pg, rounded);
    result = svsel_s32(high, svdup_n_s32(static_cast<i32>(maximum<Bits>)), result);
    return svsel_s32(low, svdup_n_s32(static_cast<i32>(minimum<Bits>)), result);
}

template <unsigned Bits>
inline svint64_t quantize_f64(const svbool_t pg, svfloat64_t values, const double inverse_scale) noexcept {
    svfloat64_t scaled = svmul_n_f64_x(pg, values, inverse_scale);
    const svbool_t nan = svcmpuo_f64(pg, scaled, scaled);
    scaled = svsel_f64(nan, svdup_n_f64(0.0), scaled);
    const svbool_t high = svcmpge_n_f64(pg, scaled, static_cast<double>(maximum<Bits>));
    const svbool_t low = svcmple_n_f64(pg, scaled, static_cast<double>(minimum<Bits>));
    svfloat64_t safe = svsel_f64(high, svdup_n_f64(0.0), scaled);
    safe = svsel_f64(low, svdup_n_f64(0.0), safe);
    const svfloat64_t rounded = svrinti_f64_x(pg, safe);
    svint64_t result = svcvt_s64_f64_x(pg, rounded);
    result = svsel_s64(high, svdup_n_s64(maximum<Bits>), result);
    return svsel_s64(low, svdup_n_s64(minimum<Bits>), result);
}

template <unsigned Bits, unsigned Term>
inline svuint32_t accumulate_pack_term_u32(const svbool_t pg, svuint32_t source,
                                           const svuint32_t bit_offset,
                                           const svuint32_t accumulated) noexcept {
    source = svand_n_u32_x(pg, source, detail::bit_mask<Bits>());
    if constexpr (Term == 0U) {
        return svorr_u32_x(pg, accumulated, svlsr_u32_x(pg, source, bit_offset));
    } else {
        constexpr u32 bit_start = Term * Bits;
        const svuint32_t shift = svsub_u32_x(pg, svdup_n_u32(bit_start), bit_offset);
        const svbool_t contributes = svcmplt_n_u32(pg, shift, 32U);
        const svuint32_t safe_shift = svsel_u32(contributes, shift, svdup_n_u32(0));
        svuint32_t contribution = svlsl_u32_x(pg, source, safe_shift);
        contribution = svsel_u32(contributes, contribution, svdup_n_u32(0));
        return svorr_u32_x(pg, accumulated, contribution);
    }
}

template <unsigned Bits, unsigned Term>
inline svuint64_t accumulate_pack_term_u64(const svbool_t pg, svuint64_t source,
                                           const svuint64_t bit_offset,
                                           const svuint64_t accumulated) noexcept {
    source = svand_n_u64_x(pg, source, detail::bit_mask<Bits>());
    if constexpr (Term == 0U) {
        return svorr_u64_x(pg, accumulated, svlsr_u64_x(pg, source, bit_offset));
    } else {
        constexpr u64 bit_start = static_cast<u64>(Term) * Bits;
        const svuint64_t shift = svsub_u64_x(pg, svdup_n_u64(bit_start), bit_offset);
        const svbool_t contributes = svcmplt_n_u64(pg, shift, 32U);
        const svuint64_t safe_shift = svsel_u64(contributes, shift, svdup_n_u64(0));
        svuint64_t contribution = svlsl_u64_x(pg, source, safe_shift);
        contribution = svsel_u64(contributes, contribution, svdup_n_u64(0));
        return svorr_u64_x(pg, accumulated, contribution);
    }
}

template <unsigned Bits, unsigned Term>
inline svuint32_t add_float_pack_term_f32(const svbool_t pg, const svuint32_t first_index,
                                          const svuint32_t bit_offset, const float* input,
                                          const u32 input_count, const float inverse_scale,
                                          const svuint32_t accumulated) noexcept {
    const svuint32_t source_index = svadd_n_u32_x(pg, first_index, Term);
    const svbool_t valid_source = svcmplt_n_u32(pg, source_index, input_count);
    const svfloat32_t values = svld1_gather_u32index_f32(valid_source, input, source_index);
    const svint32_t quantized = quantize_f32<Bits>(valid_source, values, inverse_scale);
    svuint32_t source = svreinterpret_u32_s32(quantized);
    source = svsel_u32(valid_source, source, svdup_n_u32(0));
    return accumulate_pack_term_u32<Bits, Term>(pg, source, bit_offset, accumulated);
}

template <unsigned Bits, unsigned Term>
inline svuint64_t add_float_pack_term_f64(const svbool_t pg, const svuint64_t first_index,
                                          const svuint64_t bit_offset, const double* input,
                                          const u32 input_count, const double inverse_scale,
                                          const svuint64_t accumulated) noexcept {
    const svuint64_t source_index = svadd_n_u64_x(pg, first_index, Term);
    const svbool_t valid_source = svcmplt_n_u64(pg, source_index, input_count);
    const svfloat64_t values = svld1_gather_u64index_f64(valid_source, input, source_index);
    const svint64_t quantized = quantize_f64<Bits>(valid_source, values, inverse_scale);
    svuint64_t source = svreinterpret_u64_s64(quantized);
    source = svsel_u64(valid_source, source, svdup_n_u64(0));
    return accumulate_pack_term_u64<Bits, Term>(pg, source, bit_offset, accumulated);
}

template <unsigned Bits, std::size_t... Terms>
inline svuint32_t pack_float_word_lanes_f32(const svbool_t pg, const svuint32_t first_index,
                                            const svuint32_t bit_offset, const float* input,
                                            const u32 input_count, const float inverse_scale,
                                            const std::index_sequence<Terms...>) noexcept {
    svuint32_t result = svdup_n_u32(0);
    ((result = add_float_pack_term_f32<Bits, static_cast<unsigned>(Terms)>(
          pg, first_index, bit_offset, input, input_count, inverse_scale, result)), ...);
    return result;
}

template <unsigned Bits, std::size_t... Terms>
inline svuint64_t pack_float_word_lanes_f64(const svbool_t pg, const svuint64_t first_index,
                                            const svuint64_t bit_offset, const double* input,
                                            const u32 input_count, const double inverse_scale,
                                            const std::index_sequence<Terms...>) noexcept {
    svuint64_t result = svdup_n_u64(0);
    ((result = add_float_pack_term_f64<Bits, static_cast<unsigned>(Terms)>(
          pg, first_index, bit_offset, input, input_count, inverse_scale, result)), ...);
    return result;
}

template <unsigned Bits>
inline svuint32_t unpack_word_lanes(const svbool_t pg, const svuint32_t indices,
                                    const u32* words, const u32 word_count,
                                    const u32 first_word) noexcept {
    const svuint32_t bit_position = svmul_n_u32_x(pg, indices, Bits);
    const svuint32_t word_index = svsub_n_u32_x(pg, svlsr_n_u32_x(pg, bit_position, 5U), first_word);
    const svuint32_t shift = svand_n_u32_x(pg, bit_position, 31U);
    const svuint32_t low_word = svld1_gather_u32index_u32(pg, words, word_index);
    const svuint32_t low = svlsr_u32_x(pg, low_word, shift);
    const svbool_t crosses_word = svcmpgt_n_u32(pg, shift, 32U - Bits);
    const svuint32_t high_index = svadd_n_u32_x(pg, word_index, 1U);
    const svbool_t high_in_bounds = svcmplt_n_u32(pg, high_index, word_count);
    const svbool_t high_active = svand_b_z(pg, crosses_word, high_in_bounds);
    const svuint32_t high_word = svld1_gather_u32index_u32(high_active, words, high_index);
    const svuint32_t left_shift = svsub_u32_x(pg, svdup_n_u32(32U), shift);
    const svuint32_t safe_left_shift = svsel_u32(high_active, left_shift, svdup_n_u32(0));
    svuint32_t high = svlsl_u32_x(pg, high_word, safe_left_shift);
    high = svsel_u32(high_active, high, svdup_n_u32(0));
    return svand_n_u32_x(pg, svorr_u32_x(pg, low, high), detail::bit_mask<Bits>());
}

template <unsigned Bits>
inline svint32_t interpret_signed(const svbool_t pg, const svuint32_t raw) noexcept {
    if constexpr (Bits == 1U || Bits == 32U) return svreinterpret_s32_u32(raw);
    else {
        constexpr int shift = 32 - static_cast<int>(Bits);
        return svasr_n_s32_x(pg, svlsl_n_s32_x(pg, svreinterpret_s32_u32(raw), shift), shift);
    }
}

}  // namespace pernix::internal::sve_register

#endif  // PERNIX_ARM64_SVE_REGISTER_PRIMITIVES_HPP
