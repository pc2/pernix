#include <pernix/backend/sve.hpp>
#include <pernix/detail/integer_representation.hpp>

#include <arm_sve.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>

namespace pernix::internal::sve_stage {
namespace {
template <unsigned Bits>
inline constexpr i64 kMinimum = Bits == 1U ? i64{0} : -(i64{1} << (Bits - 1U));

template <unsigned Bits>
inline constexpr i64 kMaximum = Bits == 1U ? i64{1} : (i64{1} << (Bits - 1U)) - i64{1};

template <unsigned Bits>
constexpr float upper_bound_f32() noexcept {
    if constexpr (Bits > static_cast<unsigned>(std::numeric_limits<float>::digits + 1)) {
        return static_cast<float>(u64{1} << (Bits - 1U));
    } else {
        return static_cast<float>(kMaximum<Bits>);
    }
}

template <unsigned Bits>
svint32_t quantize_f32(const svbool_t pg, const svfloat32_t values, const float inverse_scale) noexcept {
    svfloat32_t scaled = svmul_n_f32_x(pg, values, inverse_scale);
    const svbool_t nan = svcmpuo_f32(pg, scaled, scaled);
    scaled = svsel_f32(nan, svdup_n_f32(0.0F), scaled);

    const svbool_t high = svcmpge_n_f32(pg, scaled, upper_bound_f32<Bits>());
    const svbool_t low = svcmple_n_f32(pg, scaled, static_cast<float>(kMinimum<Bits>));
    svfloat32_t safe = svsel_f32(high, svdup_n_f32(0.0F), scaled);
    safe = svsel_f32(low, svdup_n_f32(0.0F), safe);

    const svfloat32_t rounded = svrinti_f32_x(pg, safe);
    svint32_t result = svcvt_s32_f32_x(pg, rounded);
    result = svsel_s32(high, svdup_n_s32(static_cast<i32>(kMaximum<Bits>)), result);
    return svsel_s32(low, svdup_n_s32(static_cast<i32>(kMinimum<Bits>)), result);
}

template <unsigned Bits>
svint64_t quantize_f64(const svbool_t pg, const svfloat64_t values, const double inverse_scale) noexcept {
    svfloat64_t scaled = svmul_n_f64_x(pg, values, inverse_scale);
    const svbool_t nan = svcmpuo_f64(pg, scaled, scaled);
    scaled = svsel_f64(nan, svdup_n_f64(0.0), scaled);

    const svbool_t high = svcmpge_n_f64(pg, scaled, static_cast<double>(kMaximum<Bits>));
    const svbool_t low = svcmple_n_f64(pg, scaled, static_cast<double>(kMinimum<Bits>));
    svfloat64_t safe = svsel_f64(high, svdup_n_f64(0.0), scaled);
    safe = svsel_f64(low, svdup_n_f64(0.0), safe);

    const svfloat64_t rounded = svrinti_f64_x(pg, safe);
    svint64_t result = svcvt_s64_f64_x(pg, rounded);
    result = svsel_s64(high, svdup_n_s64(kMaximum<Bits>), result);
    return svsel_s64(low, svdup_n_s64(kMinimum<Bits>), result);
}

template <unsigned Bits, typename FloatT>
void quantize_impl(const std::span<const FloatT> input, const FloatT inverse_scale,
                   const std::span<detail::SignedQuantizedValue> output) noexcept {
    std::size_t offset = 0;
    if constexpr (std::is_same_v<FloatT, float>) {
        const auto count = static_cast<std::uint64_t>(input.size());
        const std::size_t lanes = svcntw();
        while (offset < input.size()) {
            const svbool_t pg = svwhilelt_b32_u64(static_cast<std::uint64_t>(offset), count);
            const svfloat32_t values = svld1_f32(pg, input.data() + offset);
            const svint32_t result = quantize_f32<Bits>(pg, values, inverse_scale);
            svst1_s32(pg, output.data() + offset, result);
            const std::size_t remaining = input.size() - offset;
            offset += remaining < lanes ? remaining : lanes;
        }
    } else {
        const auto count = static_cast<std::uint64_t>(input.size());
        const std::size_t lanes = svcntd();
        while (offset < input.size()) {
            const svbool_t pg = svwhilelt_b64_u64(static_cast<std::uint64_t>(offset), count);
            const svfloat64_t values = svld1_f64(pg, input.data() + offset);
            const svint64_t result = quantize_f64<Bits>(pg, values, inverse_scale);
            svst1w_s64(pg, output.data() + offset, result);
            const std::size_t remaining = input.size() - offset;
            offset += remaining < lanes ? remaining : lanes;
        }
    }
}
}  // namespace

template <unsigned Bits, typename FloatT>
void quantize_unchecked(const std::span<const FloatT> input, const FloatT inverse_scale,
                        const std::span<detail::SignedQuantizedValue> output) noexcept {
    quantize_impl<Bits>(input, inverse_scale, output);
}

usize current_vector_bytes() noexcept {
    return svcntb();
}

#define PERNIX_SVE_INSTANTIATE_QUANTIZE(BITS)                                                                                         \
    template void quantize_unchecked<BITS, float>(std::span<const float>, float, std::span<detail::SignedQuantizedValue>) noexcept; \
    template void quantize_unchecked<BITS, double>(std::span<const double>, double, std::span<detail::SignedQuantizedValue>) noexcept

PERNIX_SVE_INSTANTIATE_QUANTIZE(1);
PERNIX_SVE_INSTANTIATE_QUANTIZE(2);
PERNIX_SVE_INSTANTIATE_QUANTIZE(3);
PERNIX_SVE_INSTANTIATE_QUANTIZE(4);
PERNIX_SVE_INSTANTIATE_QUANTIZE(5);
PERNIX_SVE_INSTANTIATE_QUANTIZE(6);
PERNIX_SVE_INSTANTIATE_QUANTIZE(7);
PERNIX_SVE_INSTANTIATE_QUANTIZE(8);
PERNIX_SVE_INSTANTIATE_QUANTIZE(9);
PERNIX_SVE_INSTANTIATE_QUANTIZE(10);
PERNIX_SVE_INSTANTIATE_QUANTIZE(11);
PERNIX_SVE_INSTANTIATE_QUANTIZE(12);
PERNIX_SVE_INSTANTIATE_QUANTIZE(13);
PERNIX_SVE_INSTANTIATE_QUANTIZE(14);
PERNIX_SVE_INSTANTIATE_QUANTIZE(15);
PERNIX_SVE_INSTANTIATE_QUANTIZE(16);
PERNIX_SVE_INSTANTIATE_QUANTIZE(17);
PERNIX_SVE_INSTANTIATE_QUANTIZE(18);
PERNIX_SVE_INSTANTIATE_QUANTIZE(19);
PERNIX_SVE_INSTANTIATE_QUANTIZE(20);
PERNIX_SVE_INSTANTIATE_QUANTIZE(21);
PERNIX_SVE_INSTANTIATE_QUANTIZE(22);
PERNIX_SVE_INSTANTIATE_QUANTIZE(23);
PERNIX_SVE_INSTANTIATE_QUANTIZE(24);
PERNIX_SVE_INSTANTIATE_QUANTIZE(25);
PERNIX_SVE_INSTANTIATE_QUANTIZE(26);
PERNIX_SVE_INSTANTIATE_QUANTIZE(27);
PERNIX_SVE_INSTANTIATE_QUANTIZE(28);
PERNIX_SVE_INSTANTIATE_QUANTIZE(29);
PERNIX_SVE_INSTANTIATE_QUANTIZE(30);
PERNIX_SVE_INSTANTIATE_QUANTIZE(31);
PERNIX_SVE_INSTANTIATE_QUANTIZE(32);
#undef PERNIX_SVE_INSTANTIATE_QUANTIZE
}  // namespace pernix::internal::sve_stage
