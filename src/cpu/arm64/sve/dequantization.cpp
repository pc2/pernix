#include <pernix/backend/sve.hpp>
#include <pernix/detail/integer_representation.hpp>

#include <arm_sve.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

namespace pernix::internal::sve_stage {
namespace {
template <typename IntegerT>
svfloat32_t convert_f32(const svbool_t pg, const IntegerT* input, const std::size_t offset,
                        const float scale) noexcept {
    if constexpr (std::is_same_v<IntegerT, detail::SignedQuantizedValue>) {
        const svint32_t values = svld1_s32(pg, input + offset);
        return svmul_n_f32_x(pg, svcvt_f32_s32_x(pg, values), scale);
    } else {
        const svuint32_t values = svld1_u32(pg, input + offset);
        return svmul_n_f32_x(pg, svcvt_f32_u32_x(pg, values), scale);
    }
}

template <typename IntegerT>
svfloat64_t convert_f64(const svbool_t pg, const IntegerT* input, const std::size_t offset,
                        const double scale) noexcept {
    if constexpr (std::is_same_v<IntegerT, detail::SignedQuantizedValue>) {
        const svint64_t values = svld1sw_s64(pg, input + offset);
        return svmul_n_f64_x(pg, svcvt_f64_s64_x(pg, values), scale);
    } else {
        const svuint64_t values = svld1uw_u64(pg, input + offset);
        return svmul_n_f64_x(pg, svcvt_f64_u64_x(pg, values), scale);
    }
}

template <typename IntegerT, typename FloatT>
void dequantize_impl(const std::span<const IntegerT> input, const FloatT scale,
                     const std::span<FloatT> output) noexcept {
    std::size_t offset = 0;
    if constexpr (std::is_same_v<FloatT, float>) {
        const auto count = static_cast<std::uint64_t>(input.size());
        const std::size_t lanes = svcntw();
        while (offset < input.size()) {
            const svbool_t pg = svwhilelt_b32_u64(static_cast<std::uint64_t>(offset), count);
            svst1_f32(pg, output.data() + offset, convert_f32(pg, input.data(), offset, scale));
            const std::size_t remaining = input.size() - offset;
            offset += remaining < lanes ? remaining : lanes;
        }
    } else {
        const auto count = static_cast<std::uint64_t>(input.size());
        const std::size_t lanes = svcntd();
        while (offset < input.size()) {
            const svbool_t pg = svwhilelt_b64_u64(static_cast<std::uint64_t>(offset), count);
            svst1_f64(pg, output.data() + offset, convert_f64(pg, input.data(), offset, scale));
            const std::size_t remaining = input.size() - offset;
            offset += remaining < lanes ? remaining : lanes;
        }
    }
}
}  // namespace

template <typename IntegerT, typename FloatT>
void dequantize_unchecked(const std::span<const IntegerT> input, const FloatT scale,
                         const std::span<FloatT> output) noexcept {
    dequantize_impl(input, scale, output);
}

template void dequantize_unchecked<detail::SignedQuantizedValue, float>(
    std::span<const detail::SignedQuantizedValue>, float, std::span<float>) noexcept;
template void dequantize_unchecked<detail::SignedQuantizedValue, double>(
    std::span<const detail::SignedQuantizedValue>, double, std::span<double>) noexcept;
template void dequantize_unchecked<detail::RawPackedValue, float>(
    std::span<const detail::RawPackedValue>, float, std::span<float>) noexcept;
template void dequantize_unchecked<detail::RawPackedValue, double>(
    std::span<const detail::RawPackedValue>, double, std::span<double>) noexcept;
}  // namespace pernix::internal::sve_stage
