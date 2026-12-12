#ifndef PERNIX_BACKEND_AVX2_HPP
#define PERNIX_BACKEND_AVX2_HPP

#include <pernix/backend/scalar.hpp>
#include <pernix/detail/implementation_registry.hpp>

#include <span>
#include <type_traits>

#if defined(_WIN32) && defined(PERNIX_SHARED)
#if defined(PERNIX_BUILD_X86_AVX2_STAGE_OBJECT)
#define PERNIX_AVX2_STAGE_API __declspec(dllexport)
#else
#define PERNIX_AVX2_STAGE_API __declspec(dllimport)
#endif
#else
#define PERNIX_AVX2_STAGE_API
#endif

namespace pernix::internal::avx2_stage {
#if defined(PERNIX_BUILD_X86_AVX2_STAGES)
template <unsigned Bits, typename FloatT>
PERNIX_AVX2_STAGE_API void quantize_unchecked(std::span<const FloatT> input, FloatT inverse_scale,
                                              std::span<detail::SignedQuantizedValue> output) noexcept;
template <typename IntegerT, typename FloatT>
PERNIX_AVX2_STAGE_API void dequantize_unchecked(std::span<const IntegerT> input, FloatT scale, std::span<FloatT> output) noexcept;
#endif
}  // namespace pernix::internal::avx2_stage

#undef PERNIX_AVX2_STAGE_API

namespace pernix::detail {
template <>
struct backend_implementation<backend::AVX2> {
    static constexpr bool thread_safe = true;

    static bool available() noexcept {
        return internal::dispatch_registry::stage_backend_available(internal::dispatch_registry::StageBackend::X86Avx2);
    }

    template <unsigned Bits, typename FloatT>
    static pernix_status quantize(const std::span<const FloatT> input, const FloatT inverse_scale,
                                  const std::span<SignedQuantizedValue> output) {
        if (!is_valid_scale(inverse_scale) || output.size() < input.size()) return PERNIX_STATUS_INVALID_ARGUMENT;
        if (!available()) return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
        quantize_unchecked<Bits>(input, inverse_scale, output);
        return PERNIX_STATUS_OK;
    }

    template <unsigned Bits, typename FloatT>
    static void quantize_unchecked(const std::span<const FloatT> input, const FloatT inverse_scale,
                                   const std::span<SignedQuantizedValue> output) noexcept {
#if defined(PERNIX_BUILD_X86_AVX2_STAGES)
        internal::avx2_stage::quantize_unchecked<Bits>(input, inverse_scale, output);
#else
        static_cast<void>(input);
        static_cast<void>(inverse_scale);
        static_cast<void>(output);
#endif
    }

    template <unsigned Bits, typename IntegerT, typename FloatT>
        requires(std::is_same_v<IntegerT, SignedQuantizedValue> || std::is_same_v<IntegerT, RawPackedValue>)
    static pernix_status dequantize(const std::span<const IntegerT> input, const FloatT scale, const std::span<FloatT> output) {
        if (!is_valid_scale(scale) || output.size() < input.size()) return PERNIX_STATUS_INVALID_ARGUMENT;
        if (!available()) return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
        dequantize_unchecked<Bits>(input, scale, output);
        return PERNIX_STATUS_OK;
    }

    template <unsigned Bits, typename IntegerT, typename FloatT>
        requires(std::is_same_v<IntegerT, SignedQuantizedValue> || std::is_same_v<IntegerT, RawPackedValue>)
    static void dequantize_unchecked(const std::span<const IntegerT> input, const FloatT scale,
                                     const std::span<FloatT> output) noexcept {
#if defined(PERNIX_BUILD_X86_AVX2_STAGES)
        internal::avx2_stage::dequantize_unchecked(input, scale, output);
#else
        static_cast<void>(input);
        static_cast<void>(scale);
        static_cast<void>(output);
#endif
    }
};
}  // namespace pernix::detail

#endif  // PERNIX_BACKEND_AVX2_HPP
