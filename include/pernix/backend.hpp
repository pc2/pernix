#ifndef PERNIX_BACKEND_HPP
#define PERNIX_BACKEND_HPP

#include <pernix/pernix.h>

namespace pernix {
enum class Backend : u8 {
    Auto           = PERNIX_BACKEND_AUTO,
    Fallback       = PERNIX_BACKEND_FALLBACK,
    X86Avx2        = PERNIX_BACKEND_X86_AVX2,
    X86Bmi2        = PERNIX_BACKEND_X86_BMI2,
    X86Avx512Vbmi  = PERNIX_BACKEND_X86_AVX512_VBMI,
    Arm64Neon      = PERNIX_BACKEND_ARM64_NEON,
    Arm64Sve       = PERNIX_BACKEND_ARM64_SVE,
    FallbackStdpar = PERNIX_BACKEND_FALLBACK_STDPAR,
};

namespace backend {
struct Scalar {};
}  // namespace backend

namespace detail {
template <typename BackendTag>
struct backend_implementation;
}  // namespace detail
}  // namespace pernix

#endif  // PERNIX_BACKEND_HPP
