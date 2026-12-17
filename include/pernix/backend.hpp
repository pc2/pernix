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

// Runtime identities for independently selectable CPU stages. These are
// separate from Backend, which identifies the historical complete-codec
// implementations below.
enum class StageBackend : u8 {
    Scalar = 0,
    X86Bmi2 = 1,
    X86Avx2 = 2,
    X86Avx512F = 3,
    X86Avx512VBMI = 4,
    Arm64Neon = 5,
    Arm64Sve = 6,
    Arm64Sve2 = 7,
    Automatic = 255,
};

namespace backend {
struct Scalar {};
struct BMI2 {};
struct AVX2 {};
struct AVX512F {};
struct AVX512VBMI {};
struct NEON {};
struct SVE {};
struct SVE2 {};
}  // namespace backend

namespace internal::dispatch_registry {
bool thread_safe(Backend backend) noexcept;
}

namespace detail {
template <typename BackendTag>
struct backend_implementation;

template <typename BackendTag>
bool backend_parallel_safe() {
    if constexpr (requires { backend_implementation<BackendTag>::thread_safe; })
        return backend_implementation<BackendTag>::thread_safe;
    if constexpr (requires { backend_implementation<BackendTag>::backend_id; })
        return internal::dispatch_registry::thread_safe(backend_implementation<BackendTag>::backend_id);
    return false;
}

template <typename BackendTag>
bool backend_available() noexcept {
    if constexpr (requires { backend_implementation<BackendTag>::available(); })
        return backend_implementation<BackendTag>::available();
    return true;
}
}  // namespace detail
}  // namespace pernix

#endif  // PERNIX_BACKEND_HPP
