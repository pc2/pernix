#include <pernix/detail/implementation_registry.hpp>

namespace pernix::internal::x86_fusion {
#if defined(PERNIX_BUILD_X86_AVX2_FUSION)
pernix_status avx2_avx2_compress_f32(u8, u32, const f32*, f32, u8*, u32) noexcept;
pernix_status avx2_avx2_compress_f64(u8, u32, const f64*, f64, u8*, u32) noexcept;
pernix_status avx2_avx2_decompress_f32(u8, u32, const u8*, f32, f32*, u32, bool) noexcept;
pernix_status avx2_avx2_decompress_f64(u8, u32, const u8*, f64, f64*, u32, bool) noexcept;
#endif
#if defined(PERNIX_BUILD_X86_AVX2_BMI2_FUSION)
pernix_status avx2_bmi2_compress_f32(u8, u32, const f32*, f32, u8*, u32) noexcept;
pernix_status avx2_bmi2_compress_f64(u8, u32, const f64*, f64, u8*, u32) noexcept;
pernix_status avx2_bmi2_decompress_f32(u8, u32, const u8*, f32, f32*, u32, bool) noexcept;
pernix_status avx2_bmi2_decompress_f64(u8, u32, const u8*, f64, f64*, u32, bool) noexcept;
#endif
#if defined(PERNIX_BUILD_X86_AVX512_F_VBMI_FUSION)
pernix_status avx512f_vbmi_compress_f32(u8, u32, const f32*, f32, u8*, u32) noexcept;
pernix_status avx512f_vbmi_compress_f64(u8, u32, const f64*, f64, u8*, u32) noexcept;
pernix_status avx512f_vbmi_decompress_f32(u8, u32, const u8*, f32, f32*, u32, bool) noexcept;
pernix_status avx512f_vbmi_decompress_f64(u8, u32, const u8*, f64, f64*, u32, bool) noexcept;
#endif
}  // namespace pernix::internal::x86_fusion

namespace pernix::internal::arm_fusion {
#if defined(PERNIX_BUILD_ARM64_NEON_FUSION)
pernix_status neon_neon_compress_f32(u8, u32, const f32*, f32, u8*, u32) noexcept;
pernix_status neon_neon_compress_f64(u8, u32, const f64*, f64, u8*, u32) noexcept;
pernix_status neon_neon_decompress_f32(u8, u32, const u8*, f32, f32*, u32, bool) noexcept;
pernix_status neon_neon_decompress_f64(u8, u32, const u8*, f64, f64*, u32, bool) noexcept;
#endif
#if defined(PERNIX_BUILD_ARM64_SVE_FUSION)
pernix_status sve_sve_compress_f32(u8, u32, const f32*, f32, u8*, u32) noexcept;
pernix_status sve_sve_compress_f64(u8, u32, const f64*, f64, u8*, u32) noexcept;
pernix_status sve_sve_decompress_f32(u8, u32, const u8*, f32, f32*, u32, bool) noexcept;
pernix_status sve_sve_decompress_f64(u8, u32, const u8*, f64, f64*, u32, bool) noexcept;
#endif
#if defined(PERNIX_BUILD_ARM64_SVE_SVE2_FUSION)
pernix_status sve_sve2_compress_f32(u8, u32, const f32*, f32, u8*, u32) noexcept;
pernix_status sve_sve2_compress_f64(u8, u32, const f64*, f64, u8*, u32) noexcept;
pernix_status sve_sve2_decompress_f32(u8, u32, const u8*, f32, f32*, u32, bool) noexcept;
pernix_status sve_sve2_decompress_f64(u8, u32, const u8*, f64, f64*, u32, bool) noexcept;
#endif
}  // namespace pernix::internal::arm_fusion

namespace pernix::internal::dispatch_registry {
namespace {
using namespace x86_fusion;
using namespace arm_fusion;

inline constexpr u16 kFusionBlockSizeMask = kSupportedBlockSizeMask;

#if defined(PERNIX_BUILD_X86_AVX2_FUSION)
#define PERNIX_X86_AVX2_COMPILED true
#else
#define PERNIX_X86_AVX2_COMPILED false
#endif
#if defined(PERNIX_BUILD_X86_AVX2_BMI2_FUSION)
#define PERNIX_X86_AVX2_BMI2_COMPILED true
#else
#define PERNIX_X86_AVX2_BMI2_COMPILED false
#endif
#if defined(PERNIX_BUILD_X86_AVX512_F_VBMI_FUSION)
#define PERNIX_X86_AVX512_VBMI_COMPILED true
#else
#define PERNIX_X86_AVX512_VBMI_COMPILED false
#endif
#if defined(PERNIX_BUILD_ARM64_NEON_FUSION)
#define PERNIX_ARM64_NEON_COMPILED true
#else
#define PERNIX_ARM64_NEON_COMPILED false
#endif
#if defined(PERNIX_BUILD_ARM64_SVE_FUSION)
#define PERNIX_ARM64_SVE_COMPILED true
#else
#define PERNIX_ARM64_SVE_COMPILED false
#endif
#if defined(PERNIX_BUILD_ARM64_SVE_SVE2_FUSION)
#define PERNIX_ARM64_SVE_SVE2_COMPILED true
#else
#define PERNIX_ARM64_SVE_SVE2_COMPILED false
#endif

const FusionBackendDescriptor kFusionBackendDescriptors[] = {
    {FusionBackend::X86Avx2Avx2,
     "x86-avx2+x86-avx2",
     StageBackend::X86Avx2,
     StageBackend::X86Avx2,
     StageBackend::X86Avx2,
     StageBackend::X86Avx2,
     {CpuAvx2, PERNIX_X86_AVX2_COMPILED, 1, 32, kFusionBlockSizeMask, true, true},
     kRegisterFusionCapabilities,
#if defined(PERNIX_BUILD_X86_AVX2_FUSION)
     &avx2_avx2_compress_f32,
     &avx2_avx2_compress_f64,
     &avx2_avx2_decompress_f32,
     &avx2_avx2_decompress_f64,
#else
     nullptr,
     nullptr,
     nullptr,
     nullptr,
#endif
    },
    {FusionBackend::X86Avx2Bmi2,
     "x86-avx2+x86-bmi2",
     StageBackend::X86Avx2,
     StageBackend::X86Bmi2,
     StageBackend::X86Bmi2,
     StageBackend::X86Avx2,
     {CpuAvx2 | CpuBmi2, PERNIX_X86_AVX2_BMI2_COMPILED, 1, 32, kFusionBlockSizeMask, true, true},
     kRegisterFusionCapabilities,
#if defined(PERNIX_BUILD_X86_AVX2_BMI2_FUSION)
     &avx2_bmi2_compress_f32,
     &avx2_bmi2_compress_f64,
     &avx2_bmi2_decompress_f32,
     &avx2_bmi2_decompress_f64,
#else
     nullptr,
     nullptr,
     nullptr,
     nullptr,
#endif
    },
    {FusionBackend::X86Avx512FVbmi,
     "x86-avx512f+x86-avx512vbmi",
     StageBackend::X86Avx512F,
     StageBackend::X86Avx512VBMI,
     StageBackend::X86Avx512VBMI,
     StageBackend::X86Avx512F,
     {CpuAvx512F | CpuAvx512Bw | CpuAvx512Vbmi, PERNIX_X86_AVX512_VBMI_COMPILED,
      1, 32, kFusionBlockSizeMask, true, true},
     kRegisterFusionCapabilities,
#if defined(PERNIX_BUILD_X86_AVX512_F_VBMI_FUSION)
     &avx512f_vbmi_compress_f32,
     &avx512f_vbmi_compress_f64,
     &avx512f_vbmi_decompress_f32,
     &avx512f_vbmi_decompress_f64,
#else
     nullptr,
     nullptr,
     nullptr,
     nullptr,
#endif
    },
    {FusionBackend::Arm64NeonNeon,
     "arm64-neon+arm64-neon",
     StageBackend::Arm64Neon,
     StageBackend::Arm64Neon,
     StageBackend::Arm64Neon,
     StageBackend::Arm64Neon,
     {CpuNeon, PERNIX_ARM64_NEON_COMPILED, 1, 32, kFusionBlockSizeMask, true, true},
     kRegisterFusionCapabilities,
#if defined(PERNIX_BUILD_ARM64_NEON_FUSION)
     &neon_neon_compress_f32,
     &neon_neon_compress_f64,
     &neon_neon_decompress_f32,
     &neon_neon_decompress_f64,
#else
     nullptr,
     nullptr,
     nullptr,
     nullptr,
#endif
    },
    {FusionBackend::Arm64SveSve,
     "arm64-sve+arm64-sve",
     StageBackend::Arm64Sve,
     StageBackend::Arm64Sve,
     StageBackend::Arm64Sve,
     StageBackend::Arm64Sve,
     {CpuSve, PERNIX_ARM64_SVE_COMPILED, 1, 32, kFusionBlockSizeMask, true, true},
     kRegisterFusionCapabilities,
#if defined(PERNIX_BUILD_ARM64_SVE_FUSION)
     &sve_sve_compress_f32,
     &sve_sve_compress_f64,
     &sve_sve_decompress_f32,
     &sve_sve_decompress_f64,
#else
     nullptr,
     nullptr,
     nullptr,
     nullptr,
#endif
    },
    {FusionBackend::Arm64SveSve2,
     "arm64-sve+arm64-sve2",
     StageBackend::Arm64Sve,
     StageBackend::Arm64Sve2,
     StageBackend::Arm64Sve2,
     StageBackend::Arm64Sve,
     {CpuSve | CpuSve2, PERNIX_ARM64_SVE_SVE2_COMPILED, 1, 32, kFusionBlockSizeMask, true, true},
     kRegisterFusionCapabilities,
#if defined(PERNIX_BUILD_ARM64_SVE_SVE2_FUSION)
     &sve_sve2_compress_f32,
     &sve_sve2_compress_f64,
     &sve_sve2_decompress_f32,
     &sve_sve2_decompress_f64,
#else
     nullptr,
     nullptr,
     nullptr,
     nullptr,
#endif
    },
};

#undef PERNIX_X86_AVX2_COMPILED
#undef PERNIX_X86_AVX2_BMI2_COMPILED
#undef PERNIX_X86_AVX512_VBMI_COMPILED
#undef PERNIX_ARM64_NEON_COMPILED
#undef PERNIX_ARM64_SVE_COMPILED
#undef PERNIX_ARM64_SVE_SVE2_COMPILED
}  // namespace

const FusionBackendDescriptor* find_fusion_backend(const FusionBackend backend) noexcept {
    for (const auto& descriptor : kFusionBackendDescriptors) {
        if (descriptor.backend == backend) return &descriptor;
    }
    return nullptr;
}

std::span<const FusionBackendDescriptor> registered_fusion_backends() noexcept {
    return {kFusionBackendDescriptors, std::size(kFusionBackendDescriptors)};
}

bool fusion_backend_available(const FusionBackend backend) noexcept {
    const auto* descriptor = find_fusion_backend(backend);
    if (descriptor == nullptr || !descriptor->capabilities.compiled || descriptor->compress_f32 == nullptr ||
        descriptor->compress_f64 == nullptr || descriptor->decompress_f32 == nullptr || descriptor->decompress_f64 == nullptr) {
        return false;
    }
    return fusion_runtime_supported(*descriptor, get_cached_cpu_features());
}
}  // namespace pernix::internal::dispatch_registry
