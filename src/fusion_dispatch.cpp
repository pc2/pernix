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

namespace pernix::internal::dispatch_registry {
namespace {
using namespace x86_fusion;

inline constexpr u16 kFusionBlockSizeMask = kSupportedBlockSizeMask;

const FusionBackendDescriptor kFusionBackendDescriptors[] = {
    {FusionBackend::X86Avx2Avx2,
     "x86-avx2+x86-avx2",
     StageBackend::X86Avx2,
     StageBackend::X86Avx2,
     StageBackend::X86Avx2,
     StageBackend::X86Avx2,
     CpuAvx2,
#if defined(PERNIX_BUILD_X86_AVX2_FUSION)
     true,
#else
     false,
#endif
     1,
     32,
     kFusionBlockSizeMask,
     kRegisterFusionCapabilities,
     true,
     true,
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
     CpuAvx2 | CpuBmi2,
#if defined(PERNIX_BUILD_X86_AVX2_BMI2_FUSION)
     true,
#else
     false,
#endif
     1,
     32,
     kFusionBlockSizeMask,
     kRegisterFusionCapabilities,
     true,
     true,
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
     CpuAvx512F | CpuAvx512Bw | CpuAvx512Vbmi,
#if defined(PERNIX_BUILD_X86_AVX512_F_VBMI_FUSION)
     true,
#else
     false,
#endif
     1,
     32,
     kFusionBlockSizeMask,
     kRegisterFusionCapabilities,
     true,
     true,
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
};
}  // namespace

const FusionBackendDescriptor* find_fusion_backend(const FusionBackend backend) noexcept {
    for (const auto& descriptor : kFusionBackendDescriptors) {
        if (descriptor.backend == backend) return &descriptor;
    }
    return nullptr;
}

bool fusion_backend_available(const FusionBackend backend) noexcept {
    const auto* descriptor = find_fusion_backend(backend);
    if (descriptor == nullptr || !descriptor->compiled || descriptor->compress_f32 == nullptr ||
        descriptor->compress_f64 == nullptr || descriptor->decompress_f32 == nullptr || descriptor->decompress_f64 == nullptr) {
        return false;
    }
    const u32 detected = cpu_feature_mask(get_cached_cpu_features());
    return (detected & descriptor->required_cpu_features) == descriptor->required_cpu_features;
}
}  // namespace pernix::internal::dispatch_registry
