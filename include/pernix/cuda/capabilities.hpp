#ifndef PERNIX_CUDA_CAPABILITIES_HPP
#define PERNIX_CUDA_CAPABILITIES_HPP

#include <pernix/cuda/device.hpp>

#include <array>
#include <cstdint>

namespace pernix::cuda {
enum class Stage : unsigned char { Quantize, Dequantize, Pack, Unpack };

struct StageCapability {
    Stage stage;
    const char* name;
    bool device_resident;
    bool stream_aware;
    bool supports_f32;
    bool supports_f64;
    bool supports_signed_i32;
    bool supports_raw_u32;
    std::uint32_t width_mask;
    std::uint8_t block_size_mask;
    std::uint8_t rounding_mode_mask;
};

struct PipelineCapability {
    PipelineStrategy strategy;
    const char* name;
    bool supports_compression;
    bool supports_decompression;
    bool device_resident;
    bool stream_aware;
    bool requires_global_workspace;
    bool supports_f32;
    bool supports_f64;
    bool supports_signed_decode;
    bool supports_unsigned_decode;
    std::uint32_t width_mask;
    std::uint8_t block_size_mask;
    std::uint8_t rounding_mode_mask;
};

inline constexpr std::uint32_t all_widths = 0xffffffffU;
inline constexpr std::uint8_t all_block_sizes = 0x1fU;
inline constexpr std::uint8_t all_rounding_modes = 0x0fU;
inline constexpr std::array<StageCapability, 4> stage_capabilities{{
    {Stage::Quantize, "cuda/quantize", true, true, true, true, true, false, all_widths, 0, all_rounding_modes},
    {Stage::Dequantize, "cuda/dequantize", true, true, true, true, true, true, all_widths, 0, all_rounding_modes},
    {Stage::Pack, "cuda/pack", true, true, false, false, true, true, all_widths, all_block_sizes, 0},
    {Stage::Unpack, "cuda/unpack", true, true, false, false, false, true, all_widths, all_block_sizes, 0},
}};
inline constexpr std::array<PipelineCapability, 2> pipeline_capabilities{{
    {PipelineStrategy::Staged, "cuda/staged", true, true, true, true, true, true, true, true, true,
     all_widths, all_block_sizes, all_rounding_modes},
    {PipelineStrategy::Fused, "cuda/fused", true, true, true, true, false, true, true, true, true,
     all_widths, all_block_sizes, all_rounding_modes},
}};
}  // namespace pernix::cuda

#endif  // PERNIX_CUDA_CAPABILITIES_HPP
