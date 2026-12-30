#ifndef PERNIX_VALIDATION_REGISTRY_HPP
#define PERNIX_VALIDATION_REGISTRY_HPP

#include <pernix/detail/implementation_registry.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <span>
#include <string_view>
#include <utility>

namespace pernix::validation {
template <std::size_t... Indices>
consteval auto make_framework_bit_widths(std::index_sequence<Indices...>) {
    return std::array<std::uint8_t, sizeof...(Indices)>{static_cast<std::uint8_t>(Indices + pernix::detail::min_bit_width)...};
}

inline constexpr auto kFrameworkBitWidths =
    make_framework_bit_widths(std::make_index_sequence<pernix::detail::supported_bit_width_count>{});
inline constexpr const auto& kBlockSizes = pernix::detail::supported_block_sizes;

constexpr bool is_framework_bit_width(const std::uint8_t bit_width) noexcept {
    return bit_width >= 1 && bit_width <= kFrameworkBitWidths.size();
}

template <typename Callback, std::size_t... Indices>
constexpr void for_each_framework_bit_width_impl(Callback&& callback, std::index_sequence<Indices...>) {
    (callback(static_cast<std::uint8_t>(Indices + pernix::detail::min_bit_width)), ...);
}

template <typename Callback>
constexpr void for_each_framework_bit_width(Callback&& callback) {
    for_each_framework_bit_width_impl(std::forward<Callback>(callback),
                                      std::make_index_sequence<pernix::detail::supported_bit_width_count>{});
}

inline std::span<const pernix::internal::dispatch_registry::BackendDescriptor> registered_backends() noexcept {
    using namespace pernix::internal::dispatch_registry;
    return {kBackendDescriptors, std::size(kBackendDescriptors)};
}

inline std::span<const pernix::internal::dispatch_registry::StageBackendDescriptor> registered_stage_backends() noexcept {
    using namespace pernix::internal::dispatch_registry;
    return {kStageBackendDescriptors, std::size(kStageBackendDescriptors)};
}

inline const pernix::internal::dispatch_registry::BackendDescriptor* find_backend(const pernix::Backend backend) noexcept {
    for (const auto& descriptor : registered_backends()) {
        if (descriptor.backend == backend) {
            return &descriptor;
        }
    }
    return nullptr;
}

constexpr std::string_view architecture_name(const pernix::Backend backend) noexcept {
    switch (backend) {
        case pernix::Backend::Fallback:
        case pernix::Backend::Auto:
            return "portable";
        case pernix::Backend::Arm64Neon:
        case pernix::Backend::Arm64Sve:
            return "arm64";
        case pernix::Backend::X86Avx2:
        case pernix::Backend::X86Bmi2:
        case pernix::Backend::X86Avx512Vbmi:
            return "x86_64";
    }
    return "unknown";
}
}  // namespace pernix::validation

#endif  // PERNIX_VALIDATION_REGISTRY_HPP
