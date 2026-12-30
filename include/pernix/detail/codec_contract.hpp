#ifndef PERNIX_DETAIL_CODEC_CONTRACT_HPP
#define PERNIX_DETAIL_CODEC_CONTRACT_HPP

#include <cstdint>

#if defined(__CUDACC__)
#define PERNIX_DETAIL_HOST_DEVICE __host__ __device__
#else
#define PERNIX_DETAIL_HOST_DEVICE
#endif

namespace pernix::detail::codec_contract {
// Requires a validated width in the inclusive range [1, 32].
PERNIX_DETAIL_HOST_DEVICE constexpr std::uint32_t raw_mask_unchecked(const unsigned bits) noexcept {
    return bits == 32U ? ~std::uint32_t{0} : ((std::uint32_t{1} << bits) - 1U);
}

PERNIX_DETAIL_HOST_DEVICE constexpr std::uint32_t raw_mask(const unsigned bits) noexcept {
    return bits >= 32U ? ~std::uint32_t{0} : (bits == 0U ? 0U : ((std::uint32_t{1} << bits) - 1U));
}

PERNIX_DETAIL_HOST_DEVICE constexpr std::int64_t signed_minimum(const unsigned bits) noexcept {
    return bits == 1U || bits == 0U || bits > 32U ? 0 : -(std::int64_t{1} << (bits - 1U));
}

PERNIX_DETAIL_HOST_DEVICE constexpr std::int64_t signed_maximum(const unsigned bits) noexcept {
    return bits == 1U ? 1 : bits == 0U || bits > 32U ? 0 : ((std::int64_t{1} << (bits - 1U)) - 1);
}

// Requires a validated width in the inclusive range [1, 32].
PERNIX_DETAIL_HOST_DEVICE constexpr std::int32_t sign_extend_unchecked(const std::uint32_t value,
                                                                      const unsigned bits) noexcept {
    if (bits == 1U) return static_cast<std::int32_t>(value & 1U);
    const std::uint32_t masked = value & raw_mask_unchecked(bits);
    const std::uint32_t sign = std::uint32_t{1} << (bits - 1U);
    const std::int64_t extended = (masked & sign) != 0U
        ? static_cast<std::int64_t>(masked) - (std::int64_t{1} << bits)
        : static_cast<std::int64_t>(masked);
    return static_cast<std::int32_t>(extended);
}

PERNIX_DETAIL_HOST_DEVICE constexpr std::int32_t sign_extend(const std::uint32_t value, const unsigned bits) noexcept {
    if (bits == 0U || bits > 32U) return 0;
    return sign_extend_unchecked(value, bits);
}
}  // namespace pernix::detail::codec_contract

#undef PERNIX_DETAIL_HOST_DEVICE

#endif  // PERNIX_DETAIL_CODEC_CONTRACT_HPP
