#ifndef PERNIX_VALIDATION_DATASETS_HPP
#define PERNIX_VALIDATION_DATASETS_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string_view>
#include <vector>

#include <validation/oracle.hpp>

namespace pernix::validation {
enum class Distribution : std::uint8_t {
    Uniform,
    Normal,
    Constant,
    Zero,
    Increasing,
    Decreasing,
    Correlated,
    QuantizationBoundary,
    SaturationBoundary,
    Exceptional,
};

constexpr std::string_view distribution_name(const Distribution distribution) noexcept {
    switch (distribution) {
        case Distribution::Uniform:
            return "uniform";
        case Distribution::Normal:
            return "normal";
        case Distribution::Constant:
            return "constant";
        case Distribution::Zero:
            return "zero";
        case Distribution::Increasing:
            return "increasing";
        case Distribution::Decreasing:
            return "decreasing";
        case Distribution::Correlated:
            return "correlated";
        case Distribution::QuantizationBoundary:
            return "quantization-boundary";
        case Distribution::SaturationBoundary:
            return "saturation-boundary";
        case Distribution::Exceptional:
            return "exceptional";
    }
    return "unknown";
}

inline bool parse_distribution(const std::string_view name, Distribution& distribution) noexcept {
    for (const auto candidate :
         {Distribution::Uniform, Distribution::Normal, Distribution::Constant, Distribution::Zero, Distribution::Increasing,
          Distribution::Decreasing, Distribution::Correlated, Distribution::QuantizationBoundary,
          Distribution::SaturationBoundary, Distribution::Exceptional}) {
        if (distribution_name(candidate) == name) {
            distribution = candidate;
            return true;
        }
    }
    return false;
}

class SplitMix64 {
public:
    explicit constexpr SplitMix64(const std::uint64_t seed) noexcept : state_(seed) {}

    constexpr std::uint64_t next() noexcept {
        std::uint64_t value = (state_ += 0x9e3779b97f4a7c15ULL);
        value               = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
        value               = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
        return value ^ (value >> 31U);
    }

    template <typename FloatT>
    FloatT unit() noexcept {
        if constexpr (sizeof(FloatT) <= sizeof(float)) {
            const std::uint32_t bits = static_cast<std::uint32_t>(next() >> 40U);
            return static_cast<FloatT>(bits) / static_cast<FloatT>(1U << 24U);
        } else {
            const std::uint64_t bits = next() >> 11U;
            return static_cast<FloatT>(bits) / static_cast<FloatT>(std::uint64_t{1} << 53U);
        }
    }

private:
    std::uint64_t state_;
};

template <typename FloatT>
FloatT normal_approximation(SplitMix64& random) noexcept {
    FloatT sum = FloatT{0};
    for (unsigned sample = 0; sample < 12; ++sample) {
        sum += random.template unit<FloatT>();
    }
    return sum - FloatT{6};
}

template <typename FloatT>
bool fill_float_dataset(const std::span<FloatT> output, const unsigned bit_width, const std::uint64_t seed,
                        const Distribution distribution) {
    if (bit_width == 0 || bit_width > 32) {
        return false;
    }
    SplitMix64 random(seed);
    const FloatT maximum_code = static_cast<FloatT>(signed_maximum(bit_width));
    const FloatT denominator  = maximum_code == FloatT{0} ? FloatT{1} : maximum_code;
    FloatT correlated = FloatT{0};
    for (std::size_t index = 0; index < output.size(); ++index) {
        const FloatT unit        = random.template unit<FloatT>();
        const FloatT signed_unit = bit_width == 1 ? unit : unit * FloatT{2} - FloatT{1};
        switch (distribution) {
            case Distribution::Uniform:
                output[index] = signed_unit;
                break;
            case Distribution::Normal:
                output[index] = normal_approximation<FloatT>(random) * FloatT{0.25};
                break;
            case Distribution::Constant:
                output[index] = FloatT{0.25};
                break;
            case Distribution::Zero:
                output[index] = FloatT{0};
                break;
            case Distribution::Increasing:
                output[index] = output.size() < 2
                                    ? FloatT{0}
                                    : (static_cast<FloatT>(index) / static_cast<FloatT>(output.size() - 1U)) * FloatT{2} - FloatT{1};
                if (bit_width == 1) {
                    output[index] = static_cast<FloatT>(index % 2U);
                }
                break;
            case Distribution::Decreasing:
                output[index] = output.size() < 2
                                    ? FloatT{0}
                                    : FloatT{1} - (static_cast<FloatT>(index) / static_cast<FloatT>(output.size() - 1U)) * FloatT{2};
                if (bit_width == 1) {
                    output[index] = static_cast<FloatT>((index + 1U) % 2U);
                }
                break;
            case Distribution::Correlated: {
                if (index == 0) {
                    correlated = signed_unit;
                } else {
                    const FloatT perturbation = (unit - FloatT{0.5}) * FloatT{0.02};
                    correlated = std::clamp(correlated + perturbation, FloatT{-1}, FloatT{1});
                }
                output[index] = bit_width == 1 ? static_cast<FloatT>(index & 1U) : correlated;
                break;
            }
            case Distribution::QuantizationBoundary: {
                const auto code_span   = static_cast<std::uint64_t>(signed_maximum(bit_width) - signed_minimum(bit_width) + 1);
                const auto code        = signed_minimum(bit_width) + static_cast<std::int64_t>(random.next() % code_span);
                const FloatT half_step = (index % 2U == 0U) ? FloatT{0.49} : FloatT{-0.49};
                output[index]          = (static_cast<FloatT>(code) + half_step) / denominator;
                break;
            }
            case Distribution::SaturationBoundary:
                output[index] = (index % 2U == 0U) ? FloatT{2} : FloatT{-2};
                break;
            case Distribution::Exceptional:
                switch (index % 8U) {
                    case 0: output[index] = FloatT{0}; break;
                    case 1: output[index] = std::copysign(FloatT{0}, FloatT{-1}); break;
                    case 2: output[index] = std::numeric_limits<FloatT>::quiet_NaN(); break;
                    case 3: output[index] = std::numeric_limits<FloatT>::infinity(); break;
                    case 4: output[index] = -std::numeric_limits<FloatT>::infinity(); break;
                    case 5: output[index] = std::numeric_limits<FloatT>::denorm_min(); break;
                    case 6: output[index] = std::nextafter(FloatT{0.5}, FloatT{1}); break;
                    default: output[index] = (index & 8U) == 0 ? FloatT{2} : FloatT{-2}; break;
                }
                break;
        }
    }
    return true;
}

inline bool fill_raw_dataset(const std::span<std::uint32_t> output, const unsigned bit_width, const std::uint64_t seed,
                             const Distribution distribution) {
    if (bit_width == 0 || bit_width > 32) {
        return false;
    }
    SplitMix64 random(seed);
    const std::uint32_t mask = raw_value_mask(bit_width);
    for (std::size_t index = 0; index < output.size(); ++index) {
        switch (distribution) {
            case Distribution::Zero:
                output[index] = 0;
                break;
            case Distribution::Constant:
                output[index] = mask / 3U;
                break;
            case Distribution::Increasing:
                output[index] = static_cast<std::uint32_t>(index) & mask;
                break;
            case Distribution::Decreasing:
                output[index] = mask - (static_cast<std::uint32_t>(index) & mask);
                break;
            case Distribution::Correlated:
                output[index] = static_cast<std::uint32_t>((index * 17U + (random.next() & 7U)) & mask);
                break;
            case Distribution::Normal: {
                const auto centered  = static_cast<std::int64_t>(random.next() & 0xffffU) - 32768;
                const auto magnitude = static_cast<std::uint64_t>(mask) / 4U;
                const auto mapped    = (static_cast<std::int64_t>(mask / 2U) + (centered * static_cast<std::int64_t>(magnitude)) / 32768);
                output[index]        = static_cast<std::uint32_t>(std::clamp<std::int64_t>(mapped, 0, mask));
                break;
            }
            case Distribution::Uniform:
            case Distribution::QuantizationBoundary:
            case Distribution::SaturationBoundary:
            case Distribution::Exceptional:
                output[index] = static_cast<std::uint32_t>(random.next()) & mask;
                break;
        }
    }
    return true;
}

inline bool fill_packed_dataset(const std::span<std::uint8_t> output, const unsigned bit_width, const std::size_t block_bytes,
                                const std::size_t blocks, const std::uint64_t seed, const Distribution distribution) {
    if (bit_width == 0 || bit_width > 32 || block_bytes == 0 || blocks > std::numeric_limits<std::size_t>::max() / block_bytes ||
        output.size() < blocks * block_bytes) {
        return false;
    }
    const std::size_t values_per_block = (block_bytes * 8U) / bit_width;
    if (values_per_block == 0 || blocks > std::numeric_limits<std::size_t>::max() / values_per_block) {
        return false;
    }
    std::vector<std::uint32_t> raw(blocks * values_per_block);
    return fill_raw_dataset(raw, bit_width, seed, distribution) && pack_raw_values(raw, bit_width, block_bytes, output);
}
}  // namespace pernix::validation

#endif  // PERNIX_VALIDATION_DATASETS_HPP
