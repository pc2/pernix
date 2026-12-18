#ifndef PERNIX_BENCHMARKS_COMMON_CONFIG_HPP
#define PERNIX_BENCHMARKS_COMMON_CONFIG_HPP

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include <validation/datasets.hpp>
#include <validation/registry.hpp>

namespace pernix::benchmarks {
enum class Suite : std::uint8_t {
    Smoke,
    Standard,
    Full,
    Scaling,
    Latency,
};

enum class MeasurementMode : std::uint8_t {
    Kernel,
    Api,
};

struct WorkloadSize {
    std::uint64_t bytes = 0;
    bool single_block   = false;

    std::string name() const { return single_block ? "single" : std::to_string(bytes); }
};

struct Options {
    Suite suite                           = Suite::Smoke;
    validation::Distribution distribution = validation::Distribution::Uniform;
    std::uint64_t seed                    = 0x5045524e4958ULL;
    std::vector<std::uint8_t> bit_widths;
    std::vector<std::uint32_t> block_sizes;
    std::vector<WorkloadSize> sizes;
    std::vector<unsigned> openmp_thread_counts;
    bool custom_bits       = false;
    bool custom_blocks     = false;
    bool custom_sizes      = false;
    bool custom_threads    = false;
    bool both_float_types  = false;
    bool register_api_mode = false;
    bool register_openmp   = false;
    bool automatic_openmp  = false;
    bool openmp_single = false;
    bool explicit_sequential = false;
    int cuda_device_ordinal = 0;
    std::size_t min_bytes_per_thread = 16384;
};

inline bool parse_unsigned(const std::string_view text, std::uint64_t& value) {
    if (text.empty()) {
        return false;
    }
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    return result.ec == std::errc{} && result.ptr == text.data() + text.size();
}

inline bool parse_suite(const std::string_view text, Suite& suite) {
    if (text == "smoke") {
        suite = Suite::Smoke;
    } else if (text == "standard") {
        suite = Suite::Standard;
    } else if (text == "full") {
        suite = Suite::Full;
    } else if (text == "scaling") {
        suite = Suite::Scaling;
    } else if (text == "latency") {
        suite = Suite::Latency;
    } else {
        return false;
    }
    return true;
}

template <typename ParseOne, typename ValueT>
bool parse_list(const std::string_view text, ParseOne&& parse_one, std::vector<ValueT>& values) {
    if (text.empty()) {
        return false;
    }
    std::size_t offset = 0;
    while (offset < text.size()) {
        const auto comma = text.find(',', offset);
        const auto end   = comma == std::string_view::npos ? text.size() : comma;
        if (end == offset) {
            return false;
        }
        ValueT value{};
        if (!parse_one(text.substr(offset, end - offset), value)) {
            return false;
        }
        values.push_back(value);
        if (comma == std::string_view::npos) {
            break;
        }
        offset = comma + 1U;
        if (offset == text.size()) {
            return false;
        }
    }
    std::sort(values.begin(), values.end(), [](const auto& lhs, const auto& rhs) {
        if constexpr (requires {
                          lhs.bytes;
                          lhs.single_block;
                      }) {
            return lhs.single_block != rhs.single_block ? lhs.single_block : lhs.bytes < rhs.bytes;
        } else {
            return lhs < rhs;
        }
    });
    values.erase(std::unique(values.begin(), values.end(),
                             [](const auto& lhs, const auto& rhs) {
                                 if constexpr (requires {
                                                   lhs.bytes;
                                                   lhs.single_block;
                                               }) {
                                     return lhs.bytes == rhs.bytes && lhs.single_block == rhs.single_block;
                                 } else {
                                     return lhs == rhs;
                                 }
                             }),
                 values.end());
    return true;
}

inline bool parse_size(const std::string_view text, WorkloadSize& size) {
    if (text == "single") {
        size = {0, true};
        return true;
    }
    std::uint64_t bytes = 0;
    if (!parse_unsigned(text, bytes) || bytes == 0) {
        return false;
    }
    size = {bytes, false};
    return true;
}

inline bool parse_seed(const std::string_view text, std::uint64_t& seed) {
    if (text.starts_with("0x") || text.starts_with("0X")) {
        const auto digits = text.substr(2);
        if (digits.empty()) {
            return false;
        }
        const auto result = std::from_chars(digits.data(), digits.data() + digits.size(), seed, 16);
        return result.ec == std::errc{} && result.ptr == digits.data() + digits.size();
    }
    return parse_unsigned(text, seed);
}

inline bool parse_custom_options(int& argc, char** argv, Options& options, std::string& error) {
    int write_index = 1;
    for (int read_index = 1; read_index < argc; ++read_index) {
        const std::string_view argument(argv[read_index]);
        if (!argument.starts_with("--pernix-")) {
            argv[write_index++] = argv[read_index];
            continue;
        }
        const auto equal = argument.find('=');
        if (equal == std::string_view::npos || equal == argument.size() - 1U) {
            error = "PERNIX options must use --pernix-name=value syntax";
            return false;
        }
        const auto name  = argument.substr(9U, equal - 9U);
        const auto value = argument.substr(equal + 1U);
        if (name == "suite") {
            if (!parse_suite(value, options.suite)) {
                error = "invalid --pernix-suite; use smoke, standard, full, scaling, or latency";
                return false;
            }
        } else if (name == "bits") {
            options.custom_bits = true;
            if (!parse_list(
                    value,
                    [](const std::string_view item, std::uint8_t& bits) {
                        std::uint64_t parsed = 0;
                        if (!parse_unsigned(item, parsed) || parsed < 1 || parsed > 32) {
                            return false;
                        }
                        bits = static_cast<std::uint8_t>(parsed);
                        return true;
                    },
                    options.bit_widths)) {
                error = "invalid --pernix-bits; provide comma-separated widths from 1 through 32";
                return false;
            }
        } else if (name == "blocks") {
            options.custom_blocks = true;
            if (!parse_list(
                    value,
                    [](const std::string_view item, std::uint32_t& block_bytes) {
                        std::uint64_t parsed = 0;
                        if (!parse_unsigned(item, parsed) || parsed > std::numeric_limits<std::uint32_t>::max()) {
                            return false;
                        }
                        block_bytes = static_cast<std::uint32_t>(parsed);
                        return std::find(validation::kBlockSizes.begin(), validation::kBlockSizes.end(), block_bytes) !=
                               validation::kBlockSizes.end();
                    },
                    options.block_sizes)) {
                error = "invalid --pernix-blocks; use comma-separated values from 64, 128, 256, 512, 1024";
                return false;
            }
        } else if (name == "sizes") {
            options.custom_sizes = true;
            if (!parse_list(value, parse_size, options.sizes)) {
                error = "invalid --pernix-sizes; use single and/or positive byte counts separated by commas";
                return false;
            }
        } else if (name == "threads") {
            options.custom_threads = true;
            if (!parse_list(
                    value,
                    [](const std::string_view item, unsigned& threads) {
                        std::uint64_t parsed = 0;
                        if (!parse_unsigned(item, parsed) || parsed == 0 || parsed > std::numeric_limits<unsigned>::max()) {
                            return false;
                        }
                        threads = static_cast<unsigned>(parsed);
                        return true;
                    },
                    options.openmp_thread_counts)) {
                error = "invalid --pernix-threads; provide positive comma-separated thread counts";
                return false;
            }
        } else if (name == "sequential-policy") {
            if (value == "explicit") options.explicit_sequential = true;
            else if (value == "direct") options.explicit_sequential = false;
            else { error = "invalid --pernix-sequential-policy; use direct or explicit"; return false; }
        } else if (name == "openmp-single") {
            if (value == "true") options.openmp_single = true;
            else if (value == "false") options.openmp_single = false;
            else { error = "invalid --pernix-openmp-single; use true or false"; return false; }
        } else if (name == "openmp-mode") {
            if (value == "auto") options.automatic_openmp = true;
            else if (value == "forced") options.automatic_openmp = false;
            else { error = "invalid --pernix-openmp-mode; use auto or forced"; return false; }
        } else if (name == "min-bytes-per-thread") {
            std::uint64_t parsed = 0;
            if (!parse_unsigned(value, parsed) || parsed > std::numeric_limits<std::size_t>::max()) {
                error = "invalid --pernix-min-bytes-per-thread"; return false;
            }
            options.min_bytes_per_thread = static_cast<std::size_t>(parsed);
        } else if (name == "distribution") {
            if (!validation::parse_distribution(value, options.distribution)) {
                error =
                    "invalid --pernix-distribution; use uniform, normal, constant, zero, increasing, decreasing, "
                    "correlated, quantization-boundary, saturation-boundary, or exceptional";
                return false;
            }
        } else if (name == "seed") {
            if (!parse_seed(value, options.seed)) {
                error = "invalid --pernix-seed; use an unsigned decimal or hexadecimal integer";
                return false;
            }
        } else if (name == "cuda-device") {
            std::uint64_t parsed = 0;
            if (!parse_unsigned(value, parsed) || parsed > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
                error = "invalid --pernix-cuda-device; use a nonnegative visible CUDA device ordinal";
                return false;
            }
            options.cuda_device_ordinal = static_cast<int>(parsed);
        } else {
            error = "unknown PERNIX option: --pernix-" + std::string(name);
            return false;
        }
    }
    argc       = write_index;
    argv[argc] = nullptr;
    return true;
}

inline std::vector<unsigned> default_thread_counts(const std::size_t available_cpus, const Suite suite) {
    std::vector<unsigned> candidates{1, 2, 4, 8, 16, 32, 64};
    if (available_cpus > 0 && available_cpus <= std::numeric_limits<unsigned>::max()) {
        candidates.push_back(static_cast<unsigned>(available_cpus));
    }
    candidates.erase(std::remove_if(candidates.begin(), candidates.end(),
                                    [available_cpus](const unsigned count) { return count == 0 || count > available_cpus; }),
                     candidates.end());
    if (suite == Suite::Smoke) {
        candidates.erase(std::remove_if(candidates.begin(), candidates.end(), [](const unsigned count) { return count > 2; }),
                         candidates.end());
    } else if (suite == Suite::Standard) {
        candidates.erase(std::remove_if(candidates.begin(), candidates.end(), [](const unsigned count) { return count > 8; }),
                         candidates.end());
    }
    if (candidates.empty()) {
        candidates.push_back(1);
    }
    std::sort(candidates.begin(), candidates.end());
    candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
    return candidates;
}

inline void configure_suite(Options& options, const bool openmp_enabled, const std::size_t available_cpus) {
    const auto all_bits = std::vector<std::uint8_t>(validation::kFrameworkBitWidths.begin(), validation::kFrameworkBitWidths.end());
    if (!options.custom_bits) {
        switch (options.suite) {
            case Suite::Smoke:
                options.bit_widths = {1, 8, 12, 24};
                break;
            case Suite::Standard:
            case Suite::Full:
            case Suite::Latency:
                options.bit_widths = all_bits;
                break;
            case Suite::Scaling:
                options.bit_widths = {12, 24};
                break;
        }
    }
    if (!options.custom_blocks) {
        options.block_sizes = options.suite == Suite::Full
                                  ? std::vector<std::uint32_t>(validation::kBlockSizes.begin(), validation::kBlockSizes.end())
                                  : std::vector<std::uint32_t>{64};
    }
    if (!options.custom_sizes) {
        switch (options.suite) {
            case Suite::Smoke:
                options.sizes = {
                    {0,    true },
                    {4096, false}
                };
                break;
            case Suite::Standard:
                options.sizes = {
                    {4096,   false},
                    {262144, false}
                };
                break;
            case Suite::Full:
                options.sizes = {
                    {0,         true },
                    {4096,      false},
                    {32768,     false},
                    {262144,    false},
                    {1048576,   false},
                    {4194304,   false},
                    {67108864,  false},
                    {268435456, false}
                };
                break;
            case Suite::Scaling:
                options.sizes = {
                    {67108864, false}
                };
                break;
            case Suite::Latency:
                options.sizes = {
                    {0, true}
                };
                break;
        }
    }
    options.both_float_types  = options.suite != Suite::Smoke && options.suite != Suite::Scaling;
    options.register_api_mode = options.suite != Suite::Scaling;
    options.register_openmp   = openmp_enabled && options.suite != Suite::Latency;
    if (!options.custom_threads) {
        options.openmp_thread_counts = default_thread_counts(available_cpus, options.suite);
    }
}

inline std::string_view suite_name(const Suite suite) noexcept {
    switch (suite) {
        case Suite::Smoke:
            return "smoke";
        case Suite::Standard:
            return "standard";
        case Suite::Full:
            return "full";
        case Suite::Scaling:
            return "scaling";
        case Suite::Latency:
            return "latency";
    }
    return "unknown";
}

inline std::string_view measurement_mode_name(const MeasurementMode mode) noexcept {
    return mode == MeasurementMode::Kernel ? "kernel" : "api";
}
}  // namespace pernix::benchmarks

#endif  // PERNIX_BENCHMARKS_COMMON_CONFIG_HPP
