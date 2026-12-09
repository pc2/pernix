#ifndef PERNIX_VALIDATION_METRICS_HPP
#define PERNIX_VALIDATION_METRICS_HPP

#include <cmath>

#include <validation/workload.hpp>

namespace pernix::validation {
struct Metrics {
    double values_per_second      = 0.0;
    double blocks_per_second      = 0.0;
    double nanoseconds_per_value  = 0.0;
    double nanoseconds_per_block  = 0.0;
    double logical_gib_per_second = 0.0;
    double input_gib_per_second   = 0.0;
    double output_gib_per_second  = 0.0;
    double compression_ratio      = 0.0;
};

inline Metrics calculate_metrics(const Workload& workload, const double seconds) noexcept {
    Metrics metrics{};
    if (!(seconds > 0.0) || !std::isfinite(seconds) || workload.values == 0 || workload.blocks == 0) {
        return metrics;
    }
    constexpr double gibibyte      = 1073741824.0;
    const double values            = static_cast<double>(workload.values);
    const double blocks            = static_cast<double>(workload.blocks);
    metrics.values_per_second      = values / seconds;
    metrics.blocks_per_second      = blocks / seconds;
    metrics.nanoseconds_per_value  = seconds * 1.0e9 / values;
    metrics.nanoseconds_per_block  = seconds * 1.0e9 / blocks;
    metrics.logical_gib_per_second = static_cast<double>(workload.logical_bytes) / seconds / gibibyte;
    metrics.input_gib_per_second   = static_cast<double>(workload.input_bytes) / seconds / gibibyte;
    metrics.output_gib_per_second  = static_cast<double>(workload.output_bytes) / seconds / gibibyte;
    if (workload.compressed_bytes != 0) {
        metrics.compression_ratio = static_cast<double>(workload.logical_bytes) / static_cast<double>(workload.compressed_bytes);
    }
    return metrics;
}
}  // namespace pernix::validation

#endif  // PERNIX_VALIDATION_METRICS_HPP
