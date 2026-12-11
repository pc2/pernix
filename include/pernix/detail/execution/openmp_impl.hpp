#ifndef PERNIX_DETAIL_EXECUTION_OPENMP_IMPL_HPP
#define PERNIX_DETAIL_EXECUTION_OPENMP_IMPL_HPP

#if !defined(_OPENMP)
#error "PERNIX_HEADER_ONLY_OPENMP requires OpenMP compiler and linker flags"
#endif
#include <omp.h>
#include <algorithm>
#include <cfenv>
#include <cstdint>
#include <limits>

namespace pernix::execution::detail_api {
inline bool openmp_available_impl() noexcept { return true; }

inline int openmp_run_impl(const OpenMP policy, const std::uint64_t units, const std::size_t bytes_per_unit,
                           const Callback callback, void* context, Report* report) noexcept {
    if (units == 0) {
        if (report) report->fallback = FallbackReason::Empty;
        return PERNIX_STATUS_OK;
    }
    if (omp_get_level() > 0) {
        if (report) report->fallback = FallbackReason::Nested;
        return callback(context, 0, units);
    }
    const int runtime_default = std::max(1, omp_get_max_threads());
    const int affinity_limit = std::max(1, omp_get_num_procs());
    const int thread_limit = std::max(1, omp_get_thread_limit());
    const int requested = policy.threads ? static_cast<int>(policy.threads) : runtime_default;
    const auto team = std::min<std::uint64_t>(units, static_cast<std::uint64_t>(std::min({requested, affinity_limit, thread_limit})));
    const auto minimum_units = policy.min_bytes_per_thread / bytes_per_unit + (policy.min_bytes_per_thread % bytes_per_unit != 0);
    if (!policy.force_parallel && minimum_units != 0 && units / team < minimum_units) {
        if (report) report->fallback = FallbackReason::Threshold;
        return callback(context, 0, units);
    }
    const int rounding = std::fegetround();
    if (rounding == -1) return PERNIX_STATUS_INVALID_ARGUMENT;
    int result = PERNIX_STATUS_OK;
    std::uint64_t first_error = std::numeric_limits<std::uint64_t>::max();
    unsigned actual = 1;
#pragma omp parallel num_threads(static_cast<int>(team)) shared(result, first_error, actual)
    {
        const auto size = static_cast<std::uint64_t>(omp_get_num_threads());
        const auto index = static_cast<std::uint64_t>(omp_get_thread_num());
#pragma omp single
        actual = static_cast<unsigned>(size);
        const auto range = pernix::detail::execution::partition(units, size, index);
        const int old_rounding = std::fegetround();
        int status = PERNIX_STATUS_OK;
        if (old_rounding == -1 || (old_rounding != rounding && std::fesetround(rounding) != 0)) {
            status = PERNIX_STATUS_INVALID_ARGUMENT;
        } else if (range.count != 0) {
            status = callback(context, range.first, range.count);
        }
        if (old_rounding != -1 && std::fegetround() != old_rounding && std::fesetround(old_rounding) != 0 &&
            status == PERNIX_STATUS_OK) status = PERNIX_STATUS_INVALID_ARGUMENT;
        if (status != PERNIX_STATUS_OK) {
#pragma omp critical(pernix_execution_error)
            {
                if (index < first_error) { first_error = index; result = status; }
            }
        }
    }
    if (report) { report->effective = EffectivePolicy::OpenMPExecution; report->actual_threads = actual; }
    return result;
}
}  // namespace pernix::execution::detail_api
#endif  // PERNIX_DETAIL_EXECUTION_OPENMP_IMPL_HPP
