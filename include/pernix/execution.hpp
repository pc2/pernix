#ifndef PERNIX_EXECUTION_HPP
#define PERNIX_EXECUTION_HPP

#include <pernix/detail/execution/partition.hpp>
#include <pernix/pernix.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>

namespace pernix::execution {
struct Sequential {};

namespace detail_api {
struct CompiledConfig {};
struct HeaderOpenMPConfig {};
struct HeaderSequentialConfig {};

// Separate policy types prevent differently configured header-only translation
// units from emitting conflicting OpenMP template instantiations.
template <typename Config>
struct OpenMPOptions {
    unsigned threads = 0;
    std::size_t min_bytes_per_thread = 16384;
    bool force_parallel = false;
};
}  // namespace detail_api

// min_bytes_per_thread is an estimated logical work size per worker. Zero
// disables the size threshold. The configuration is explicit per translation unit.
#if defined(PERNIX_USE_COMPILED_LIB) || defined(PERNIX_BUILD_LIB)
using OpenMP = detail_api::OpenMPOptions<detail_api::CompiledConfig>;
#elif defined(PERNIX_HEADER_ONLY_OPENMP)
using OpenMP = detail_api::OpenMPOptions<detail_api::HeaderOpenMPConfig>;
#else
using OpenMP = detail_api::OpenMPOptions<detail_api::HeaderSequentialConfig>;
#endif

template <typename Policy>
struct is_openmp_policy : std::false_type {};
template <typename Config>
struct is_openmp_policy<detail_api::OpenMPOptions<Config>> : std::true_type {};
template <typename Policy>
inline constexpr bool is_openmp_policy_v = is_openmp_policy<std::remove_cvref_t<Policy>>::value;
template <typename Policy>
concept PolicyType = std::is_same_v<std::remove_cvref_t<Policy>, Sequential> || is_openmp_policy_v<Policy>;

enum class EffectivePolicy : std::uint8_t { Sequential, OpenMPExecution };
enum class FallbackReason : std::uint8_t { None, Empty, Threshold, Nested };
struct Report {
    EffectivePolicy effective = EffectivePolicy::Sequential;
    FallbackReason fallback = FallbackReason::None;
    unsigned requested_threads = 0;
    unsigned actual_threads = 1;
};
using Range = detail::execution::Range;

namespace detail_api {
using Callback = int (*)(void*, std::uint64_t, std::uint64_t) noexcept;
#if defined(PERNIX_USE_COMPILED_LIB) || defined(PERNIX_BUILD_LIB)
extern "C" PERNIX_API bool pernix_execution_openmp_available() noexcept;
extern "C" PERNIX_API int pernix_execution_openmp_run(OpenMP, std::uint64_t, std::size_t, Callback, void*, Report*) noexcept;
#elif defined(PERNIX_HEADER_ONLY_OPENMP)
bool openmp_available_impl() noexcept;
int openmp_run_impl(OpenMP, std::uint64_t, std::size_t, Callback, void*, Report*) noexcept;
#endif
}  // namespace detail_api

static inline bool openmp_available() noexcept {
#if defined(PERNIX_USE_COMPILED_LIB) || defined(PERNIX_BUILD_LIB)
    return detail_api::pernix_execution_openmp_available();
#elif defined(PERNIX_HEADER_ONLY_OPENMP)
    return detail_api::openmp_available_impl();
#else
    return false;
#endif
}

template <typename Callback>
pernix_status execute_ranges(Sequential, const std::uint64_t units, std::size_t, Callback&& callback, Report* report = nullptr) {
    if (report) *report = {};
    if (units == 0) {
        if (report) report->fallback = FallbackReason::Empty;
        return PERNIX_STATUS_OK;
    }
    return static_cast<pernix_status>(callback(Range{0, units}));
}

template <typename Callback>
pernix_status execute_ranges(OpenMP policy, const std::uint64_t units, const std::size_t bytes_per_unit,
                             Callback&& callback, Report* report = nullptr) noexcept {
    if (report) *report = {EffectivePolicy::Sequential, FallbackReason::None, policy.threads, 1};
    if (policy.threads > static_cast<unsigned>(std::numeric_limits<int>::max()) || bytes_per_unit == 0)
        return PERNIX_STATUS_INVALID_ARGUMENT;
    if (!openmp_available()) return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
    using Function = std::remove_reference_t<Callback>;
    auto trampoline = [](void* context, std::uint64_t first, std::uint64_t count) noexcept -> int {
        try {
            return static_cast<int>((*static_cast<Function*>(context))(Range{first, count}));
        } catch (const std::bad_alloc&) {
            return PERNIX_STATUS_OUT_OF_MEMORY;
        } catch (...) {
            return PERNIX_STATUS_INVALID_ARGUMENT;
        }
    };
#if defined(PERNIX_USE_COMPILED_LIB) || defined(PERNIX_BUILD_LIB)
    return static_cast<pernix_status>(detail_api::pernix_execution_openmp_run(
        policy, units, bytes_per_unit, trampoline, const_cast<void*>(static_cast<const void*>(std::addressof(callback))), report));
#elif defined(PERNIX_HEADER_ONLY_OPENMP)
    return static_cast<pernix_status>(detail_api::openmp_run_impl(
        policy, units, bytes_per_unit, trampoline, const_cast<void*>(static_cast<const void*>(std::addressof(callback))), report));
#else
    (void)units; (void)trampoline; (void)callback;
    return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
#endif
}
}  // namespace pernix::execution

#if defined(PERNIX_HEADER_ONLY_OPENMP) && !defined(PERNIX_USE_COMPILED_LIB) && !defined(PERNIX_BUILD_LIB)
#include <pernix/detail/execution/openmp_impl.hpp>
#endif
#endif  // PERNIX_EXECUTION_HPP
