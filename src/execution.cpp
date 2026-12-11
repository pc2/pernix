#include <pernix/execution.hpp>
#if defined(PERNIX_BUILD_OPENMP_EXECUTOR)
#include <pernix/detail/execution/openmp_impl.hpp>
#endif

extern "C" PERNIX_API bool pernix_execution_openmp_available() noexcept {
#if defined(PERNIX_BUILD_OPENMP_EXECUTOR)
    return true;
#else
    return false;
#endif
}

extern "C" PERNIX_API int pernix_execution_openmp_run(pernix::execution::OpenMP policy, std::uint64_t units,
                                                       std::size_t bytes_per_unit, pernix::execution::detail_api::Callback callback,
                                                       void* context, pernix::execution::Report* report) noexcept {
#if defined(PERNIX_BUILD_OPENMP_EXECUTOR)
    return pernix::execution::detail_api::openmp_run_impl(policy, units, bytes_per_unit, callback, context, report);
#else
    (void)policy; (void)units; (void)bytes_per_unit; (void)callback; (void)context; (void)report;
    return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
#endif
}
