#include <cstdio>
#include <string>

#include <benchmark/benchmark.h>

#include "common/config.hpp"
#include "common/metadata.hpp"
#include "common/registration.hpp"

#if defined(PERNIX_BENCHMARK_OPENMP)
#include <omp.h>
#endif

int main(int argc, char** argv) {
    pernix::benchmarks::Options options;
    std::string error;
    if (!pernix::benchmarks::parse_custom_options(argc, argv, options, error)) {
        std::fprintf(stderr, "PERNIX benchmark argument error: %s\n", error.c_str());
        return 2;
    }

    // Capture the process allocation before the OpenMP runtime applies OMP_PROC_BIND
    // to the initial thread and narrows its sched affinity to one place.
    const auto host = pernix::benchmarks::collect_host_metadata();

#if defined(PERNIX_BENCHMARK_OPENMP)
    constexpr bool openmp_enabled = true;
    omp_set_dynamic(0);
    omp_set_max_active_levels(1);
#else
    constexpr bool openmp_enabled = false;
#endif
    if (options.custom_threads && !openmp_enabled) {
        std::fprintf(stderr, "PERNIX benchmark argument error: --pernix-threads requires an OpenMP-enabled build\n");
        return 2;
    }
    if (options.custom_threads && options.suite == pernix::benchmarks::Suite::Latency) {
        std::fprintf(stderr, "PERNIX benchmark argument error: the latency suite measures single-block calls and has no OpenMP cases\n");
        return 2;
    }
    if (options.custom_threads) {
        for (const auto threads : options.openmp_thread_counts) {
            if (threads > host.available_logical_cpus) {
                std::fprintf(stderr, "PERNIX benchmark argument error: requested threads exceed the process CPU affinity\n");
                return 2;
            }
        }
    }
    pernix::benchmarks::configure_suite(options, openmp_enabled, host.available_logical_cpus);

    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv)) {
        return 2;
    }

    const auto registry = pernix::benchmarks::register_benchmarks(options);
    pernix::benchmarks::add_benchmark_metadata(options.seed, options.distribution, pernix::benchmarks::suite_name(options.suite),
                                               registry.summary());
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
