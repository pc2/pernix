#ifndef PERNIX_BENCHMARKS_COMMON_METADATA_HPP
#define PERNIX_BENCHMARKS_COMMON_METADATA_HPP

#include <pernix/detail/cpu_features.hpp>
#include <pernix/backend/sve.hpp>
#include <pernix/backend/sve2.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <benchmark/benchmark.h>
#include <validation/datasets.hpp>

#include "benchmark_build_config.hpp"

#if defined(__linux__)
#include <sched.h>
#include <unistd.h>

#include <sys/utsname.h>
#endif

#if defined(PERNIX_BENCHMARK_OPENMP)
#include <omp.h>
#endif

namespace pernix::benchmarks {
struct HostMetadata {
    std::vector<int> allowed_cpu_ids;
    std::size_t available_logical_cpus = 1;
    std::size_t openmp_processors = 0;
    std::string affinity               = "unavailable";
    std::string cpu_model              = "unavailable";
    std::string operating_system       = "unavailable";
    std::string kernel_version         = "unavailable";
    std::string architecture           = "unavailable";
    std::string runtime_cpu_features   = "none";
    std::string sve_vector_lengths_bytes = "unavailable";
    std::string sve2_vector_lengths_bytes = "unavailable";
    std::string cache_sizes            = "unavailable";
    std::string frequency_governor     = "unavailable";
    std::string physical_cores         = "unavailable";
    std::string numa_nodes             = "unavailable";
    std::string memory_capacity_bytes  = "unavailable";
};

inline std::string join_strings(const std::vector<std::string>& values, const std::string_view separator) {
    std::string result;
    for (const auto& value : values) {
        if (!result.empty()) {
            result += separator;
        }
        result += value;
    }
    return result;
}

inline std::string read_first_line(const std::filesystem::path& path) {
    std::ifstream input(path);
    std::string line;
    if (input && std::getline(input, line)) {
        return line;
    }
    return "unavailable";
}

inline HostMetadata collect_host_metadata() {
    HostMetadata metadata;
#if defined(__linux__)
    cpu_set_t cpu_set;
    CPU_ZERO(&cpu_set);
    if (sched_getaffinity(0, sizeof(cpu_set), &cpu_set) == 0) {
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (CPU_ISSET(cpu, &cpu_set)) {
                metadata.allowed_cpu_ids.push_back(cpu);
            }
        }
        if (!metadata.allowed_cpu_ids.empty()) {
            metadata.available_logical_cpus = metadata.allowed_cpu_ids.size();
            std::vector<std::string> ids;
            ids.reserve(metadata.allowed_cpu_ids.size());
            for (const int cpu : metadata.allowed_cpu_ids) {
                ids.push_back(std::to_string(cpu));
            }
            metadata.affinity = join_strings(ids, ",");
        }
    }

    struct utsname system_info{};
    if (uname(&system_info) == 0) {
        metadata.operating_system = std::string(system_info.sysname) + " " + system_info.release + " " + system_info.machine;
        metadata.kernel_version = system_info.release;
        metadata.architecture = system_info.machine;
    }

    std::ifstream cpuinfo("/proc/cpuinfo");
    std::string line;
    while (std::getline(cpuinfo, line)) {
        constexpr std::string_view model_prefix    = "model name\t: ";
        constexpr std::string_view hardware_prefix = "Hardware\t: ";
        if (line.starts_with(model_prefix)) {
            metadata.cpu_model = line.substr(model_prefix.size());
            break;
        }
        if (line.starts_with(hardware_prefix)) {
            metadata.cpu_model = line.substr(hardware_prefix.size());
        }
    }

    const long page_count = sysconf(_SC_PHYS_PAGES);
    const long page_size  = sysconf(_SC_PAGESIZE);
    if (page_count > 0 && page_size > 0) {
        metadata.memory_capacity_bytes = std::to_string(static_cast<std::uint64_t>(page_count) * static_cast<std::uint64_t>(page_size));
    }

    std::set<std::string> physical_cores;
    for (const int cpu : metadata.allowed_cpu_ids) {
        const auto cpu_path = std::filesystem::path("/sys/devices/system/cpu") / ("cpu" + std::to_string(cpu)) / "topology";
        const auto package  = read_first_line(cpu_path / "physical_package_id");
        const auto core     = read_first_line(cpu_path / "core_id");
        if (package != "unavailable" && core != "unavailable") {
            physical_cores.insert(package + ":" + core);
        }
    }
    if (!physical_cores.empty()) {
        metadata.physical_cores = std::to_string(physical_cores.size());
    }

    std::vector<std::string> caches;
    for (unsigned index = 0; index < 8; ++index) {
        const auto cache_path = std::filesystem::path("/sys/devices/system/cpu/cpu0/cache") / ("index" + std::to_string(index));
        if (!std::filesystem::exists(cache_path)) {
            break;
        }
        const auto level = read_first_line(cache_path / "level");
        const auto type  = read_first_line(cache_path / "type");
        const auto size  = read_first_line(cache_path / "size");
        if (level != "unavailable" && type != "unavailable" && size != "unavailable") {
            caches.push_back("L" + level + " " + type + " " + size);
        }
    }
    if (!caches.empty()) {
        metadata.cache_sizes = join_strings(caches, "; ");
    }

    metadata.frequency_governor = read_first_line("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor");
    unsigned nodes              = 0;
    for (unsigned node = 0; node < 1024; ++node) {
        if (std::filesystem::exists(std::filesystem::path("/sys/devices/system/node") / ("node" + std::to_string(node)))) {
            ++nodes;
        }
    }
    if (nodes != 0) {
        metadata.numa_nodes = std::to_string(nodes);
    }
#else
    metadata.operating_system = "non-Linux platform; details unavailable";
    const auto cpus           = std::thread::hardware_concurrency();
    if (cpus != 0) {
        metadata.available_logical_cpus = cpus;
    }
#endif

#if defined(PERNIX_BENCHMARK_OPENMP)
    const int openmp_processors = omp_get_num_procs();
    if (openmp_processors > 0) {
        metadata.openmp_processors = static_cast<std::size_t>(openmp_processors);
        metadata.available_logical_cpus = std::max(metadata.available_logical_cpus, metadata.openmp_processors);
    }
#endif

    const auto& features = pernix::internal::get_cached_cpu_features();
    std::vector<std::string> feature_names;
    if (features.avx2)
        feature_names.emplace_back("avx2");
    if (features.bmi2)
        feature_names.emplace_back("bmi2");
    if (features.avx512f)
        feature_names.emplace_back("avx512f");
    if (features.avx512dq)
        feature_names.emplace_back("avx512dq");
    if (features.avx512bw)
        feature_names.emplace_back("avx512bw");
    if (features.avx512vl)
        feature_names.emplace_back("avx512vl");
    if (features.avx512vbmi)
        feature_names.emplace_back("avx512vbmi");
    if (features.neon)
        feature_names.emplace_back("neon");
    if (features.sve)
        feature_names.emplace_back("sve");
    if (features.sve2)
        feature_names.emplace_back("sve2");
    metadata.runtime_cpu_features = feature_names.empty() ? "none detected" : join_strings(feature_names, ",");

    if (features.sve) {
#if defined(PERNIX_BUILD_ARM64_SVE_STAGES)
        if (pernix::internal::dispatch_registry::stage_backend_available(
                pernix::internal::dispatch_registry::StageBackend::Arm64Sve)) {
            std::set<std::size_t> observed_lengths;
            observed_lengths.insert(pernix::internal::sve_stage::current_vector_bytes());
#if defined(PERNIX_BENCHMARK_OPENMP)
#pragma omp parallel
            {
                const std::size_t bytes = pernix::internal::sve_stage::current_vector_bytes();
#pragma omp critical(pernix_sve_vl_metadata)
                observed_lengths.insert(bytes);
            }
#endif
            std::vector<std::string> lengths;
            lengths.reserve(observed_lengths.size());
            for (const std::size_t bytes : observed_lengths) lengths.push_back(std::to_string(bytes));
            metadata.sve_vector_lengths_bytes = join_strings(lengths, ",");
        } else {
            metadata.sve_vector_lengths_bytes = "runtime-unavailable";
        }
#else
        metadata.sve_vector_lengths_bytes = "runtime-available-stage-not-compiled";
#endif
    } else {
        metadata.sve_vector_lengths_bytes = "SVE-unavailable";
    }

    if (features.sve && features.sve2) {
#if defined(PERNIX_BUILD_ARM64_SVE2_STAGES)
        if (pernix::internal::dispatch_registry::stage_backend_available(
                pernix::internal::dispatch_registry::StageBackend::Arm64Sve2)) {
            std::set<std::size_t> observed_lengths;
            observed_lengths.insert(pernix::internal::sve2_stage::current_vector_bytes());
#if defined(PERNIX_BENCHMARK_OPENMP)
#pragma omp parallel
            {
                const std::size_t bytes = pernix::internal::sve2_stage::current_vector_bytes();
#pragma omp critical(pernix_sve2_vl_metadata)
                observed_lengths.insert(bytes);
            }
#endif
            std::vector<std::string> lengths;
            lengths.reserve(observed_lengths.size());
            for (const std::size_t bytes : observed_lengths) lengths.push_back(std::to_string(bytes));
            metadata.sve2_vector_lengths_bytes = join_strings(lengths, ",");
        } else {
            metadata.sve2_vector_lengths_bytes = "runtime-unavailable";
        }
#else
        metadata.sve2_vector_lengths_bytes = "runtime-available-stage-not-compiled";
#endif
    } else {
        metadata.sve2_vector_lengths_bytes = "SVE2-unavailable";
    }
    return metadata;
}

inline std::string slurm_value(const char* key) {
    const char* value = std::getenv(key);
    return value == nullptr || *value == '\0' ? "unavailable" : value;
}

inline std::string utc_timestamp() {
    const std::time_t now = std::time(nullptr);
    std::tm broken_down{};
#if defined(_WIN32)
    if (gmtime_s(&broken_down, &now) != 0) return "unavailable";
#else
    if (gmtime_r(&now, &broken_down) == nullptr) return "unavailable";
#endif
    char buffer[32]{};
    return std::strftime(buffer, sizeof(buffer), "%Y-%m-%dT%H:%M:%SZ", &broken_down) == 0 ? "unavailable" : buffer;
}

inline void add_context(const std::string_view key, const std::string& value) {
    benchmark::AddCustomContext(std::string(key), value);
}

inline void add_benchmark_metadata(const std::uint64_t seed, const validation::Distribution distribution, const std::string_view suite,
                                   const std::string& registry_summary) {
    const auto host = collect_host_metadata();
    const char* container_image = std::getenv("PERNIX_CONTAINER_IMAGE");
    add_context("pernix_version", PERNIX_BENCH_PROJECT_VERSION);
    add_context("git_commit", PERNIX_BENCH_GIT_COMMIT);
    add_context("git_dirty", PERNIX_BENCH_GIT_DIRTY);
    add_context("build_type", PERNIX_BENCH_BUILD_TYPE);
    add_context("compiler", PERNIX_BENCH_COMPILER_ID);
    add_context("compiler_version", PERNIX_BENCH_COMPILER_VERSION);
    add_context("cxx_standard", "C++20");
    add_context("compiler_flags", PERNIX_BENCH_COMPILER_FLAGS);
    add_context("lto", PERNIX_BENCH_LTO);
    add_context("google_benchmark_version", PERNIX_BENCH_GOOGLE_BENCHMARK_VERSION);
    add_context("meson_version", PERNIX_BENCH_MESON_VERSION);
    add_context("compiled_backends", PERNIX_BENCH_COMPILED_BACKENDS);
    add_context("target_architecture", PERNIX_BENCH_TARGET_ARCH);
    add_context("openmp_available", PERNIX_BENCH_OPENMP_AVAILABLE);
    add_context("operating_system", host.operating_system);
    add_context("kernel_version", host.kernel_version);
    add_context("cpu_architecture", host.architecture);
    add_context("experiment_timestamp_utc", utc_timestamp());
    add_context("container_image", container_image == nullptr || *container_image == '\0' ? "unavailable" : container_image);
    add_context("cpu_model", host.cpu_model);
    add_context("available_logical_cpus", std::to_string(host.available_logical_cpus));
    add_context("openmp_processors", std::to_string(host.openmp_processors));
    add_context("process_affinity", host.affinity);
    add_context("main_thread_affinity", host.affinity);
    add_context("runtime_cpu_features", host.runtime_cpu_features);
    add_context("sve_vector_lengths_bytes", host.sve_vector_lengths_bytes);
    add_context("sve2_vector_lengths_bytes", host.sve2_vector_lengths_bytes);
    add_context("physical_core_count", host.physical_cores);
    add_context("numa_nodes", host.numa_nodes);
    add_context("cache_sizes", host.cache_sizes);
    add_context("memory_capacity_bytes", host.memory_capacity_bytes);
    add_context("frequency_governor", host.frequency_governor);
    add_context("slurm_job_id", slurm_value("SLURM_JOB_ID"));
    add_context("slurm_node", slurm_value("SLURMD_NODENAME"));
    add_context("slurm_cpu_allocation", slurm_value("SLURM_CPUS_PER_TASK"));
    add_context("slurm_partition", slurm_value("SLURM_JOB_PARTITION"));
    add_context("slurm_account", slurm_value("SLURM_JOB_ACCOUNT"));
    add_context("slurm_gpu_allocation", slurm_value("SLURM_GPUS_ON_NODE"));
    add_context("openmp_environment_threads", slurm_value("OMP_NUM_THREADS"));
    add_context("openmp_environment_places", slurm_value("OMP_PLACES"));
    add_context("openmp_environment_proc_bind", slurm_value("OMP_PROC_BIND"));
    add_context("dataset_seed", std::to_string(seed));
    add_context("dataset_distribution", std::string(validation::distribution_name(distribution)));
    add_context("dataset_generator", "splitmix64-v1");
    add_context("rounding_mode", "nearest-even");
    add_context("benchmark_suite", std::string(suite));
    add_context("backend_registry", registry_summary);
#if defined(PERNIX_BENCHMARK_OPENMP)
    add_context("openmp_max_threads", std::to_string(omp_get_max_threads()));
#else
    add_context("openmp_max_threads", "unavailable");
#endif
}
}  // namespace pernix::benchmarks

#endif  // PERNIX_BENCHMARKS_COMMON_METADATA_HPP
