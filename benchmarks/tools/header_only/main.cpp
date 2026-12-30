#include <benchmark/benchmark.h>

#include <algorithm>
#include <array>
#include <cfenv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <span>
#include <string>
#include <string_view>
#include <sys/utsname.h>
#include <type_traits>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

#include <validation/oracle.hpp>

#include <pernix/pipeline.hpp>

#include "benchmark_build_config.hpp"

#if defined(PERNIX_USE_COMPILED_LIB) || defined(PERNIX_BUILD_LIB)
#error "This target must compile and run the header-only PERNIX implementation"
#endif

namespace {
using StageBackend = pernix::internal::dispatch_registry::StageBackend;
using SignedValue = pernix::detail::SignedQuantizedValue;
using RawValue = pernix::detail::RawPackedValue;

enum class Operation : std::uint8_t { Resolve, Quantize, Dequantize, Pack, Unpack, Compress, Decompress };

struct Case {
    Operation operation = Operation::Resolve;
    bool use_double = false;
    unsigned bits = 1;
    std::uint32_t block_bytes = 64;
    std::uint32_t blocks = 32;
    bool signed_values = true;
    int rounding_mode = FE_TONEAREST;
    bool rounding_stress = false;
    bool zero_stage_input = false;
};

std::string_view operation_name(const Operation operation) noexcept {
    switch (operation) {
        case Operation::Resolve: return "Resolve";
        case Operation::Quantize: return "Quantize";
        case Operation::Dequantize: return "Dequantize";
        case Operation::Pack: return "Pack";
        case Operation::Unpack: return "Unpack";
        case Operation::Compress: return "Compress";
        case Operation::Decompress: return "Decompress";
    }
    return "Unknown";
}

std::string_view rounding_name(const int mode) noexcept {
    switch (mode) {
        case FE_TONEAREST: return "nearest";
        case FE_DOWNWARD: return "downward";
        case FE_UPWARD: return "upward";
        case FE_TOWARDZERO: return "toward-zero";
        default: return "unsupported";
    }
}

std::size_t values_per_block(const Case& test_case) noexcept {
    return static_cast<std::size_t>(test_case.block_bytes) * 8U / test_case.bits;
}

pernix::RuntimePipelineRequest request_for(const Case& test_case) noexcept {
    pernix::RuntimePipelineRequest request{};
    request.bit_width = static_cast<std::uint8_t>(test_case.bits);
    request.block_bytes = test_case.block_bytes;
    request.numerical_backend = StageBackend::Scalar;
    request.integer_backend = StageBackend::Scalar;
    request.strategy = pernix::PipelineStrategy::Staged;
    return request;
}

std::string case_name(const Case& test_case) {
    std::string result = "HeaderOnly/" + std::string(operation_name(test_case.operation)) + "/" +
                         (test_case.use_double ? "f64" : "f32");
    if (test_case.operation == Operation::Dequantize || test_case.operation == Operation::Decompress ||
        test_case.operation == Operation::Pack) {
        result += test_case.signed_values ? "/signed" : "/unsigned";
    }
    result += "/bits:" + std::to_string(test_case.bits) + "/block:" + std::to_string(test_case.block_bytes);
    if (test_case.operation != Operation::Resolve) result += "/blocks:" + std::to_string(test_case.blocks);
    if (test_case.zero_stage_input) result += "/dataset:zero";
    if (test_case.rounding_stress) {
        result += "/round:" + std::string(rounding_name(test_case.rounding_mode)) + "/scale:1.25";
    }
    return result;
}

class RoundingGuard {
public:
    explicit RoundingGuard(const int mode) noexcept : old_mode_(std::fegetround()), valid_(old_mode_ != -1 && std::fesetround(mode) == 0) {}
    ~RoundingGuard() {
        if (old_mode_ != -1) static_cast<void>(std::fesetround(old_mode_));
    }
    bool valid() const noexcept { return valid_; }

private:
    int old_mode_;
    bool valid_;
};

template <typename FloatT>
void fill_input(const Case& test_case, const std::span<FloatT> values) {
    if (test_case.zero_stage_input) {
        std::fill(values.begin(), values.end(), FloatT{0});
        return;
    }
    for (std::size_t index = 0; index < values.size(); ++index) {
        const auto quarter_steps = static_cast<int>(index % 37U) - 18;
        values[index] = static_cast<FloatT>(quarter_steps) * static_cast<FloatT>(0.25);
    }
    static_cast<void>(test_case);
}

template <typename FloatT>
void run_case(benchmark::State& state, const Case& test_case) {
    RoundingGuard rounding(test_case.rounding_mode);
    if (!rounding.valid()) {
        state.SkipWithError("could not select requested floating-point rounding mode");
        return;
    }

    const std::size_t count = values_per_block(test_case) * test_case.blocks;
    const std::size_t byte_count = static_cast<std::size_t>(test_case.block_bytes) * test_case.blocks;
    const auto signed_limit = pernix::validation::signed_maximum(test_case.bits);
    const FloatT inverse_scale = test_case.rounding_stress ? static_cast<FloatT>(1.25) : FloatT{1};
    const FloatT scale = FloatT{1} / static_cast<FloatT>(signed_limit);

    std::vector<FloatT> input(count);
    std::vector<FloatT> output(count);
    std::vector<FloatT> expected_float(count);
    std::vector<SignedValue> signed_values(count);
    std::vector<SignedValue> quantized(count);
    std::vector<SignedValue> expected_quantized(count);
    std::vector<RawValue> raw_values(count);
    std::vector<RawValue> unpacked(count);
    std::vector<RawValue> expected_raw(count);
    std::vector<std::uint32_t> oracle_raw(count);
    std::vector<std::uint8_t> packed_input(byte_count);
    std::vector<std::uint8_t> packed_output(byte_count);
    std::vector<std::uint8_t> expected_packed(byte_count);
    fill_input(test_case, std::span<FloatT>(input));

    const std::uint32_t raw_mask = pernix::validation::raw_value_mask(test_case.bits);
    for (std::size_t index = 0; index < count; ++index) {
        raw_values[index] = test_case.zero_stage_input
                                ? RawValue{0}
                                : static_cast<RawValue>((index * 0x9E3779B1U + 0xA5A5U) & raw_mask);
        signed_values[index] = static_cast<SignedValue>(pernix::validation::interpret_signed(raw_values[index], test_case.bits));
        oracle_raw[index] = static_cast<std::uint32_t>(signed_values[index]);
    }
    if (test_case.operation == Operation::Decompress) {
        if (!pernix::validation::compress_oracle<FloatT>(input, test_case.bits, test_case.block_bytes,
                                                         inverse_scale, packed_input)) {
            state.SkipWithError("independent compression oracle rejected decompression input");
            return;
        }
    } else if (!pernix::validation::pack_raw_values(raw_values, test_case.bits, test_case.block_bytes, packed_input)) {
        state.SkipWithError("independent pack oracle rejected deterministic input");
        return;
    }

    pernix::detail::RuntimeStageFunctions functions{};
    const auto stage_status = pernix::detail::resolve_runtime_stage_functions(
        StageBackend::Scalar, StageBackend::Scalar, static_cast<std::uint8_t>(test_case.bits),
        test_case.block_bytes, &functions);
    if (stage_status != PERNIX_STATUS_OK) {
        state.SkipWithError("header-only scalar callback resolution failed");
        return;
    }

    pernix::RuntimePipelineDispatcher dispatcher;
    const auto request = request_for(test_case);
    if (pernix::RuntimePipelineDispatcher::create(request, dispatcher) != PERNIX_STATUS_OK) {
        state.SkipWithError("header-only RuntimePipelineDispatcher creation failed");
        return;
    }

    bool preflight_ok = false;
    switch (test_case.operation) {
        case Operation::Resolve: {
            pernix::RuntimePipelineDispatcher checked;
            preflight_ok = pernix::RuntimePipelineDispatcher::create(request, checked) == PERNIX_STATUS_OK && checked.configured();
            break;
        }
        case Operation::Quantize: {
            for (std::size_t index = 0; index < count; ++index) {
                expected_quantized[index] = pernix::validation::quantize_oracle(input[index], inverse_scale, test_case.bits);
            }
            if constexpr (std::is_same_v<FloatT, float>) functions.quantize_f32(input, inverse_scale, quantized);
            else functions.quantize_f64(input, inverse_scale, quantized);
            preflight_ok = quantized == expected_quantized;
            break;
        }
        case Operation::Dequantize: {
            if (!pernix::validation::dequantize_oracle<FloatT>(packed_input, test_case.bits, test_case.block_bytes,
                                                               test_case.blocks, scale, test_case.signed_values, expected_float)) {
                state.SkipWithError("independent dequantize oracle rejected deterministic input");
                return;
            }
            if (test_case.signed_values) {
                if constexpr (std::is_same_v<FloatT, float>) functions.dequantize_signed_f32(signed_values, scale, output);
                else functions.dequantize_signed_f64(signed_values, scale, output);
            } else {
                if constexpr (std::is_same_v<FloatT, float>) functions.dequantize_raw_f32(raw_values, scale, output);
                else functions.dequantize_raw_f64(raw_values, scale, output);
            }
            preflight_ok = output == expected_float;
            break;
        }
        case Operation::Pack: {
            if (!pernix::validation::pack_raw_values(oracle_raw, test_case.bits, test_case.block_bytes, expected_packed)) {
                state.SkipWithError("independent pack oracle rejected signed stage input");
                return;
            }
            functions.pack(signed_values, packed_output, test_case.blocks, test_case.block_bytes);
            preflight_ok = packed_output == expected_packed;
            break;
        }
        case Operation::Unpack: {
            if (!pernix::validation::unpack_raw_values(packed_input, test_case.bits, test_case.block_bytes,
                                                       test_case.blocks, expected_raw)) {
                state.SkipWithError("independent unpack oracle rejected deterministic input");
                return;
            }
            functions.unpack(packed_input, unpacked, test_case.blocks, test_case.block_bytes);
            preflight_ok = unpacked == expected_raw;
            break;
        }
        case Operation::Compress: {
            if (!pernix::validation::compress_oracle<FloatT>(input, test_case.bits, test_case.block_bytes,
                                                              inverse_scale, expected_packed)) {
                state.SkipWithError("independent compression oracle rejected deterministic input");
                return;
            }
            preflight_ok = dispatcher.compress_blocks<FloatT>(input, inverse_scale, packed_output, test_case.blocks) ==
                               PERNIX_STATUS_OK && packed_output == expected_packed;
            break;
        }
        case Operation::Decompress: {
            if (!pernix::validation::dequantize_oracle<FloatT>(packed_input, test_case.bits, test_case.block_bytes,
                                                               test_case.blocks, scale, test_case.signed_values, expected_float)) {
                state.SkipWithError("independent decompression oracle rejected deterministic input");
                return;
            }
            preflight_ok = dispatcher.decompress_blocks<FloatT>(packed_input, scale, output, test_case.blocks,
                                                                 test_case.signed_values) == PERNIX_STATUS_OK &&
                           output == expected_float;
            break;
        }
    }
    if (!preflight_ok) {
        state.SkipWithError("header-only implementation disagrees with the independent correctness oracle");
        return;
    }

    for (auto _ : state) {
        switch (test_case.operation) {
            case Operation::Resolve: {
                pernix::RuntimePipelineDispatcher resolved;
                const auto status = pernix::RuntimePipelineDispatcher::create(request, resolved);
                benchmark::DoNotOptimize(static_cast<int>(status));
                benchmark::DoNotOptimize(resolved.configured());
                break;
            }
            case Operation::Quantize:
                if constexpr (std::is_same_v<FloatT, float>) functions.quantize_f32(input, inverse_scale, quantized);
                else functions.quantize_f64(input, inverse_scale, quantized);
                benchmark::DoNotOptimize(quantized.data());
                benchmark::ClobberMemory();
                break;
            case Operation::Dequantize:
                if (test_case.signed_values) {
                    if constexpr (std::is_same_v<FloatT, float>) functions.dequantize_signed_f32(signed_values, scale, output);
                    else functions.dequantize_signed_f64(signed_values, scale, output);
                } else {
                    if constexpr (std::is_same_v<FloatT, float>) functions.dequantize_raw_f32(raw_values, scale, output);
                    else functions.dequantize_raw_f64(raw_values, scale, output);
                }
                benchmark::DoNotOptimize(output.data());
                benchmark::ClobberMemory();
                break;
            case Operation::Pack:
                functions.pack(signed_values, packed_output, test_case.blocks, test_case.block_bytes);
                benchmark::DoNotOptimize(packed_output.data());
                benchmark::ClobberMemory();
                break;
            case Operation::Unpack:
                functions.unpack(packed_input, unpacked, test_case.blocks, test_case.block_bytes);
                benchmark::DoNotOptimize(unpacked.data());
                benchmark::ClobberMemory();
                break;
            case Operation::Compress: {
                const auto status = dispatcher.compress_blocks<FloatT>(input, inverse_scale, packed_output, test_case.blocks);
                benchmark::DoNotOptimize(static_cast<int>(status));
                benchmark::DoNotOptimize(packed_output.data());
                benchmark::ClobberMemory();
                break;
            }
            case Operation::Decompress: {
                const auto status = dispatcher.decompress_blocks<FloatT>(packed_input, scale, output, test_case.blocks,
                                                                          test_case.signed_values);
                benchmark::DoNotOptimize(static_cast<int>(status));
                benchmark::DoNotOptimize(output.data());
                benchmark::ClobberMemory();
                break;
            }
        }
    }

    state.counters["blocks_per_iteration"] = test_case.blocks;
    if (test_case.operation == Operation::Resolve) {
        state.SetItemsProcessed(state.iterations());
        return;
    }
    const std::int64_t element_count = static_cast<std::int64_t>(count);
    state.SetItemsProcessed(state.iterations() * element_count);
    const std::int64_t bytes_per_iteration = test_case.operation == Operation::Pack ||
                                                      test_case.operation == Operation::Unpack
                                                  ? static_cast<std::int64_t>(byte_count)
                                                  : static_cast<std::int64_t>(byte_count + count * sizeof(FloatT));
    state.SetBytesProcessed(state.iterations() * bytes_per_iteration);
}

template <typename FloatT>
void register_case(const Case test_case) {
    const std::string name = case_name(test_case);
    auto* registered = benchmark::RegisterBenchmark(name.c_str(), [test_case](benchmark::State& state) {
        run_case<FloatT>(state, test_case);
    });
    registered->UseRealTime()->Unit(benchmark::kNanosecond);
}

void register_case(const Case test_case) {
    if (test_case.use_double) register_case<double>(test_case);
    else register_case<float>(test_case);
}

void add_workload(const bool use_double, const unsigned bits, const std::uint32_t block_bytes,
                  const std::uint32_t blocks, const bool add_unsigned, const bool zero_stage_input = false) {
    for (const auto operation : {Operation::Quantize, Operation::Pack, Operation::Unpack, Operation::Compress}) {
        const bool zero = zero_stage_input && operation != Operation::Compress;
        register_case(Case{operation, use_double, bits, block_bytes, blocks, true, FE_TONEAREST, false, zero});
    }
    register_case(Case{Operation::Dequantize, use_double, bits, block_bytes, blocks, true});
    register_case(Case{Operation::Decompress, use_double, bits, block_bytes, blocks, true});
    if (add_unsigned) {
        register_case(Case{Operation::Dequantize, use_double, bits, block_bytes, blocks, false});
        register_case(Case{Operation::Decompress, use_double, bits, block_bytes, blocks, false});
    }
}

void register_initial_matrix() {
    for (const unsigned bits : {1U, 12U, 32U}) {
        for (const std::uint32_t block_bytes : {64U, 128U, 256U, 512U, 1024U}) {
            register_case(Case{Operation::Resolve, false, bits, block_bytes, 32});
            add_workload(false, bits, block_bytes, 32, false, true);
        }
    }
}

void register_extended_matrix() {
    for (const bool use_double : {false, true}) {
        for (const unsigned bits : {1U, 2U, 8U, 12U, 16U, 24U, 31U, 32U}) {
            for (const std::uint32_t block_bytes : {64U, 128U, 256U, 512U, 1024U}) {
                register_case(Case{Operation::Resolve, use_double, bits, block_bytes, 32});
                for (const std::uint32_t blocks : {1U, 32U, 512U}) {
                    add_workload(use_double, bits, block_bytes, blocks, true);
                }
            }
        }
        for (const unsigned bits : {1U, 12U, 32U}) {
            for (const int mode : {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO}) {
                register_case(Case{Operation::Quantize, use_double, bits, 64, 32, true, mode, true});
                register_case(Case{Operation::Compress, use_double, bits, 64, 32, true, mode, true});
            }
        }
    }
}

void add_build_context() {
    benchmark::AddCustomContext("pernix_source_revision", PERNIX_BENCH_GIT_COMMIT);
    benchmark::AddCustomContext("pernix_source_dirty", PERNIX_BENCH_GIT_DIRTY);
    benchmark::AddCustomContext("header_only_target", "true");
    benchmark::AddCustomContext("compiled_pernix_library_linked", "false");
    benchmark::AddCustomContext("backend", "scalar");
    benchmark::AddCustomContext("execution", "sequential");
    benchmark::AddCustomContext("compiler_id", PERNIX_BENCH_COMPILER_ID);
    benchmark::AddCustomContext("compiler_version", PERNIX_BENCH_COMPILER_VERSION);
    benchmark::AddCustomContext("build_type", PERNIX_BENCH_BUILD_TYPE);
    benchmark::AddCustomContext("compiler_flags", PERNIX_BENCH_COMPILER_FLAGS);
    benchmark::AddCustomContext("lto", PERNIX_BENCH_LTO);
    benchmark::AddCustomContext("google_benchmark_version", PERNIX_BENCH_GOOGLE_BENCHMARK_VERSION);
    benchmark::AddCustomContext("meson_version", PERNIX_BENCH_MESON_VERSION);
    benchmark::AddCustomContext("target_arch", PERNIX_BENCH_TARGET_ARCH);
    benchmark::AddCustomContext("cxx_standard", "C++20");
    benchmark::AddCustomContext("dataset", "deterministic-mod37-v1");
#if defined(__linux__)
    std::ifstream cpuinfo("/proc/cpuinfo");
    std::string line;
    bool hypervisor_flag = false;
    bool model_added = false;
    while (std::getline(cpuinfo, line)) {
        if (!model_added && line.starts_with("model name") && line.find(':') != std::string::npos) {
            benchmark::AddCustomContext("host_cpu_model", line.substr(line.find(':') + 2));
            model_added = true;
        }
        if (line.starts_with("flags") && line.find(" hypervisor") != std::string::npos) hypervisor_flag = true;
    }
    benchmark::AddCustomContext("host_hypervisor_flag", hypervisor_flag ? "true" : "false");
    cpu_set_t affinity;
    CPU_ZERO(&affinity);
    std::ostringstream affinity_text;
    if (sched_getaffinity(0, sizeof(affinity), &affinity) == 0) {
        bool first = true;
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (!CPU_ISSET(cpu, &affinity)) continue;
            if (!first) affinity_text << ',';
            affinity_text << cpu;
            first = false;
        }
        benchmark::AddCustomContext("host_affinity_cpus", affinity_text.str());
    }
    struct utsname kernel {};
    if (uname(&kernel) == 0) benchmark::AddCustomContext("kernel_release", kernel.release);
#endif
}

}  // namespace

int main(int argc, char** argv) {
    enum class Matrix { Initial, Extended };
    Matrix matrix = Matrix::Initial;
    int output_argc = 1;
    for (int index = 1; index < argc; ++index) {
        constexpr std::string_view prefix = "--pernix-matrix=";
        const std::string_view argument(argv[index]);
        if (argument.starts_with(prefix)) {
            const auto value = argument.substr(prefix.size());
            if (value == "extended") matrix = Matrix::Extended;
            else if (value == "initial") matrix = Matrix::Initial;
            else {
                std::fprintf(stderr, "invalid --pernix-matrix value: %.*s\n", static_cast<int>(value.size()), value.data());
                return 2;
            }
        } else {
            argv[output_argc++] = argv[index];
        }
    }
    argc = output_argc;
    argv[argc] = nullptr;

    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv)) return 2;
    add_build_context();
    if (matrix == Matrix::Initial) register_initial_matrix();
    else register_extended_matrix();
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
