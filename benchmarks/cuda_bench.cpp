#include <pernix/cuda/cuda.hpp>

#include <benchmark/benchmark.h>
#include <validation/oracle.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace pernix::benchmarks {
namespace {
constexpr std::size_t codec_blocks = 2048;

template <typename T>
bool allocate(T*& pointer, const std::size_t count) {
    return cudaMalloc(reinterpret_cast<void**>(&pointer), count * sizeof(T)) == cudaSuccess;
}

struct Context {
    unsigned bits{12};
    unsigned block_bytes{64};
    std::size_t codec_block_count{codec_blocks};
    std::size_t values_per_block{};
    std::size_t value_count{};
    std::size_t packed_bytes{};
    cuda::Execution execution{};
    cudaStream_t stream{};
    cudaEvent_t start{};
    cudaEvent_t stop{};
    float* input{};
    double* input64{};
    float* decoded{};
    double* decoded64{};
    float* pipeline_output{};
    double* pipeline_output64{};
    float* unsigned_decoded{};
    double* unsigned_decoded64{};
    std::int32_t* quantized{};
    std::uint32_t* raw{};
    std::uint32_t* unpacked{};
    std::uint8_t* packed{};
    std::uint8_t* raw_packed{};
    std::byte* workspace{};
    std::size_t workspace_size{};
    std::vector<float> host_input;
    std::vector<std::uint8_t> host_transfer_output;
    int capability{};
    bool ready{};

    ~Context() {
        if (stream != nullptr) cudaStreamSynchronize(stream);
        if (workspace != nullptr) cudaFree(workspace);
        if (raw_packed != nullptr) cudaFree(raw_packed);
        if (packed != nullptr) cudaFree(packed);
        if (unpacked != nullptr) cudaFree(unpacked);
        if (raw != nullptr) cudaFree(raw);
        if (quantized != nullptr) cudaFree(quantized);
        if (pipeline_output != nullptr) cudaFree(pipeline_output);
        if (pipeline_output64 != nullptr) cudaFree(pipeline_output64);
        if (unsigned_decoded != nullptr) cudaFree(unsigned_decoded);
        if (unsigned_decoded64 != nullptr) cudaFree(unsigned_decoded64);
        if (decoded != nullptr) cudaFree(decoded);
        if (decoded64 != nullptr) cudaFree(decoded64);
        if (input64 != nullptr) cudaFree(input64);
        if (input != nullptr) cudaFree(input);
        if (start != nullptr) cudaEventDestroy(start);
        if (stop != nullptr) cudaEventDestroy(stop);
        if (stream != nullptr) cudaStreamDestroy(stream);
    }

    bool initialize(const unsigned requested_bits = 12, const unsigned requested_block_bytes = 64,
                    const std::size_t requested_codec_block_count = codec_blocks) {
        if (requested_bits == 0 || requested_bits > 32 ||
            (requested_block_bytes != 64 && requested_block_bytes != 128 && requested_block_bytes != 256 &&
             requested_block_bytes != 512 && requested_block_bytes != 1024) || requested_codec_block_count == 0) return false;
        bits = requested_bits;
        block_bytes = requested_block_bytes;
        codec_block_count = requested_codec_block_count;
        values_per_block = static_cast<std::size_t>(block_bytes) * 8U / bits;
        if (codec_block_count > static_cast<std::size_t>(-1) / values_per_block ||
            codec_block_count > static_cast<std::size_t>(-1) / block_bytes) return false;
        value_count = codec_block_count * values_per_block;
        packed_bytes = codec_block_count * block_bytes;
        int count = 0;
        if (!cuda::device_count(count) || count == 0) return false;
        if (cudaSetDevice(0) != cudaSuccess || cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess ||
            !cuda::current_execution(execution, stream))
            return false;
        cuda::DeviceProperties properties{};
        if (!cuda::device_properties(0, properties)) return false;
        capability = properties.major * 10 + properties.minor;
        if (cudaEventCreate(&start) != cudaSuccess || cudaEventCreate(&stop) != cudaSuccess) return false;
        if (!allocate(input, value_count) || !allocate(input64, value_count) || !allocate(decoded, value_count) ||
            !allocate(decoded64, value_count) || !allocate(pipeline_output, value_count) ||
            !allocate(pipeline_output64, value_count) || !allocate(unsigned_decoded, value_count) ||
            !allocate(unsigned_decoded64, value_count) ||
            !allocate(quantized, value_count) || !allocate(raw, value_count) || !allocate(unpacked, value_count) ||
            !allocate(packed, packed_bytes) || !allocate(raw_packed, packed_bytes)) return false;
        if (!cuda::RuntimePipeline<float>::workspace_bytes(bits, block_bytes, codec_block_count, workspace_size).ok() ||
            cudaMalloc(reinterpret_cast<void**>(&workspace), workspace_size) != cudaSuccess) return false;

        host_input.resize(value_count);
        host_transfer_output.resize(packed_bytes);
        std::vector<double> host_input64(value_count);
        std::vector<std::uint32_t> host_raw(value_count);
        for (std::size_t i = 0; i < value_count; ++i) {
            host_input[i] = static_cast<float>(static_cast<int>(i % 211U) - 105) / 8.0F;
            host_input64[i] = static_cast<double>(static_cast<int>(i % 211U) - 105) / 8.0;
            host_raw[i] = static_cast<std::uint32_t>((i * 2654435761U) ^ (i << 17U));
        }
        if (cudaMemcpyAsync(input, host_input.data(), value_count * sizeof(float), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(input64, host_input64.data(), value_count * sizeof(double), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(raw, host_raw.data(), value_count * sizeof(std::uint32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess)
            return false;

        std::vector<std::uint8_t> expected_compressed(packed_bytes);
        std::vector<std::uint8_t> expected_compressed64(packed_bytes);
        std::vector<std::uint8_t> expected_raw_packed(packed_bytes);
        std::vector<float> expected_signed_f32(value_count);
        std::vector<double> expected_signed_f64(value_count);
        std::vector<float> expected_unsigned_f32(value_count);
        std::vector<double> expected_unsigned_f64(value_count);
        std::vector<std::int32_t> host_quantized(value_count);
        std::vector<double> expected_pipeline64(value_count);
        if (!validation::compress_oracle<float>(host_input, bits, block_bytes, 1.0F, expected_compressed) ||
            !validation::compress_oracle<double>(host_input64, bits, block_bytes, 1.0, expected_compressed64) ||
            !validation::pack_raw_values(host_raw, bits, block_bytes, expected_raw_packed)) return false;
        if (expected_compressed64 != expected_compressed) return false;
        for (std::size_t i = 0; i < value_count; ++i) {
            host_quantized[i] = validation::quantize_oracle(host_input[i], 1.0F, bits);
            expected_signed_f32[i] = static_cast<float>(host_quantized[i]) * 0.25F;
            expected_signed_f64[i] = static_cast<double>(host_quantized[i]) * 0.1;
            expected_unsigned_f32[i] = static_cast<float>(host_raw[i]) * 0.1F;
            expected_unsigned_f64[i] = static_cast<double>(host_raw[i]) * 0.1;
        }
        if (!validation::dequantize_oracle<double>(expected_compressed, bits, block_bytes, codec_block_count, 0.25, true,
                                                    expected_pipeline64)) return false;
        std::vector<std::uint32_t> expected_raw_unpacked(value_count);
        if (!validation::unpack_raw_values(expected_raw_packed, bits, block_bytes, codec_block_count, expected_raw_unpacked)) return false;

        if (!cuda::RuntimeQuantizer<float>::enqueue({input, value_count}, 1.0F, bits, {quantized, value_count}, execution) ||
            !cuda::RuntimePacker<std::int32_t>::enqueue({quantized, value_count}, {packed, packed_bytes}, bits, block_bytes, execution) ||
            !cuda::synchronize(execution)) return false;
        std::vector<std::uint8_t> actual_signed_packed(packed_bytes);
        if (cudaMemcpy(actual_signed_packed.data(), packed, packed_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
            actual_signed_packed != expected_compressed) return false;

        if (
            !cuda::RuntimePacker<std::uint32_t>::enqueue({raw, value_count}, {raw_packed, packed_bytes}, bits, block_bytes, execution) ||
            !cuda::RuntimeUnpacker::enqueue({raw_packed, packed_bytes}, {unpacked, value_count}, bits, block_bytes, execution) ||
            !cuda::Dequantizer<float>::signed_values({quantized, value_count}, 0.25F, {decoded, value_count}, execution) ||
            !cuda::Dequantizer<double>::signed_values({quantized, value_count}, 0.1, {decoded64, value_count}, execution) ||
            !cuda::Dequantizer<float>::unsigned_values({raw, value_count}, 0.1F, {unsigned_decoded, value_count}, execution) ||
            !cuda::Dequantizer<double>::unsigned_values({raw, value_count}, 0.1, {unsigned_decoded64, value_count}, execution) ||
            !cuda::RuntimePipeline<float>::compress({input, value_count}, 1.0F, {packed, packed_bytes},
                {workspace, workspace_size}, bits, block_bytes, codec_block_count, execution) ||
            !cuda::RuntimePipeline<float>::decompress({packed, packed_bytes}, 0.25F, {pipeline_output, value_count},
                {workspace, workspace_size}, bits, block_bytes, codec_block_count, true, execution) ||
            !cuda::RuntimePipeline<double>::compress({input64, value_count}, 1.0, {packed, packed_bytes},
                {workspace, workspace_size}, bits, block_bytes, codec_block_count, execution) ||
            !cuda::RuntimePipeline<double>::decompress({packed, packed_bytes}, 0.25, {pipeline_output64, value_count},
                {workspace, workspace_size}, bits, block_bytes, codec_block_count, true, execution) ||
            !cuda::RuntimePipeline<float>::compress_fused({input, value_count}, 1.0F, {packed, packed_bytes},
                bits, block_bytes, codec_block_count, execution) ||
            !cuda::RuntimePipeline<float>::decompress_fused({packed, packed_bytes}, 0.25F, {pipeline_output, value_count},
                bits, block_bytes, codec_block_count, true, execution) ||
            !cuda::RuntimePipeline<double>::compress_fused({input64, value_count}, 1.0, {packed, packed_bytes},
                bits, block_bytes, codec_block_count, execution) ||
            !cuda::RuntimePipeline<double>::decompress_fused({packed, packed_bytes}, 0.25, {pipeline_output64, value_count},
                bits, block_bytes, codec_block_count, true, execution) ||
            !cuda::synchronize(execution)) return false;

        std::size_t fused_workspace = 1U;
        if (!cuda::RuntimePipeline<float>::workspace_bytes(cuda::PipelineStrategy::Fused, bits, block_bytes,
                                                            codec_block_count, fused_workspace) || fused_workspace != 0)
            return false;

        std::vector<std::uint8_t> actual(packed_bytes);
        std::vector<std::uint8_t> actual_raw_packed(packed_bytes);
        std::vector<std::uint32_t> actual_raw(value_count);
        std::vector<double> actual_signed64(value_count);
        if (cudaMemcpy(actual.data(), packed, packed_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(actual_raw_packed.data(), raw_packed, packed_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(actual_raw.data(), unpacked, value_count * sizeof(std::uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(actual_signed64.data(), decoded64, value_count * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess)
            return false;
        if (actual != expected_compressed || actual_raw_packed != expected_raw_packed || actual_raw != expected_raw_unpacked ||
            actual_signed64 != expected_signed_f64) return false;
        std::vector<double> actual_f64(value_count);
        std::vector<float> actual_f32(value_count);
        std::vector<double> actual_unsigned64(value_count);
        std::vector<float> actual_unsigned32(value_count);
        if (cudaMemcpy(actual_f64.data(), pipeline_output64, value_count * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess ||
            actual_f64 != expected_pipeline64) return false;
        std::vector<float> actual_pipeline_f32(value_count);
        if (cudaMemcpy(actual_pipeline_f32.data(), pipeline_output, value_count * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
            actual_pipeline_f32 != expected_signed_f32) return false;
        if (cudaMemcpy(actual_f32.data(), decoded, value_count * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(actual_unsigned32.data(), unsigned_decoded, value_count * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(actual_unsigned64.data(), unsigned_decoded64, value_count * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess ||
            actual_f32 != expected_signed_f32 || actual_unsigned32 != expected_unsigned_f32 ||
            actual_unsigned64 != expected_unsigned_f64) return false;
        ready = true;
        return true;
    }
};

using Operation = cuda::Status (*)(Context&);
cuda::Status compress(Context& c);

void run_device_timing(benchmark::State& state, const std::shared_ptr<Context>& context,
                       const Operation operation, const std::size_t items, const std::size_t bytes,
                       const unsigned kernel_launches, const std::size_t global_workspace_bytes) {
    for (auto _ : state) {
        (void)_;
        if (cudaEventRecord(context->start, context->stream) != cudaSuccess) {
            state.SkipWithError("failed to record CUDA start event");
            break;
        }
        const auto status = operation(*context);
        if (!status || cudaEventRecord(context->stop, context->stream) != cudaSuccess ||
            cudaEventSynchronize(context->stop) != cudaSuccess) {
            state.SkipWithError(status ? "CUDA event completion failed" : status.message());
            break;
        }
        float elapsed_ms = 0.0F;
        if (cudaEventElapsedTime(&elapsed_ms, context->start, context->stop) != cudaSuccess) {
            state.SkipWithError("failed to read CUDA event elapsed time");
            break;
        }
        state.SetIterationTime(static_cast<double>(elapsed_ms) / 1000.0);
    }
    if (state.iterations() > 0) {
        state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(items));
        state.SetBytesProcessed(state.iterations() * static_cast<std::int64_t>(bytes));
    }
    state.counters["gpu_cc"] = context->capability;
    state.counters["codec_block_bytes"] = context->block_bytes;
    state.counters["codec_blocks"] = context->codec_block_count;
    state.counters["threads_per_block"] = 256;
    state.counters["work_values"] = context->value_count;
    state.counters["kernel_launches"] = kernel_launches;
    state.counters["global_workspace_bytes"] = global_workspace_bytes;
}

void run_submission_timing(benchmark::State& state, const std::shared_ptr<Context>& context,
                           const Operation operation) {
    for (auto _ : state) {
        (void)_;
        const auto before = std::chrono::steady_clock::now();
        const auto status = operation(*context);
        const auto after = std::chrono::steady_clock::now();
        if (!status) {
            state.SkipWithError(status.message());
            break;
        }
        state.SetIterationTime(std::chrono::duration<double>(after - before).count());
        // Keep one operation in flight so queue depth does not dominate submission timing.
        if (!cuda::synchronize(context->execution)) {
            state.SkipWithError("CUDA stream synchronization failed after host submission");
            break;
        }
    }
    state.counters["gpu_cc"] = context->capability;
    state.counters["codec_block_bytes"] = context->block_bytes;
    state.counters["codec_blocks"] = context->codec_block_count;
    state.counters["threads_per_block"] = 256;
    state.counters["kernel_launches"] = 1;
}

void run_completed_timing(benchmark::State& state, const std::shared_ptr<Context>& context,
                          const Operation operation) {
    for (auto _ : state) {
        (void)_;
        const auto before = std::chrono::steady_clock::now();
        const auto status = operation(*context);
        if (!status || !cuda::synchronize(context->execution)) {
            state.SkipWithError(status ? "CUDA stream synchronization failed" : status.message());
            break;
        }
        const auto after = std::chrono::steady_clock::now();
        state.SetIterationTime(std::chrono::duration<double>(after - before).count());
    }
    state.counters["gpu_cc"] = context->capability;
    state.counters["codec_block_bytes"] = context->block_bytes;
    state.counters["codec_blocks"] = context->codec_block_count;
    state.counters["work_values"] = context->value_count;
}

void run_transfer_timing(benchmark::State& state, const std::shared_ptr<Context>& context) {
    const auto input_bytes = context->value_count * sizeof(float);
    for (auto _ : state) {
        (void)_;
        const auto before = std::chrono::steady_clock::now();
        auto error = cudaMemcpyAsync(context->input, context->host_input.data(), input_bytes,
                                     cudaMemcpyHostToDevice, context->stream);
        auto status = error == cudaSuccess ? compress(*context) : cuda::Status{cuda::StatusCode::RuntimeFailure, error};
        if (!status || (error = cudaMemcpyAsync(context->host_transfer_output.data(), context->packed,
                                                context->packed_bytes, cudaMemcpyDeviceToHost,
                                                context->stream)) != cudaSuccess ||
            !cuda::synchronize(context->execution)) {
            state.SkipWithError(!status ? status.message() : "CUDA transfer-inclusive operation failed");
            break;
        }
        const auto after = std::chrono::steady_clock::now();
        state.SetIterationTime(std::chrono::duration<double>(after - before).count());
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(context->value_count));
    state.SetBytesProcessed(state.iterations() * static_cast<std::int64_t>(context->value_count * sizeof(float) +
                                                                          context->packed_bytes));
    state.counters["gpu_cc"] = context->capability;
    state.counters["codec_block_bytes"] = context->block_bytes;
    state.counters["codec_blocks"] = context->codec_block_count;
    state.counters["work_values"] = context->value_count;
}

cuda::Status quantize(Context& c) { return cuda::RuntimeQuantizer<float>::enqueue({c.input, c.value_count}, 1.0F, c.bits, {c.quantized, c.value_count}, c.execution); }
cuda::Status quantize_f64(Context& c) { return cuda::RuntimeQuantizer<double>::enqueue({c.input64, c.value_count}, 1.0, c.bits, {c.quantized, c.value_count}, c.execution); }
cuda::Status dequantize(Context& c) { return cuda::Dequantizer<float>::signed_values({c.quantized, c.value_count}, 0.25F, {c.decoded, c.value_count}, c.execution); }
cuda::Status dequantize_f64(Context& c) { return cuda::Dequantizer<double>::signed_values({c.quantized, c.value_count}, 0.1, {c.decoded64, c.value_count}, c.execution); }
cuda::Status dequantize_u32_f32(Context& c) { return cuda::Dequantizer<float>::unsigned_values({c.raw, c.value_count}, 0.1F, {c.unsigned_decoded, c.value_count}, c.execution); }
cuda::Status dequantize_u32_f64(Context& c) { return cuda::Dequantizer<double>::unsigned_values({c.raw, c.value_count}, 0.1, {c.unsigned_decoded64, c.value_count}, c.execution); }
cuda::Status pack_signed(Context& c) { return cuda::RuntimePacker<std::int32_t>::enqueue({c.quantized, c.value_count}, {c.packed, c.packed_bytes}, c.bits, c.block_bytes, c.execution); }
cuda::Status pack_raw(Context& c) { return cuda::RuntimePacker<std::uint32_t>::enqueue({c.raw, c.value_count}, {c.raw_packed, c.packed_bytes}, c.bits, c.block_bytes, c.execution); }
cuda::Status unpack(Context& c) { return cuda::RuntimeUnpacker::enqueue({c.raw_packed, c.packed_bytes}, {c.unpacked, c.value_count}, c.bits, c.block_bytes, c.execution); }
cuda::Status compress(Context& c) { return cuda::RuntimePipeline<float>::compress({c.input, c.value_count}, 1.0F, {c.packed, c.packed_bytes}, {c.workspace, c.workspace_size}, c.bits, c.block_bytes, c.codec_block_count, c.execution); }
cuda::Status decompress(Context& c) { return cuda::RuntimePipeline<float>::decompress({c.packed, c.packed_bytes}, 0.25F, {c.pipeline_output, c.value_count}, {c.workspace, c.workspace_size}, c.bits, c.block_bytes, c.codec_block_count, true, c.execution); }
cuda::Status compress_f64(Context& c) { return cuda::RuntimePipeline<double>::compress({c.input64, c.value_count}, 1.0, {c.packed, c.packed_bytes}, {c.workspace, c.workspace_size}, c.bits, c.block_bytes, c.codec_block_count, c.execution); }
cuda::Status decompress_f64(Context& c) { return cuda::RuntimePipeline<double>::decompress({c.packed, c.packed_bytes}, 0.25, {c.pipeline_output64, c.value_count}, {c.workspace, c.workspace_size}, c.bits, c.block_bytes, c.codec_block_count, true, c.execution); }
cuda::Status compress_fused(Context& c) { return cuda::RuntimePipeline<float>::compress_fused({c.input, c.value_count}, 1.0F, {c.packed, c.packed_bytes}, c.bits, c.block_bytes, c.codec_block_count, c.execution); }
cuda::Status decompress_fused(Context& c) { return cuda::RuntimePipeline<float>::decompress_fused({c.packed, c.packed_bytes}, 0.25F, {c.pipeline_output, c.value_count}, c.bits, c.block_bytes, c.codec_block_count, true, c.execution); }
cuda::Status decompress_fused_unsigned(Context& c) { return cuda::RuntimePipeline<float>::decompress_fused({c.packed, c.packed_bytes}, 0.25F, {c.pipeline_output, c.value_count}, c.bits, c.block_bytes, c.codec_block_count, false, c.execution); }
cuda::Status compress_fused_f64(Context& c) { return cuda::RuntimePipeline<double>::compress_fused({c.input64, c.value_count}, 1.0, {c.packed, c.packed_bytes}, c.bits, c.block_bytes, c.codec_block_count, c.execution); }
cuda::Status decompress_fused_f64(Context& c) { return cuda::RuntimePipeline<double>::decompress_fused({c.packed, c.packed_bytes}, 0.25, {c.pipeline_output64, c.value_count}, c.bits, c.block_bytes, c.codec_block_count, true, c.execution); }
cuda::Status decompress_fused_unsigned_f64(Context& c) { return cuda::RuntimePipeline<double>::decompress_fused({c.packed, c.packed_bytes}, 0.25, {c.pipeline_output64, c.value_count}, c.bits, c.block_bytes, c.codec_block_count, false, c.execution); }

void register_device(std::size_t& registered, const std::shared_ptr<Context>& context,
                     const char* name, const Operation operation, const std::size_t items, const std::size_t bytes,
                     const unsigned kernel_launches = 1, const std::size_t global_workspace_bytes = 0) {
    auto* benchmark_case = benchmark::RegisterBenchmark(name, [context, operation, items, bytes,
                                                                 kernel_launches, global_workspace_bytes](benchmark::State& state) {
        run_device_timing(state, context, operation, items, bytes, kernel_launches, global_workspace_bytes);
    });
    benchmark_case->UseManualTime()->Unit(benchmark::kNanosecond);
    ++registered;
}

void register_submission(std::size_t& registered, const std::shared_ptr<Context>& context,
                         const char* name, const Operation operation) {
    auto* benchmark_case = benchmark::RegisterBenchmark(name, [context, operation](benchmark::State& state) {
        run_submission_timing(state, context, operation);
    });
    benchmark_case->UseManualTime()->Unit(benchmark::kNanosecond);
    ++registered;
}

void register_completed(std::size_t& registered, const std::shared_ptr<Context>& context,
                        const char* name, const Operation operation) {
    auto* benchmark_case = benchmark::RegisterBenchmark(name, [context, operation](benchmark::State& state) {
        run_completed_timing(state, context, operation);
    });
    benchmark_case->UseManualTime()->Unit(benchmark::kNanosecond);
    ++registered;
}

void register_transfer(std::size_t& registered, const std::shared_ptr<Context>& context, const char* name) {
    auto* benchmark_case = benchmark::RegisterBenchmark(name, [context](benchmark::State& state) {
        run_transfer_timing(state, context);
    });
    benchmark_case->UseManualTime()->Unit(benchmark::kNanosecond);
    ++registered;
}
}  // namespace

std::size_t register_cuda_benchmarks() {
    int device_count = 0;
    cuda::DeviceProperties properties{};
    int driver_version = 0;
    int runtime_version = 0;
    std::size_t free_device_memory = 0;
    std::size_t total_device_memory = 0;
    if (!cuda::device_count(device_count) || device_count == 0 || cudaSetDevice(0) != cudaSuccess ||
        !cuda::device_properties(0, properties) || cudaDriverGetVersion(&driver_version) != cudaSuccess ||
        cudaRuntimeGetVersion(&runtime_version) != cudaSuccess ||
        cudaMemGetInfo(&free_device_memory, &total_device_memory) != cudaSuccess) {
        std::fprintf(stderr, "PERNIX CUDA benchmarks unavailable: device metadata query failed\n");
        return 0;
    }
    benchmark::AddCustomContext("cuda_device", properties.name);
    benchmark::AddCustomContext("cuda_device_ordinal", "0");
    benchmark::AddCustomContext("cuda_compute_capability",
                                std::to_string(properties.major) + "." + std::to_string(properties.minor));
    benchmark::AddCustomContext("cuda_driver_version", std::to_string(driver_version));
    benchmark::AddCustomContext("cuda_runtime_version", std::to_string(runtime_version));
    benchmark::AddCustomContext("cuda_minimum_compiled_capability", std::to_string(cuda::minimum_compute_capability()));
    benchmark::AddCustomContext("cuda_free_memory_at_registration", std::to_string(free_device_memory));
    benchmark::AddCustomContext("cuda_total_memory", std::to_string(total_device_memory));

    std::size_t registered = 0;
    const auto register_context = [&registered](const std::shared_ptr<Context>& context) {
        const auto suffix = std::string("bits:") + std::to_string(context->bits) + "/block:" +
                            std::to_string(context->block_bytes);
        const auto workload_suffix = context->codec_block_count == codec_blocks
            ? suffix : suffix + "/codecs:" + std::to_string(context->codec_block_count);
        const auto named = [&workload_suffix](const char* prefix) { return std::string(prefix) + workload_suffix; };
        const auto values = context->value_count;
        const auto packed = context->packed_bytes;
        register_device(registered, context, named("cuda/device-only/quantize/f32/").c_str(), quantize,
                        values, values * (sizeof(float) + sizeof(std::int32_t)));
        register_device(registered, context, named("cuda/device-only/dequantize/signed/f32/").c_str(), dequantize,
                        values, values * (sizeof(std::int32_t) + sizeof(float)));
        register_device(registered, context, named("cuda/device-only/quantize/f64/").c_str(), quantize_f64,
                        values, values * (sizeof(double) + sizeof(std::int32_t)));
        register_device(registered, context, named("cuda/device-only/dequantize/signed/f64/").c_str(), dequantize_f64,
                        values, values * (sizeof(std::int32_t) + sizeof(double)));
        register_device(registered, context, named("cuda/device-only/dequantize/unsigned/f32/").c_str(), dequantize_u32_f32,
                        values, values * (sizeof(std::uint32_t) + sizeof(float)));
        register_device(registered, context, named("cuda/device-only/dequantize/unsigned/f64/").c_str(), dequantize_u32_f64,
                        values, values * (sizeof(std::uint32_t) + sizeof(double)));
        register_device(registered, context, named("cuda/device-only/pack/signed/").c_str(), pack_signed,
                        values, values * sizeof(std::int32_t) + packed);
        register_device(registered, context, named("cuda/device-only/pack/raw/").c_str(), pack_raw,
                        values, values * sizeof(std::uint32_t) + packed);
        register_device(registered, context, named("cuda/device-only/unpack/raw/").c_str(), unpack,
                        values, packed + values * sizeof(std::uint32_t));
        register_device(registered, context, named("cuda/device-only/staged-compress/f32/").c_str(), compress,
                        values, values * (sizeof(float) + sizeof(std::int32_t)) + packed,
                        2, values * sizeof(std::int32_t));
        register_device(registered, context, named("cuda/device-only/staged-decompress/signed/f32/").c_str(), decompress,
                        values, packed + values * (sizeof(std::uint32_t) + sizeof(float)),
                        2, values * sizeof(std::uint32_t));
        register_device(registered, context, named("cuda/device-only/staged-compress/f64/").c_str(), compress_f64,
                        values, values * (sizeof(double) + sizeof(std::int32_t)) + packed,
                        2, values * sizeof(std::int32_t));
        register_device(registered, context, named("cuda/device-only/staged-decompress/signed/f64/").c_str(), decompress_f64,
                        values, packed + values * (sizeof(std::uint32_t) + sizeof(double)),
                        2, values * sizeof(std::uint32_t));
        register_device(registered, context, named("cuda/device-only/fused-compress/f32/").c_str(), compress_fused,
                        values, values * sizeof(float) + packed, 1, 0);
        register_device(registered, context, named("cuda/device-only/fused-decompress/signed/f32/").c_str(), decompress_fused,
                        values, packed + values * sizeof(float), 1, 0);
        register_device(registered, context, named("cuda/device-only/fused-decompress/unsigned/f32/").c_str(), decompress_fused_unsigned,
                        values, packed + values * sizeof(float), 1, 0);
        register_device(registered, context, named("cuda/device-only/fused-compress/f64/").c_str(), compress_fused_f64,
                        values, values * sizeof(double) + packed, 1, 0);
        register_device(registered, context, named("cuda/device-only/fused-decompress/signed/f64/").c_str(), decompress_fused_f64,
                        values, packed + values * sizeof(double), 1, 0);
        register_device(registered, context, named("cuda/device-only/fused-decompress/unsigned/f64/").c_str(), decompress_fused_unsigned_f64,
                        values, packed + values * sizeof(double), 1, 0);
        register_submission(registered, context, named("cuda/host-submit/quantize/f32/").c_str(), quantize);
        register_completed(registered, context, named("cuda/completed-operation/staged-compress/f32/").c_str(), compress);
        register_transfer(registered, context, named("cuda/transfer-inclusive/staged-compress/f32/pageable/").c_str());
    };

    for (unsigned bits = 1; bits <= 32; ++bits) {
        auto context = std::make_shared<Context>();
        if (!context->initialize(bits, 64)) {
            std::fprintf(stderr, "PERNIX CUDA benchmark preflight unavailable at width %u, block size 64\n", bits);
            continue;
        }
        register_context(context);
    }
    for (const unsigned block_bytes : {128U, 256U, 512U, 1024U}) {
        auto context = std::make_shared<Context>();
        if (!context->initialize(12, block_bytes)) {
            std::fprintf(stderr, "PERNIX CUDA benchmark preflight unavailable at width 12, block size %u\n", block_bytes);
            continue;
        }
        register_context(context);
    }
    for (const auto& [block_bytes, blocks] : {std::pair{64U, std::size_t{1}},
                                              std::pair{1024U, std::size_t{8192}}}) {
        auto context = std::make_shared<Context>();
        if (!context->initialize(12, block_bytes, blocks)) {
            std::fprintf(stderr, "PERNIX CUDA benchmarks unavailable at width 12, block size %u, %zu codec blocks\n",
                         block_bytes, blocks);
            continue;
        }
        register_context(context);
    }
    if (registered == 0)
        std::fprintf(stderr, "PERNIX CUDA benchmarks unavailable: device discovery or correctness preflight failed\n");
    return registered;
}
}  // namespace pernix::benchmarks
