#include <pernix/cuda/cuda.hpp>
#include <pernix/cuda/host_pipeline.hpp>
#include <pernix/execution_domain.hpp>
#include <pernix/pipeline.hpp>

#include <benchmark/benchmark.h>
#include <validation/datasets.hpp>
#include <validation/oracle.hpp>

#include "common/config.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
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
    int device_ordinal{};
    bool single_codec_block{};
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
    std::vector<double> host_input64;
    std::vector<std::uint8_t> host_transfer_output;
    std::vector<float> host_transfer_decoded;
    std::vector<double> host_transfer_decoded64;
    std::vector<std::uint8_t> expected_compressed;
    cuda::PinnedHostBuffer<float> pinned_input;
    cuda::PinnedHostBuffer<float> pinned_output;
    cuda::PinnedHostBuffer<std::uint8_t> pinned_compressed;
    std::unique_ptr<cuda::HostPipelineContext<float>> host_pipeline_one_stream;
    std::unique_ptr<cuda::HostPipelineContext<float>> host_pipeline_two_streams;
    std::unique_ptr<cuda::HostPipelineContext<double>> host_pipeline64_one_stream;
    std::unique_ptr<cuda::HostPipelineContext<double>> host_pipeline64_two_streams;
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
                    const std::size_t requested_codec_block_count = codec_blocks, const int requested_device = 0,
                    const std::uint64_t seed = 0x5045524e4958ULL,
                    const validation::Distribution distribution = validation::Distribution::Uniform,
                    const bool requested_single_codec_block = false) {
        if (requested_bits == 0 || requested_bits > 32 ||
            (requested_block_bytes != 64 && requested_block_bytes != 128 && requested_block_bytes != 256 &&
             requested_block_bytes != 512 && requested_block_bytes != 1024) || requested_codec_block_count == 0) return false;
        bits = requested_bits;
        block_bytes = requested_block_bytes;
        codec_block_count = requested_codec_block_count;
        device_ordinal = requested_device;
        single_codec_block = requested_single_codec_block;
        values_per_block = static_cast<std::size_t>(block_bytes) * 8U / bits;
        if (codec_block_count > static_cast<std::size_t>(-1) / values_per_block ||
            codec_block_count > static_cast<std::size_t>(-1) / block_bytes) return false;
        value_count = codec_block_count * values_per_block;
        packed_bytes = codec_block_count * block_bytes;
        int count = 0;
        if (!cuda::device_count(count) || requested_device < 0 || requested_device >= count) return false;
        if (cudaSetDevice(requested_device) != cudaSuccess || cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess ||
            !cuda::current_execution(execution, stream))
            return false;
        cuda::DeviceProperties properties{};
        if (!cuda::device_properties(requested_device, properties)) return false;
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
        host_input64.resize(value_count);
        host_transfer_output.resize(packed_bytes);
        host_transfer_decoded.resize(value_count);
        host_transfer_decoded64.resize(value_count);
        std::vector<std::uint32_t> host_raw(value_count);
        if (!validation::fill_float_dataset<float>(host_input, bits, seed, distribution)) return false;
        if (!validation::fill_float_dataset<double>(host_input64, bits, seed, distribution)) return false;
        if (!validation::fill_raw_dataset(host_raw, bits, seed ^ 0x52415744415441ULL, distribution)) return false;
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
        this->expected_compressed = expected_compressed;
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

struct TransferCase {
    std::size_t bytes{};
    int device_ordinal{};
    cuda::OwnedStream owned_stream;
    cuda::Execution execution{};
    cudaEvent_t start{};
    cudaEvent_t stop{};
    cuda::DeviceBuffer<std::byte> device_source;
    cuda::DeviceBuffer<std::byte> device_destination;
    cuda::PinnedHostBuffer<std::byte> pinned_source;
    cuda::PinnedHostBuffer<std::byte> pinned_destination;
    std::vector<std::byte> pageable_source;
    std::vector<std::byte> pageable_destination;
    int capability{};

    ~TransferCase() {
        static_cast<void>(owned_stream.synchronize());
        if (start != nullptr) static_cast<void>(cudaEventDestroy(start));
        if (stop != nullptr) static_cast<void>(cudaEventDestroy(stop));
    }

    bool initialize(const std::size_t requested_bytes, const int requested_device) {
        if (requested_bytes == 0) return false;
        bytes = requested_bytes;
        device_ordinal = requested_device;
        int count = 0;
        cuda::DeviceProperties properties{};
        if (!cuda::device_count(count) || requested_device < 0 || requested_device >= count ||
            !cuda::device_properties(requested_device, properties)) return false;
        capability = properties.major * 10 + properties.minor;
        if (!owned_stream.create(requested_device) || !cuda::current_execution(execution, owned_stream.get()) ||
            cudaEventCreate(&start) != cudaSuccess || cudaEventCreate(&stop) != cudaSuccess ||
            !device_source.reserve(requested_device, bytes) || !device_destination.reserve(requested_device, bytes) ||
            !pinned_source.reserve(bytes) || !pinned_destination.reserve(bytes)) return false;

        pageable_source.resize(bytes);
        pageable_destination.resize(bytes);
        for (std::size_t index = 0; index < bytes; ++index)
            pageable_source[index] = static_cast<std::byte>((index * 131U + 17U) & 0xffU);
        std::memcpy(pinned_source.data(), pageable_source.data(), bytes);

        auto status = cuda::copy_to_device_async(device_source.span(),
            cuda::PinnedHostSpan<const std::byte>{pinned_source.data(), bytes}, execution);
        if (!status || !owned_stream.synchronize()) return false;
        status = cuda::copy_to_host_async(pinned_destination.span(),
            cuda::DeviceSpan<const std::byte>{device_source.data(), bytes}, execution);
        if (!status || !owned_stream.synchronize() ||
            std::memcmp(pageable_source.data(), pinned_destination.data(), bytes) != 0) return false;

        status = cuda::copy_to_device(device_destination.span(),
            cuda::HostSpan<const std::byte>{pageable_source.data(), bytes}, execution);
        if (!status) return false;
        status = cuda::copy_to_host(cuda::HostSpan<std::byte>{pageable_destination.data(), bytes},
            cuda::DeviceSpan<const std::byte>{device_destination.data(), bytes}, execution);
        if (!status || pageable_destination != pageable_source) return false;
        status = cuda::copy_device_to_device_async(device_destination.span(),
            cuda::DeviceSpan<const std::byte>{device_source.data(), bytes}, execution);
        if (!status || !owned_stream.synchronize()) return false;
        status = cuda::copy_to_host(cuda::HostSpan<std::byte>{pageable_destination.data(), bytes},
            cuda::DeviceSpan<const std::byte>{device_destination.data(), bytes}, execution);
        return status.ok() && pageable_destination == pageable_source;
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

template <typename FloatT>
void run_host_pipeline_timing(benchmark::State& state, const std::shared_ptr<Context>& context,
                              cuda::HostPipelineContext<FloatT>& pipeline,
                              const std::vector<FloatT>& input) {
    for (auto _ : state) {
        (void)_;
        const auto before = std::chrono::steady_clock::now();
        const auto status = pipeline.compress(
            {input.data(), input.size()},
            {context->host_transfer_output.data(), context->host_transfer_output.size()},
            context->codec_block_count, FloatT{1});
        const auto after = std::chrono::steady_clock::now();
        if (!status) {
            state.SkipWithError(status.message());
            break;
        }
        state.SetIterationTime(std::chrono::duration<double>(after - before).count());
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(context->value_count));
    state.SetBytesProcessed(state.iterations() * static_cast<std::int64_t>(
        context->value_count * sizeof(FloatT) + context->packed_bytes));
    state.counters["gpu_cc"] = context->capability;
    state.counters["codec_block_bytes"] = context->block_bytes;
    state.counters["codec_blocks"] = context->codec_block_count;
    state.counters["streams"] = pipeline.info().stream_count;
    state.counters["max_blocks_per_chunk"] = pipeline.info().max_codec_blocks_per_chunk;
    state.counters["chunks"] = context->codec_block_count / pipeline.info().max_codec_blocks_per_chunk +
        (context->codec_block_count % pipeline.info().max_codec_blocks_per_chunk != 0 ? 1 : 0);
    state.counters["device_bytes"] = pipeline.info().total_device_bytes;
    state.counters["pinned_bytes"] = pipeline.info().total_pinned_bytes;
    state.counters["device_bytes_per_slot"] = pipeline.info().device_bytes_per_slot;
    state.counters["pinned_bytes_per_slot"] = pipeline.info().pinned_bytes_per_slot;
    state.counters["async_engine_count"] = pipeline.info().async_engine_count;
    state.counters["concurrent_kernels"] = pipeline.info().concurrent_kernels ? 1 : 0;
    state.counters["kernels_per_chunk"] = pipeline.info().strategy == cuda::PipelineStrategy::Fused ? 1 : 2;
}

template <typename FloatT>
void run_host_pipeline_decompress_timing(benchmark::State& state, const std::shared_ptr<Context>& context,
                                         cuda::HostPipelineContext<FloatT>& pipeline,
                                         std::vector<FloatT>& output) {
    const FloatT scale = FloatT{1} / static_cast<FloatT>(validation::signed_maximum(context->bits));
    for (auto _ : state) {
        (void)_;
        const auto before = std::chrono::steady_clock::now();
        const auto status = pipeline.decompress(
            {context->expected_compressed.data(), context->expected_compressed.size()},
            {output.data(), output.size()},
            context->codec_block_count, scale, true);
        const auto after = std::chrono::steady_clock::now();
        if (!status) {
            state.SkipWithError(status.message());
            break;
        }
        state.SetIterationTime(std::chrono::duration<double>(after - before).count());
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(context->value_count));
    state.SetBytesProcessed(state.iterations() * static_cast<std::int64_t>(context->packed_bytes +
                                                                          context->value_count * sizeof(FloatT)));
    state.counters["gpu_cc"] = context->capability;
    state.counters["codec_block_bytes"] = context->block_bytes;
    state.counters["codec_blocks"] = context->codec_block_count;
    state.counters["streams"] = pipeline.info().stream_count;
    state.counters["max_blocks_per_chunk"] = pipeline.info().max_codec_blocks_per_chunk;
    state.counters["chunks"] = context->codec_block_count / pipeline.info().max_codec_blocks_per_chunk +
        (context->codec_block_count % pipeline.info().max_codec_blocks_per_chunk != 0 ? 1 : 0);
    state.counters["device_bytes"] = pipeline.info().total_device_bytes;
    state.counters["pinned_bytes"] = pipeline.info().total_pinned_bytes;
    state.counters["device_bytes_per_slot"] = pipeline.info().device_bytes_per_slot;
    state.counters["pinned_bytes_per_slot"] = pipeline.info().pinned_bytes_per_slot;
    state.counters["async_engine_count"] = pipeline.info().async_engine_count;
    state.counters["concurrent_kernels"] = pipeline.info().concurrent_kernels ? 1 : 0;
    state.counters["kernels_per_chunk"] = pipeline.info().strategy == cuda::PipelineStrategy::Fused ? 1 : 2;
}

void run_pinned_host_pipeline_timing(benchmark::State& state, const std::shared_ptr<Context>& context,
                                     cuda::HostPipelineContext<float>& pipeline, const bool compressing) {
    const float scale = 1.0F / static_cast<float>(validation::signed_maximum(context->bits));
    for (auto _ : state) {
        (void)_;
        const auto before = std::chrono::steady_clock::now();
        auto status = compressing
            ? pipeline.enqueue_compress(
                  cuda::PinnedHostSpan<const float>{context->pinned_input.data(), context->value_count},
                  context->pinned_compressed.span(), context->codec_block_count, 1.0F)
            : pipeline.enqueue_decompress(
                  cuda::PinnedHostSpan<const std::uint8_t>{context->pinned_compressed.data(), context->packed_bytes},
                  context->pinned_output.span(), context->codec_block_count, scale, true);
        if (status) status = pipeline.wait();
        const auto after = std::chrono::steady_clock::now();
        if (!status) {
            state.SkipWithError(status.message());
            break;
        }
        state.SetIterationTime(std::chrono::duration<double>(after - before).count());
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(context->value_count));
    state.SetBytesProcessed(state.iterations() * static_cast<std::int64_t>(context->value_count * sizeof(float) +
                                                                          context->packed_bytes));
    state.counters["gpu_cc"] = context->capability;
    state.counters["codec_block_bytes"] = context->block_bytes;
    state.counters["codec_blocks"] = context->codec_block_count;
    state.counters["chunks"] = context->codec_block_count / pipeline.info().max_codec_blocks_per_chunk +
        (context->codec_block_count % pipeline.info().max_codec_blocks_per_chunk != 0 ? 1 : 0);
    state.counters["host_staging_copies"] = 0;
}

template <typename FloatT>
void run_cpu_host_pipeline_timing(benchmark::State& state, const std::shared_ptr<Context>& context,
                                  const pernix::RuntimePipelineDispatcher& dispatcher, const bool compressing,
                                  const std::vector<FloatT>& input, std::vector<FloatT>& output) {
    const FloatT scale = FloatT{1} / static_cast<FloatT>(validation::signed_maximum(context->bits));
    for (auto _ : state) {
        (void)_;
        pernix_status status = PERNIX_STATUS_OK;
        const auto before = std::chrono::steady_clock::now();
        if (compressing) {
            status = dispatcher.compress_blocks<FloatT>(
                input, FloatT{1}, context->host_transfer_output, context->codec_block_count);
        } else {
            status = dispatcher.decompress_blocks<FloatT>(
                context->expected_compressed, scale, output,
                context->codec_block_count, true);
        }
        const auto after = std::chrono::steady_clock::now();
        if (status != PERNIX_STATUS_OK) {
            state.SkipWithError("matched CPU host pipeline failed");
            break;
        }
        state.SetIterationTime(std::chrono::duration<double>(after - before).count());
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(context->value_count));
    state.SetBytesProcessed(state.iterations() * static_cast<std::int64_t>(context->value_count * sizeof(FloatT) +
                                                                          context->packed_bytes));
    state.counters["codec_block_bytes"] = context->block_bytes;
    state.counters["codec_blocks"] = context->codec_block_count;
    state.counters["execution_workers"] = 1;
    state.SetLabel(std::string(dispatcher.implementation_name()));
}

cuda::HostPipelineConfig make_host_pipeline_config(const Context& context, const unsigned streams) {
    cuda::HostPipelineConfig config{};
    config.device_ordinal = context.device_ordinal;
    config.bit_width = context.bits;
    config.block_bytes = context.block_bytes;
    config.strategy = cuda::PipelineStrategy::Fused;
    config.target_chunk_uncompressed_bytes = context.block_bytes == 1024 ? 4U * 1024U * 1024U : 16U * 1024U;
    config.device_memory_budget_bytes = 64U * 1024U * 1024U;
    config.pinned_memory_budget_bytes = 64U * 1024U * 1024U;
    config.device_memory_reserve_bytes = 256U * 1024U * 1024U;
    config.stream_count = streams;
    return config;
}

void run_cold_host_pipeline_timing(benchmark::State& state, const std::shared_ptr<Context>& context) {
    for (auto _ : state) {
        (void)_;
        cuda::HostPipelineContext<float> pipeline;
        const auto before = std::chrono::steady_clock::now();
        auto status = pipeline.create(make_host_pipeline_config(*context, 1));
        if (status) status = pipeline.compress(
            {context->host_input.data(), context->host_input.size()},
            {context->host_transfer_output.data(), context->host_transfer_output.size()},
            context->codec_block_count, 1.0F);
        if (status) status = pipeline.reset();
        const auto after = std::chrono::steady_clock::now();
        if (!status) {
            state.SkipWithError(status.message());
            break;
        }
        state.SetIterationTime(std::chrono::duration<double>(after - before).count());
        if (context->host_transfer_output != context->expected_compressed) {
            state.SkipWithError("cold host-facing CUDA result differs from the CPU oracle");
            break;
        }
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(context->value_count));
    state.counters["gpu_cc"] = context->capability;
    state.counters["codec_block_bytes"] = context->block_bytes;
    state.counters["codec_blocks"] = context->codec_block_count;
    state.counters["resource_allocations_per_operation"] = 1;
}

enum class TransferCopyKind { PageableH2D, PageableD2H, PinnedH2D, PinnedD2H, DeviceToDevice,
                              HostToPinned, PinnedToHost };

void run_sized_transfer_timing(benchmark::State& state, const std::shared_ptr<TransferCase>& transfer,
                               const TransferCopyKind kind) {
    for (auto _ : state) {
        (void)_;
        cuda::Status status{};
        if (kind == TransferCopyKind::PageableH2D || kind == TransferCopyKind::PageableD2H) {
            const auto before = std::chrono::steady_clock::now();
            if (kind == TransferCopyKind::PageableH2D) {
                status = cuda::copy_to_device(transfer->device_destination.span(),
                    cuda::HostSpan<const std::byte>{transfer->pageable_source.data(), transfer->bytes},
                    transfer->execution);
            } else {
                status = cuda::copy_to_host(
                    cuda::HostSpan<std::byte>{transfer->pageable_destination.data(), transfer->bytes},
                    cuda::DeviceSpan<const std::byte>{transfer->device_source.data(), transfer->bytes},
                    transfer->execution);
            }
            const auto after = std::chrono::steady_clock::now();
            if (!status) {
                state.SkipWithError(status.message());
                break;
            }
            state.SetIterationTime(std::chrono::duration<double>(after - before).count());
        } else if (kind == TransferCopyKind::HostToPinned || kind == TransferCopyKind::PinnedToHost) {
            const auto before = std::chrono::steady_clock::now();
            if (kind == TransferCopyKind::HostToPinned)
                std::memcpy(transfer->pinned_source.data(), transfer->pageable_source.data(), transfer->bytes);
            else
                std::memcpy(transfer->pageable_destination.data(), transfer->pinned_source.data(), transfer->bytes);
            const auto after = std::chrono::steady_clock::now();
            benchmark::DoNotOptimize(transfer->pageable_destination.data());
            state.SetIterationTime(std::chrono::duration<double>(after - before).count());
        } else {
            if (cudaEventRecord(transfer->start, transfer->execution.stream()) != cudaSuccess) {
                state.SkipWithError("failed to record transfer start event");
                break;
            }
            if (kind == TransferCopyKind::PinnedH2D) {
                status = cuda::copy_to_device_async(transfer->device_destination.span(),
                    cuda::PinnedHostSpan<const std::byte>{transfer->pinned_source.data(), transfer->bytes},
                    transfer->execution);
            } else if (kind == TransferCopyKind::PinnedD2H) {
                status = cuda::copy_to_host_async(transfer->pinned_destination.span(),
                    cuda::DeviceSpan<const std::byte>{transfer->device_source.data(), transfer->bytes},
                    transfer->execution);
            } else {
                status = cuda::copy_device_to_device_async(transfer->device_destination.span(),
                    cuda::DeviceSpan<const std::byte>{transfer->device_source.data(), transfer->bytes},
                    transfer->execution);
            }
            if (!status || cudaEventRecord(transfer->stop, transfer->execution.stream()) != cudaSuccess ||
                cudaEventSynchronize(transfer->stop) != cudaSuccess) {
                state.SkipWithError(status ? "transfer event completion failed" : status.message());
                break;
            }
            float elapsed_ms = 0.0F;
            if (cudaEventElapsedTime(&elapsed_ms, transfer->start, transfer->stop) != cudaSuccess) {
                state.SkipWithError("failed to read transfer event time");
                break;
            }
            state.SetIterationTime(static_cast<double>(elapsed_ms) / 1000.0);
        }
    }
    state.SetBytesProcessed(state.iterations() * static_cast<std::int64_t>(transfer->bytes));
    state.counters["transfer_bytes"] = static_cast<double>(transfer->bytes);
    state.counters["gpu_cc"] = transfer->capability;
    state.counters["completed_operation"] =
        kind == TransferCopyKind::PageableH2D || kind == TransferCopyKind::PageableD2H ? 1.0 : 0.0;
}

void register_sized_transfer(std::size_t& registered, const std::shared_ptr<TransferCase>& transfer,
                             std::string name, const TransferCopyKind kind) {
    auto* benchmark_case = benchmark::RegisterBenchmark(name.c_str(), [transfer, kind](benchmark::State& state) {
        run_sized_transfer_timing(state, transfer, kind);
    });
    benchmark_case->UseManualTime()->Unit(benchmark::kNanosecond);
    ++registered;
}

void register_transfer_size_matrix(std::size_t& registered, const int device_ordinal, const Options& options) {
    constexpr std::array<std::size_t, 8> default_sizes{
        4U * 1024U, 32U * 1024U, 256U * 1024U, 1U * 1024U * 1024U,
        4U * 1024U * 1024U, 16U * 1024U * 1024U, 64U * 1024U * 1024U,
        256U * 1024U * 1024U};
    std::vector<std::size_t> sizes;
    if (options.custom_sizes) {
        for (const auto& requested : options.sizes) {
            if (requested.single_block || requested.bytes == 0 ||
                requested.bytes > std::numeric_limits<std::size_t>::max()) continue;
            const auto bytes = static_cast<std::size_t>(requested.bytes);
            if (std::find(sizes.begin(), sizes.end(), bytes) == sizes.end()) sizes.push_back(bytes);
        }
    } else {
        sizes.assign(default_sizes.begin(), default_sizes.end());
    }
    for (const auto bytes : sizes) {
        auto transfer = std::make_shared<TransferCase>();
        if (!transfer->initialize(bytes, device_ordinal)) {
            std::fprintf(stderr, "PERNIX transfer benchmark unavailable for %zu bytes\n", bytes);
            continue;
        }
        const auto suffix = "/bytes:" + std::to_string(bytes);
        register_sized_transfer(registered, transfer,
            "cuda/transfer/pageable/h2d/completed" + suffix, TransferCopyKind::PageableH2D);
        register_sized_transfer(registered, transfer,
            "cuda/transfer/pageable/d2h/completed" + suffix, TransferCopyKind::PageableD2H);
        register_sized_transfer(registered, transfer,
            "cuda/transfer/pinned/h2d/device-only" + suffix, TransferCopyKind::PinnedH2D);
        register_sized_transfer(registered, transfer,
            "cuda/transfer/pinned/d2h/device-only" + suffix, TransferCopyKind::PinnedD2H);
        register_sized_transfer(registered, transfer,
            "cuda/transfer/device-to-device/device-only" + suffix, TransferCopyKind::DeviceToDevice);
        register_sized_transfer(registered, transfer,
            "cuda/staging/host-to-pinned/cpu-copy" + suffix, TransferCopyKind::HostToPinned);
        register_sized_transfer(registered, transfer,
            "cuda/staging/pinned-to-host/cpu-copy" + suffix, TransferCopyKind::PinnedToHost);
    }
}

void run_transfer_copy_timing(benchmark::State& state, const std::shared_ptr<Context>& context,
                              const TransferCopyKind kind) {
    const auto input_bytes = context->value_count * sizeof(float);
    for (auto _ : state) {
        (void)_;
        if (kind == TransferCopyKind::PageableH2D || kind == TransferCopyKind::PageableD2H ||
            kind == TransferCopyKind::HostToPinned ||
            kind == TransferCopyKind::PinnedToHost) {
            const auto before = std::chrono::steady_clock::now();
            cuda::Status status{};
            if (kind == TransferCopyKind::PageableH2D) {
                status = cuda::copy_to_device({context->input, context->value_count},
                    cuda::HostSpan<const float>{context->host_input.data(), context->host_input.size()},
                    context->execution);
            } else if (kind == TransferCopyKind::PageableD2H) {
                status = cuda::copy_to_host({context->host_input.data(), context->host_input.size()},
                    cuda::DeviceSpan<const float>{context->input, context->value_count}, context->execution);
            } else if (kind == TransferCopyKind::HostToPinned) {
                std::memcpy(context->pinned_input.data(), context->host_input.data(), input_bytes);
            } else {
                std::memcpy(context->host_input.data(), context->pinned_output.data(), input_bytes);
            }
            const auto after = std::chrono::steady_clock::now();
            if (!status) {
                state.SkipWithError(status.message());
                break;
            }
            state.SetIterationTime(std::chrono::duration<double>(after - before).count());
        } else {
            if (cudaEventRecord(context->start, context->stream) != cudaSuccess) {
                state.SkipWithError("failed to record transfer start event");
                break;
            }
            cuda::Status status{};
            if (kind == TransferCopyKind::PinnedH2D) {
                status = cuda::copy_to_device_async({context->input, context->value_count},
                    cuda::PinnedHostSpan<const float>{context->pinned_input.data(), context->pinned_input.size()},
                    context->execution);
            } else if (kind == TransferCopyKind::PinnedD2H) {
                status = cuda::copy_to_host_async(context->pinned_output.span(),
                    cuda::DeviceSpan<const float>{context->input, context->value_count}, context->execution);
            } else {
                const auto error = cudaMemcpyAsync(context->decoded, context->input, input_bytes,
                                                   cudaMemcpyDeviceToDevice, context->stream);
                if (error != cudaSuccess) status = {cuda::StatusCode::RuntimeFailure, error};
            }
            if (!status || cudaEventRecord(context->stop, context->stream) != cudaSuccess ||
                cudaEventSynchronize(context->stop) != cudaSuccess) {
                state.SkipWithError(status ? "transfer event completion failed" : status.message());
                break;
            }
            float elapsed_ms = 0.0F;
            if (cudaEventElapsedTime(&elapsed_ms, context->start, context->stop) != cudaSuccess) {
                state.SkipWithError("failed to read transfer event time");
                break;
            }
            state.SetIterationTime(static_cast<double>(elapsed_ms) / 1000.0);
        }
    }
    const std::size_t bytes = input_bytes;
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(context->value_count));
    state.SetBytesProcessed(state.iterations() * static_cast<std::int64_t>(bytes));
    state.counters["gpu_cc"] = context->capability;
    state.counters["transfer_bytes"] = bytes;
    state.counters["codec_blocks"] = context->codec_block_count;
}

void run_allocation_timing(benchmark::State& state, const std::shared_ptr<Context>& context,
                           const bool pinned) {
    for (auto _ : state) {
        (void)_;
        const auto before = std::chrono::steady_clock::now();
        cuda::Status status{};
        if (pinned) {
            cuda::PinnedHostBuffer<std::byte> allocation;
            status = allocation.reserve(context->value_count * sizeof(float));
            if (status) status = allocation.reset();
        } else {
            cuda::DeviceBuffer<std::byte> allocation;
            status = allocation.reserve(context->device_ordinal, context->value_count * sizeof(float));
            if (status) status = allocation.reset();
        }
        const auto after = std::chrono::steady_clock::now();
        if (!status) {
            state.SkipWithError(status.message());
            break;
        }
        state.SetIterationTime(std::chrono::duration<double>(after - before).count());
    }
    state.counters["allocation_bytes"] = context->value_count * sizeof(float);
    state.counters["gpu_cc"] = context->capability;
}

bool prepare_host_pipeline_benchmarks(const std::shared_ptr<Context>& context) {
    const bool small_layout = context->block_bytes == 64 &&
        (context->codec_block_count == codec_blocks || context->codec_block_count == 1);
    const bool large_layout = context->block_bytes == 1024 &&
        (context->codec_block_count == codec_blocks || context->codec_block_count == 8192);
    if (context->bits != 12 || (!small_layout && !large_layout)) return false;
    auto config = make_host_pipeline_config(*context, 1);
    context->host_pipeline_one_stream = std::make_unique<cuda::HostPipelineContext<float>>();
    if (!context->host_pipeline_one_stream->create(config)) return false;
    config.stream_count = 2;
    context->host_pipeline_two_streams = std::make_unique<cuda::HostPipelineContext<float>>();
    if (!context->host_pipeline_two_streams->create(config)) return false;

    if (!context->pinned_input.reserve(context->value_count) ||
        !context->pinned_output.reserve(context->value_count) ||
        !context->pinned_compressed.reserve(context->packed_bytes)) return false;
    std::memcpy(context->pinned_input.data(), context->host_input.data(), context->value_count * sizeof(float));
    std::memcpy(context->pinned_compressed.data(), context->expected_compressed.data(), context->packed_bytes);

    std::vector<std::uint8_t> actual(context->packed_bytes);
    if (!context->host_pipeline_one_stream->compress(
            {context->host_input.data(), context->host_input.size()}, {actual.data(), actual.size()},
            context->codec_block_count, 1.0F) || actual != context->expected_compressed) return false;
    if (!context->host_pipeline_two_streams->compress(
            {context->host_input.data(), context->host_input.size()}, {actual.data(), actual.size()},
            context->codec_block_count, 1.0F) || actual != context->expected_compressed) return false;
    if (context->block_bytes == 64 && context->codec_block_count == codec_blocks) {
        const auto status = cuda::copy_to_device_async(
            {context->input, context->value_count},
            cuda::PinnedHostSpan<const float>{context->pinned_input.data(), context->pinned_input.size()},
            context->execution);
        if (!status || !cuda::synchronize(context->execution)) return false;
        if (!cuda::copy_to_host_async(context->pinned_output.span(),
                cuda::DeviceSpan<const float>{context->input, context->value_count}, context->execution) ||
            !cuda::synchronize(context->execution)) return false;
        if (!std::equal(context->host_input.begin(), context->host_input.end(), context->pinned_output.data())) return false;
    }
    if (!context->host_pipeline_one_stream->enqueue_compress(
            context->pinned_input.span(), context->pinned_compressed.span(), context->codec_block_count, 1.0F) ||
        !context->host_pipeline_one_stream->wait() ||
        !std::equal(context->expected_compressed.begin(), context->expected_compressed.end(),
                    context->pinned_compressed.data())) return false;
    if (!context->host_pipeline_one_stream->enqueue_decompress(
            cuda::PinnedHostSpan<const std::uint8_t>{context->pinned_compressed.data(), context->packed_bytes},
            context->pinned_output.span(), context->codec_block_count,
            1.0F / static_cast<float>(validation::signed_maximum(context->bits)), true) ||
        !context->host_pipeline_one_stream->wait()) return false;
    std::vector<float> expected_output(context->value_count);
    if (!validation::dequantize_oracle<float>(context->expected_compressed, context->bits, context->block_bytes,
            context->codec_block_count, 1.0F / static_cast<float>(validation::signed_maximum(context->bits)),
            true, expected_output) ||
        !std::equal(expected_output.begin(), expected_output.end(), context->pinned_output.data())) return false;
    if (!context->host_pipeline_one_stream->decompress(
            {context->expected_compressed.data(), context->expected_compressed.size()},
            {context->host_transfer_decoded.data(), context->host_transfer_decoded.size()},
            context->codec_block_count, 1.0F / static_cast<float>(validation::signed_maximum(context->bits)), true) ||
        context->host_transfer_decoded != expected_output ||
        !context->host_pipeline_two_streams->decompress(
            {context->expected_compressed.data(), context->expected_compressed.size()},
            {context->host_transfer_decoded.data(), context->host_transfer_decoded.size()},
            context->codec_block_count, 1.0F / static_cast<float>(validation::signed_maximum(context->bits)), true) ||
        context->host_transfer_decoded != expected_output) return false;
    return true;
}

bool prepare_host_pipeline64_benchmarks(const std::shared_ptr<Context>& context) {
    if (context->bits != 12 ||
        !((context->block_bytes == 64 &&
           (context->codec_block_count == codec_blocks || context->codec_block_count == 1)) ||
          (context->block_bytes == 1024 &&
           (context->codec_block_count == codec_blocks || context->codec_block_count == 8192)))) return false;
    auto config = make_host_pipeline_config(*context, 1);
    context->host_pipeline64_one_stream = std::make_unique<cuda::HostPipelineContext<double>>();
    if (!context->host_pipeline64_one_stream->create(config)) return false;
    config.stream_count = 2;
    context->host_pipeline64_two_streams = std::make_unique<cuda::HostPipelineContext<double>>();
    if (!context->host_pipeline64_two_streams->create(config)) return false;

    std::vector<std::uint8_t> actual(context->packed_bytes);
    if (!context->host_pipeline64_one_stream->compress(
            {context->host_input64.data(), context->host_input64.size()}, {actual.data(), actual.size()},
            context->codec_block_count, 1.0) || actual != context->expected_compressed) return false;
    if (!context->host_pipeline64_two_streams->compress(
            {context->host_input64.data(), context->host_input64.size()}, {actual.data(), actual.size()},
            context->codec_block_count, 1.0) || actual != context->expected_compressed) return false;

    const double scale = 1.0 / static_cast<double>(validation::signed_maximum(context->bits));
    std::vector<double> expected(context->value_count);
    if (!validation::dequantize_oracle<double>(context->expected_compressed, context->bits, context->block_bytes,
            context->codec_block_count, scale, true, expected) ||
        !context->host_pipeline64_one_stream->decompress(
            {context->expected_compressed.data(), context->expected_compressed.size()},
            {context->host_transfer_decoded64.data(), context->host_transfer_decoded64.size()},
            context->codec_block_count, scale, true) || context->host_transfer_decoded64 != expected ||
        !context->host_pipeline64_two_streams->decompress(
            {context->expected_compressed.data(), context->expected_compressed.size()},
            {context->host_transfer_decoded64.data(), context->host_transfer_decoded64.size()},
            context->codec_block_count, scale, true) || context->host_transfer_decoded64 != expected) return false;
    return true;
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

template <typename FloatT>
void register_host_pipeline(std::size_t& registered, const std::shared_ptr<Context>& context,
                            const char* name, cuda::HostPipelineContext<FloatT>& pipeline,
                            const std::vector<FloatT>& input) {
    auto* benchmark_case = benchmark::RegisterBenchmark(name, [context, &pipeline, &input](benchmark::State& state) {
        run_host_pipeline_timing(state, context, pipeline, input);
    });
    benchmark_case->UseManualTime()->Unit(benchmark::kNanosecond);
    ++registered;
}

template <typename FloatT>
void register_host_pipeline_decompress(std::size_t& registered, const std::shared_ptr<Context>& context,
                                       const char* name, cuda::HostPipelineContext<FloatT>& pipeline,
                                       std::vector<FloatT>& output) {
    auto* benchmark_case = benchmark::RegisterBenchmark(name, [context, &pipeline, &output](benchmark::State& state) {
        run_host_pipeline_decompress_timing(state, context, pipeline, output);
    });
    benchmark_case->UseManualTime()->Unit(benchmark::kNanosecond);
    ++registered;
}

void register_pinned_host_pipeline(std::size_t& registered, const std::shared_ptr<Context>& context,
                                   const char* name, cuda::HostPipelineContext<float>& pipeline,
                                   const bool compressing) {
    auto* benchmark_case = benchmark::RegisterBenchmark(name, [context, &pipeline, compressing](benchmark::State& state) {
        run_pinned_host_pipeline_timing(state, context, pipeline, compressing);
    });
    benchmark_case->UseManualTime()->Unit(benchmark::kNanosecond);
    ++registered;
}

template <typename FloatT>
void register_cpu_host_pipeline(std::size_t& registered, const std::shared_ptr<Context>& context,
                                const char* name, const pernix::RuntimePipelineDispatcher dispatcher,
                                const bool compressing, const std::vector<FloatT>& input,
                                std::vector<FloatT>& output) {
    auto* benchmark_case = benchmark::RegisterBenchmark(
        name, [context, dispatcher, compressing, &input, &output](benchmark::State& state) {
        run_cpu_host_pipeline_timing(state, context, dispatcher, compressing, input, output);
    });
    benchmark_case->UseManualTime()->Unit(benchmark::kNanosecond);
    ++registered;
}

void register_cold_host_pipeline(std::size_t& registered, const std::shared_ptr<Context>& context,
                                 const char* name) {
    auto* benchmark_case = benchmark::RegisterBenchmark(name, [context](benchmark::State& state) {
        run_cold_host_pipeline_timing(state, context);
    });
    benchmark_case->UseManualTime()->Unit(benchmark::kNanosecond);
    ++registered;
}

void register_transfer_copy(std::size_t& registered, const std::shared_ptr<Context>& context,
                            const char* name, const TransferCopyKind kind) {
    auto* benchmark_case = benchmark::RegisterBenchmark(name, [context, kind](benchmark::State& state) {
        run_transfer_copy_timing(state, context, kind);
    });
    benchmark_case->UseManualTime()->Unit(benchmark::kNanosecond);
    ++registered;
}

void register_allocation(std::size_t& registered, const std::shared_ptr<Context>& context,
                         const char* name, const bool pinned) {
    auto* benchmark_case = benchmark::RegisterBenchmark(name, [context, pinned](benchmark::State& state) {
        run_allocation_timing(state, context, pinned);
    });
    benchmark_case->UseManualTime()->Unit(benchmark::kNanosecond);
    ++registered;
}

void register_execution_selection(std::size_t& registered) {
    auto* host_default = benchmark::RegisterBenchmark(
        "runtime/execution-domain-selection/host-default", [](benchmark::State& state) {
            pernix::execution::DomainRequest request{};
            request.preference = pernix::execution::DomainPreference::Automatic;
            for (auto _ : state) {
                (void)_;
                const auto selection = pernix::execution::select_domain(request);
                benchmark::DoNotOptimize(&selection);
            }
        });
    host_default->Unit(benchmark::kNanosecond);
    ++registered;

    auto* cuda_opt_in = benchmark::RegisterBenchmark(
        "runtime/execution-domain-selection/opt-in-cuda", [](benchmark::State& state) {
            pernix::execution::DomainRequest request{};
            request.preference = pernix::execution::DomainPreference::Automatic;
            request.cuda_compiled = true;
            request.cuda_runtime_available = true;
            request.cuda_device_available = true;
            request.cuda_compatible = true;
            request.permit_cuda_offload = true;
            request.permit_transfers = true;
            for (auto _ : state) {
                (void)_;
                const auto selection = pernix::execution::select_domain(request);
                benchmark::DoNotOptimize(&selection);
            }
        });
    cuda_opt_in->Unit(benchmark::kNanosecond);
    ++registered;

    auto* cpu_pipeline = benchmark::RegisterBenchmark(
        "runtime/cpu-pipeline-selection/scalar-staged", [](benchmark::State& state) {
            pernix::RuntimePipelineRequest request{};
            request.bit_width = 12;
            request.block_bytes = 64;
            request.numerical_backend = pernix::StageBackend::Scalar;
            request.integer_backend = pernix::StageBackend::Scalar;
            request.strategy = pernix::PipelineStrategy::Staged;
            for (auto _ : state) {
                (void)_;
                pernix::RuntimePipelineDispatcher dispatcher;
                const auto status = pernix::RuntimePipelineDispatcher::create(request, dispatcher);
                if (status != PERNIX_STATUS_OK) {
                    state.SkipWithError("scalar runtime pipeline selection failed");
                    break;
                }
                benchmark::DoNotOptimize(dispatcher);
            }
        });
    cpu_pipeline->Unit(benchmark::kNanosecond);
    ++registered;
}
}  // namespace

std::size_t register_cuda_benchmarks(const Options& options) {
    int device_count = 0;
    cuda::DeviceProperties properties{};
    int driver_version = 0;
    int runtime_version = 0;
    std::size_t free_device_memory = 0;
    std::size_t total_device_memory = 0;
    if (!cuda::device_count(device_count) || options.cuda_device_ordinal < 0 || options.cuda_device_ordinal >= device_count ||
        cudaSetDevice(options.cuda_device_ordinal) != cudaSuccess ||
        !cuda::device_properties(options.cuda_device_ordinal, properties) || cudaDriverGetVersion(&driver_version) != cudaSuccess ||
        cudaRuntimeGetVersion(&runtime_version) != cudaSuccess ||
        cudaMemGetInfo(&free_device_memory, &total_device_memory) != cudaSuccess) {
        std::fprintf(stderr, "PERNIX CUDA benchmarks unavailable: device metadata query failed\n");
        return 0;
    }
    benchmark::AddCustomContext("cuda_device", properties.name);
    benchmark::AddCustomContext("cuda_device_ordinal", std::to_string(options.cuda_device_ordinal));
    benchmark::AddCustomContext("cuda_compute_capability",
                                std::to_string(properties.major) + "." + std::to_string(properties.minor));
    benchmark::AddCustomContext("cuda_driver_version", std::to_string(driver_version));
    benchmark::AddCustomContext("cuda_runtime_version", std::to_string(runtime_version));
    benchmark::AddCustomContext("cuda_minimum_compiled_capability", std::to_string(cuda::minimum_compute_capability()));
    benchmark::AddCustomContext("cuda_free_memory_at_registration", std::to_string(free_device_memory));
    benchmark::AddCustomContext("cuda_total_memory", std::to_string(total_device_memory));
    benchmark::AddCustomContext("cuda_dataset_seed", std::to_string(options.seed));
    benchmark::AddCustomContext("cuda_dataset_distribution", std::string(validation::distribution_name(options.distribution)));

    std::size_t registered = 0;
    register_execution_selection(registered);
    const auto register_context = [&registered](const std::shared_ptr<Context>& context) {
        const auto suffix = std::string("bits:") + std::to_string(context->bits) + "/block:" +
                            std::to_string(context->block_bytes);
        const auto size_label = context->single_codec_block
            ? std::string("single")
            : std::to_string(context->value_count * sizeof(float));
        const auto workload_suffix = suffix + "/size:" + size_label;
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
        if (prepare_host_pipeline_benchmarks(context)) {
            pernix::RuntimePipelineRequest cpu_request{};
            cpu_request.bit_width = static_cast<std::uint8_t>(context->bits);
            cpu_request.block_bytes = static_cast<std::uint32_t>(context->block_bytes);
            cpu_request.numerical_backend = pernix::StageBackend::X86Avx2;
            cpu_request.integer_backend = pernix::StageBackend::X86Bmi2;
            cpu_request.strategy = pernix::PipelineStrategy::Fused;
            pernix::RuntimePipelineDispatcher cpu_dispatcher;
            if (pernix::RuntimePipelineDispatcher::create(cpu_request, cpu_dispatcher) == PERNIX_STATUS_OK) {
                std::vector<std::uint8_t> cpu_bytes(context->packed_bytes);
                std::vector<float> cpu_values(context->value_count);
                const float scale = 1.0F / static_cast<float>(validation::signed_maximum(context->bits));
                std::vector<float> expected_values(context->value_count);
                const bool cpu_preflight =
                    cpu_dispatcher.compress_blocks<float>(
                        std::span<const float>{context->host_input.data(), context->host_input.size()}, 1.0F,
                        std::span<std::uint8_t>{cpu_bytes.data(), cpu_bytes.size()},
                        static_cast<std::uint32_t>(context->codec_block_count)) ==
                            PERNIX_STATUS_OK && cpu_bytes == context->expected_compressed &&
                    validation::dequantize_oracle<float>(context->expected_compressed, context->bits,
                        context->block_bytes, context->codec_block_count, scale, true, expected_values) &&
                    cpu_dispatcher.decompress_blocks<float>(
                        std::span<const std::uint8_t>{context->expected_compressed.data(), context->expected_compressed.size()},
                        scale, std::span<float>{cpu_values.data(), cpu_values.size()},
                        static_cast<std::uint32_t>(context->codec_block_count), true) ==
                            PERNIX_STATUS_OK && cpu_values == expected_values;
                if (cpu_preflight) {
                    register_cpu_host_pipeline(registered, context,
                        named("cpu/end-to-end/compress/f32/avx2-bmi2/fused/host-resident/warm/reusable/").c_str(),
                        cpu_dispatcher, true, context->host_input, context->host_transfer_decoded);
                    register_cpu_host_pipeline(registered, context,
                        named("cpu/end-to-end/decompress/f32/signed/avx2-bmi2/fused/host-resident/warm/reusable/").c_str(),
                        cpu_dispatcher, false, context->host_input, context->host_transfer_decoded);
                } else {
                    std::fprintf(stderr, "PERNIX matched CPU benchmark preflight failed at block size %u\n",
                                 context->block_bytes);
                }

                std::vector<std::uint8_t> cpu_bytes64(context->packed_bytes);
                std::vector<double> cpu_values64(context->value_count);
                const double scale64 = 1.0 / static_cast<double>(validation::signed_maximum(context->bits));
                std::vector<double> expected_values64(context->value_count);
                const bool cpu_preflight64 =
                    cpu_dispatcher.compress_blocks<double>(
                        std::span<const double>{context->host_input64.data(), context->host_input64.size()}, 1.0,
                        std::span<std::uint8_t>{cpu_bytes64.data(), cpu_bytes64.size()},
                        static_cast<std::uint32_t>(context->codec_block_count)) ==
                            PERNIX_STATUS_OK && cpu_bytes64 == context->expected_compressed &&
                    validation::dequantize_oracle<double>(context->expected_compressed, context->bits,
                        context->block_bytes, context->codec_block_count, scale64, true, expected_values64) &&
                    cpu_dispatcher.decompress_blocks<double>(
                        std::span<const std::uint8_t>{context->expected_compressed.data(), context->expected_compressed.size()},
                        scale64, std::span<double>{cpu_values64.data(), cpu_values64.size()},
                        static_cast<std::uint32_t>(context->codec_block_count), true) ==
                            PERNIX_STATUS_OK && cpu_values64 == expected_values64;
                if (cpu_preflight64) {
                    register_cpu_host_pipeline(registered, context,
                        named("cpu/end-to-end/compress/f64/avx2-bmi2/fused/host-resident/warm/reusable/").c_str(),
                        cpu_dispatcher, true, context->host_input64, context->host_transfer_decoded64);
                    register_cpu_host_pipeline(registered, context,
                        named("cpu/end-to-end/decompress/f64/signed/avx2-bmi2/fused/host-resident/warm/reusable/").c_str(),
                        cpu_dispatcher, false, context->host_input64, context->host_transfer_decoded64);
                } else {
                    std::fprintf(stderr, "PERNIX matched f64 CPU benchmark preflight failed at block size %u\n",
                                 context->block_bytes);
                }
            }
            register_host_pipeline(registered, context,
                named("cuda/end-to-end/compress/f32/fused/pageable/warm/reusable/streams:1/").c_str(),
                *context->host_pipeline_one_stream, context->host_input);
            register_host_pipeline(registered, context,
                named("cuda/end-to-end/compress/f32/fused/pageable/warm/reusable/streams:2/").c_str(),
                *context->host_pipeline_two_streams, context->host_input);
            register_host_pipeline_decompress(registered, context,
                named("cuda/end-to-end/decompress/f32/signed/fused/pageable/warm/reusable/streams:1/").c_str(),
                *context->host_pipeline_one_stream, context->host_transfer_decoded);
            register_host_pipeline_decompress(registered, context,
                named("cuda/end-to-end/decompress/f32/signed/fused/pageable/warm/reusable/streams:2/").c_str(),
                *context->host_pipeline_two_streams, context->host_transfer_decoded);
            if (prepare_host_pipeline64_benchmarks(context)) {
                register_host_pipeline(registered, context,
                    named("cuda/end-to-end/compress/f64/fused/pageable/warm/reusable/streams:1/").c_str(),
                    *context->host_pipeline64_one_stream, context->host_input64);
                register_host_pipeline(registered, context,
                    named("cuda/end-to-end/compress/f64/fused/pageable/warm/reusable/streams:2/").c_str(),
                    *context->host_pipeline64_two_streams, context->host_input64);
                register_host_pipeline_decompress(registered, context,
                    named("cuda/end-to-end/decompress/f64/signed/fused/pageable/warm/reusable/streams:1/").c_str(),
                    *context->host_pipeline64_one_stream, context->host_transfer_decoded64);
                register_host_pipeline_decompress(registered, context,
                    named("cuda/end-to-end/decompress/f64/signed/fused/pageable/warm/reusable/streams:2/").c_str(),
                    *context->host_pipeline64_two_streams, context->host_transfer_decoded64);
            }
            register_pinned_host_pipeline(registered, context,
                named("cuda/end-to-end/compress/f32/fused/pinned/warm/reusable/streams:1/").c_str(),
                *context->host_pipeline_one_stream, true);
            register_pinned_host_pipeline(registered, context,
                named("cuda/end-to-end/decompress/f32/signed/fused/pinned/warm/reusable/streams:1/").c_str(),
                *context->host_pipeline_one_stream, false);
            register_cold_host_pipeline(registered, context,
                named("cuda/end-to-end/compress/f32/fused/pageable/cold/allocate-per-operation/streams:1/").c_str());
            if (context->block_bytes == 64 && context->codec_block_count == codec_blocks) {
                register_transfer_copy(registered, context, named("cuda/transfer/pageable/h2d/completed/").c_str(),
                                       TransferCopyKind::PageableH2D);
                register_transfer_copy(registered, context, named("cuda/transfer/pageable/d2h/completed/").c_str(),
                                       TransferCopyKind::PageableD2H);
                register_transfer_copy(registered, context, named("cuda/transfer/pinned/h2d/device-only/").c_str(),
                                       TransferCopyKind::PinnedH2D);
                register_transfer_copy(registered, context, named("cuda/transfer/pinned/d2h/device-only/").c_str(),
                                       TransferCopyKind::PinnedD2H);
                register_transfer_copy(registered, context, named("cuda/transfer/device-to-device/device-only/").c_str(),
                                       TransferCopyKind::DeviceToDevice);
                register_transfer_copy(registered, context, named("cuda/staging/host-to-pinned/cpu-copy/").c_str(),
                                       TransferCopyKind::HostToPinned);
                register_transfer_copy(registered, context, named("cuda/staging/pinned-to-host/cpu-copy/").c_str(),
                                       TransferCopyKind::PinnedToHost);
                register_allocation(registered, context, named("cuda/allocation/device/cold/").c_str(), false);
                register_allocation(registered, context, named("cuda/allocation/pinned-host/cold/").c_str(), true);
            }
        } else if (context->bits == 12 && (context->block_bytes == 64 || context->block_bytes == 1024)) {
            std::fprintf(stderr, "PERNIX CUDA host benchmark preflight unavailable at block size %u, %zu codec blocks\n",
                         context->block_bytes, context->codec_block_count);
        }
    };

    const auto benchmark_filter = benchmark::GetBenchmarkFilter();
    const bool transfer_matrix_requested = benchmark_filter.find("cuda/transfer") != std::string::npos ||
                                           benchmark_filter.find("cuda/staging") != std::string::npos;
    const bool custom_dimensions = options.custom_bits || options.custom_blocks || options.custom_sizes;
    if (custom_dimensions) {
        const auto& bits_values = options.bit_widths;
        const auto& block_values = options.block_sizes;
        const auto& size_values = options.sizes;
        for (const unsigned bits : bits_values) {
            for (const unsigned block_bytes : block_values) {
                const std::size_t values_per_block = static_cast<std::size_t>(block_bytes) * 8U / bits;
                const std::size_t logical_bytes_per_block = values_per_block * sizeof(float);
                for (const auto& size : size_values) {
                    std::size_t blocks = 1;
                    if (!size.single_block) {
                        if (size.bytes > std::numeric_limits<std::size_t>::max()) {
                            std::fprintf(stderr, "PERNIX CUDA benchmark size exceeds host addressable memory\n");
                            continue;
                        }
                        const std::size_t requested = static_cast<std::size_t>(size.bytes);
                        blocks = requested / logical_bytes_per_block +
                                 (requested % logical_bytes_per_block != 0 ? 1U : 0U);
                    }
                    if (blocks == 0 || blocks > std::numeric_limits<std::uint32_t>::max()) {
                        std::fprintf(stderr, "PERNIX CUDA benchmark workload is too large: bits=%u block=%u\n", bits, block_bytes);
                        continue;
                    }
                    auto context = std::make_shared<Context>();
                    if (!context->initialize(bits, block_bytes, blocks, options.cuda_device_ordinal, options.seed,
                                             options.distribution, size.single_block)) {
                        std::fprintf(stderr, "PERNIX CUDA benchmark preflight unavailable: device=%d bits=%u block=%u blocks=%zu\n",
                                     options.cuda_device_ordinal, bits, block_bytes, blocks);
                        continue;
                    }
                    register_context(context);
                }
            }
        }
    } else {
        for (unsigned bits = 1; bits <= 32; ++bits) {
            auto context = std::make_shared<Context>();
            if (!context->initialize(bits, 64, codec_blocks, options.cuda_device_ordinal, options.seed, options.distribution)) {
                std::fprintf(stderr, "PERNIX CUDA benchmark preflight unavailable at width %u, block size 64\n", bits);
                continue;
            }
            register_context(context);
        }
        for (const unsigned block_bytes : {128U, 256U, 512U, 1024U}) {
            auto context = std::make_shared<Context>();
            if (!context->initialize(12, block_bytes, codec_blocks, options.cuda_device_ordinal, options.seed, options.distribution)) {
                std::fprintf(stderr, "PERNIX CUDA benchmark preflight unavailable at width 12, block size %u\n", block_bytes);
                continue;
            }
            register_context(context);
        }
        for (const auto& [block_bytes, blocks] : {std::pair{64U, std::size_t{1}},
                                                  std::pair{1024U, std::size_t{8192}}}) {
            auto context = std::make_shared<Context>();
            if (!context->initialize(12, block_bytes, blocks, options.cuda_device_ordinal, options.seed,
                                     options.distribution, blocks == 1)) {
                std::fprintf(stderr, "PERNIX CUDA benchmarks unavailable at width 12, block size %u, %zu codec blocks\n",
                             block_bytes, blocks);
                continue;
            }
            register_context(context);
        }
    }
    if (transfer_matrix_requested) register_transfer_size_matrix(registered, options.cuda_device_ordinal, options);
    if (registered == 0)
        std::fprintf(stderr, "PERNIX CUDA benchmarks unavailable: device discovery or correctness preflight failed\n");
    return registered;
}
}  // namespace pernix::benchmarks
