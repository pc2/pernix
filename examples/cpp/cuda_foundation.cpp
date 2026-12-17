#include <pernix/cuda/cuda.hpp>

#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace {
template <typename T>
bool allocate(T*& pointer, const std::size_t count) {
    return cudaMalloc(reinterpret_cast<void**>(&pointer), count * sizeof(T)) == cudaSuccess;
}

bool report(const pernix::cuda::Status status, const char* operation) {
    if (status) return true;
    std::fprintf(stderr, "%s: %s (%s)\n", operation, status.message(), cudaGetErrorString(status.cuda_error));
    return false;
}
}  // namespace

int main() {
    int devices = 0;
    if (!report(pernix::cuda::device_count(devices), "device discovery") || devices == 0) {
        std::fprintf(stderr, "No CUDA device is available\n");
        return 1;
    }
    pernix::cuda::DeviceProperties properties{};
    if (!report(pernix::cuda::device_properties(0, properties), "device properties")) return 1;
    std::printf("Using %s, compute capability %d.%d, %.1f GiB\n", properties.name, properties.major,
                properties.minor, static_cast<double>(properties.total_memory_bytes) / (1024.0 * 1024.0 * 1024.0));
    if (cudaSetDevice(0) != cudaSuccess) return 1;
    cudaStream_t stream{};
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) return 1;
    pernix::cuda::Execution execution{};
    if (!report(pernix::cuda::current_execution(execution, stream), "CUDA execution context")) {
        cudaStreamDestroy(stream);
        return 1;
    }

    constexpr unsigned bits = 8;
    constexpr unsigned block_bytes = 64;
    constexpr std::size_t count = block_bytes * 8U / bits;
    std::array<float, count> host_input{};
    std::array<float, count> independent_output{};
    std::array<float, count> pipeline_output{};
    std::array<float, count> fused_output{};
    std::array<std::uint32_t, count> unpacked_output{};
    std::array<std::uint8_t, block_bytes> staged_packed{};
    std::array<std::uint8_t, block_bytes> fused_packed{};
    for (std::size_t i = 0; i < count; ++i) host_input[i] = static_cast<float>(static_cast<int>(i) - 32);
    std::uint8_t* device_packed = nullptr;
    std::uint8_t* device_fused_packed = nullptr;
    float* device_input = nullptr;
    float* device_decoded = nullptr;
    float* device_pipeline_output = nullptr;
    float* device_fused_output = nullptr;
    std::int32_t* device_quantized = nullptr;
    std::uint32_t* device_unpacked = nullptr;
    std::byte* device_workspace = nullptr;
    std::size_t workspace_bytes = 0;
    std::size_t fused_workspace_bytes = 1;
    const bool allocated = allocate(device_input, count) && allocate(device_quantized, count) &&
        allocate(device_decoded, count) && allocate(device_packed, block_bytes) && allocate(device_unpacked, count) &&
        allocate(device_pipeline_output, count) && allocate(device_fused_packed, block_bytes) &&
        allocate(device_fused_output, count) &&
        pernix::cuda::RuntimePipeline<float>::workspace_bytes(bits, block_bytes, 1, workspace_bytes).ok() &&
        pernix::cuda::RuntimePipeline<float>::workspace_bytes(
            pernix::cuda::PipelineStrategy::Fused, bits, block_bytes, 1, fused_workspace_bytes).ok() &&
        fused_workspace_bytes == 0 &&
        cudaMalloc(reinterpret_cast<void**>(&device_workspace), workspace_bytes) == cudaSuccess;
    if (!allocated) {
        std::fprintf(stderr, "CUDA allocation failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        if (device_workspace != nullptr) cudaFree(device_workspace);
        if (device_fused_output != nullptr) cudaFree(device_fused_output);
        if (device_fused_packed != nullptr) cudaFree(device_fused_packed);
        if (device_pipeline_output != nullptr) cudaFree(device_pipeline_output);
        if (device_unpacked != nullptr) cudaFree(device_unpacked);
        if (device_packed != nullptr) cudaFree(device_packed);
        if (device_decoded != nullptr) cudaFree(device_decoded);
        if (device_quantized != nullptr) cudaFree(device_quantized);
        if (device_input != nullptr) cudaFree(device_input);
        cudaStreamDestroy(stream);
        return 1;
    }

    bool ok = cudaMemcpyAsync(device_input, host_input.data(), sizeof(host_input), cudaMemcpyHostToDevice, stream) == cudaSuccess;
    ok = ok && report(pernix::cuda::Quantizer<bits, float>::enqueue(
        {device_input, count}, 1.0F, {device_quantized, count}, execution), "quantize");
    ok = ok && report(pernix::cuda::Packer<bits, block_bytes, std::int32_t>::enqueue(
        {device_quantized, count}, {device_packed, block_bytes}, execution), "pack");
    ok = ok && report(pernix::cuda::Unpacker<bits, block_bytes>::enqueue(
        {device_packed, block_bytes}, {device_unpacked, count}, execution), "unpack");
    ok = ok && report(pernix::cuda::Dequantizer<float>::signed_values(
        {device_quantized, count}, 0.25F, {device_decoded, count}, execution), "dequantize");
    ok = ok && report(pernix::cuda::RuntimePipeline<float>::compress(
        {device_input, count}, 1.0F, {device_packed, block_bytes},
        {device_workspace, workspace_bytes}, bits, block_bytes, 1, execution), "staged compress");
    ok = ok && report(pernix::cuda::RuntimePipeline<float>::decompress(
        {device_packed, block_bytes}, 0.25F, {device_pipeline_output, count},
        {device_workspace, workspace_bytes}, bits, block_bytes, 1, true, execution), "staged decompress");
    ok = ok && report(pernix::cuda::RuntimePipeline<float>::compress_fused(
        {device_input, count}, 1.0F, {device_fused_packed, block_bytes}, bits, block_bytes, 1, execution),
        "fused compress");
    ok = ok && report(pernix::cuda::RuntimePipeline<float>::decompress_fused(
        {device_fused_packed, block_bytes}, 0.25F, {device_fused_output, count},
        bits, block_bytes, 1, true, execution), "fused decompress");
    ok = ok && report(pernix::cuda::synchronize(execution), "stream completion");
    ok = ok && cudaMemcpy(staged_packed.data(), device_packed, block_bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
    ok = ok && cudaMemcpy(fused_packed.data(), device_fused_packed, block_bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
    ok = ok && cudaMemcpy(independent_output.data(), device_decoded, sizeof(independent_output), cudaMemcpyDeviceToHost) == cudaSuccess;
    ok = ok && cudaMemcpy(pipeline_output.data(), device_pipeline_output, sizeof(pipeline_output), cudaMemcpyDeviceToHost) == cudaSuccess;
    ok = ok && cudaMemcpy(fused_output.data(), device_fused_output, sizeof(fused_output), cudaMemcpyDeviceToHost) == cudaSuccess;
    ok = ok && cudaMemcpy(unpacked_output.data(), device_unpacked, sizeof(unpacked_output), cudaMemcpyDeviceToHost) == cudaSuccess;
    if (ok && staged_packed != fused_packed) {
        std::fprintf(stderr, "staged and fused compression produced different bytes\n");
        ok = false;
    }
    if (ok) {
        for (std::size_t i = 0; i < count; ++i) {
            const float expected = host_input[i] * 0.25F;
            const auto expected_raw = static_cast<std::uint32_t>(static_cast<std::int32_t>(host_input[i])) & 0xffU;
            if (independent_output[i] != expected || pipeline_output[i] != expected ||
                fused_output[i] != expected || unpacked_output[i] != expected_raw) {
                std::fprintf(stderr, "decoded result differs at value %zu\n", i);
                ok = false;
                break;
            }
        }
    }

    cudaStreamSynchronize(stream);
    cudaFree(device_workspace);
    cudaFree(device_fused_output);
    cudaFree(device_fused_packed);
    cudaFree(device_pipeline_output);
    cudaFree(device_unpacked);
    cudaFree(device_packed);
    cudaFree(device_decoded);
    cudaFree(device_quantized);
    cudaFree(device_input);
    cudaStreamDestroy(stream);
    if (ok) std::puts("Independent stages and staged/fused device pipelines verified.");
    return ok ? 0 : 1;
}
