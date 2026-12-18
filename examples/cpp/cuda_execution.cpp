#include <pernix/cuda/cuda.hpp>
#include <pernix/cuda/runtime.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

bool report(const pernix::cuda::Status status, const char* operation) {
    if (status) return true;
    std::fprintf(stderr, "%s: %s (%s)\n", operation, status.message(), cudaGetErrorString(status.cuda_error));
    return false;
}

}  // namespace

int main() {
    constexpr unsigned bits = 8;
    constexpr unsigned block_bytes = 64;
    constexpr std::size_t blocks = 5;
    constexpr std::size_t values_per_block = block_bytes * 8U / bits;
    constexpr std::size_t values = blocks * values_per_block;

    int device_count = 0;
    if (!report(pernix::cuda::device_count(device_count), "CUDA device discovery") || device_count == 0) return 1;
    pernix::cuda::DeviceProperties properties{};
    if (!report(pernix::cuda::device_properties(0, properties), "CUDA device properties")) return 1;
    std::printf("Using %s, compute capability %d.%d\n", properties.name, properties.major, properties.minor);

    pernix::cuda::HostPipelineConfig config{};
    config.device_ordinal = 0;
    config.bit_width = bits;
    config.block_bytes = block_bytes;
    config.strategy = pernix::cuda::PipelineStrategy::Fused;
    config.target_chunk_uncompressed_bytes = 1024;
    config.device_memory_budget_bytes = 1U << 20U;
    config.pinned_memory_budget_bytes = 1U << 20U;
    config.stream_count = 2;
    pernix::cuda::HostPipelineContext<float> context;
    if (!report(context.create(config), "create reusable CUDA context")) return 1;

    std::vector<float> input(values);
    for (std::size_t i = 0; i < values; ++i)
        input[i] = static_cast<float>(static_cast<int>(i % 41U) - 20);
    std::vector<std::uint8_t> cpu_bytes(blocks * block_bytes);
    std::vector<std::uint8_t> cuda_bytes(blocks * block_bytes);
    std::vector<float> decoded(values);

    pernix::runtime::HostPipelineRequest request{};
    request.domain.preference = pernix::execution::DomainPreference::CpuOnly;
    request.bit_width = bits;
    request.block_bytes = block_bytes;
    const auto cpu = pernix::runtime::compress_host<float>(input, 1.0F, cpu_bytes, blocks, request);
    if (!cpu) {
        std::fprintf(stderr, "CPU reference compression failed (%d)\n", static_cast<int>(cpu.cpu_status));
        return 1;
    }

    request.domain.preference = pernix::execution::DomainPreference::CudaOnly;
    request.domain.permit_transfers = true;
    const auto cuda = pernix::runtime::compress_host<float>(input, 1.0F, cuda_bytes, blocks, request, &context);
    if (!cuda) {
        std::fprintf(stderr, "CUDA compression failed: %s\n", cuda.cuda_status.message());
        return 1;
    }
    if (cuda_bytes != cpu_bytes) {
        std::fprintf(stderr, "CPU and CUDA serialized outputs differ\n");
        return 1;
    }
    if (!report(context.decompress({cuda_bytes.data(), cuda_bytes.size()}, {decoded.data(), decoded.size()},
                                   blocks, 0.25F, true), "CUDA decompression")) return 1;
    for (std::size_t i = 0; i < values; ++i) {
        if (decoded[i] != input[i] * 0.25F) {
            std::fprintf(stderr, "decoded result differs at value %zu\n", i);
            return 1;
        }
    }

    // Pinned host/device APIs enqueue asynchronously. Keep both pinned and
    // device allocations alive until wait() establishes completion.
    pernix::cuda::PinnedHostBuffer<float> pinned_input;
    pernix::cuda::PinnedHostBuffer<float> pinned_output;
    pernix::cuda::PinnedHostBuffer<std::uint8_t> pinned_bytes;
    pernix::cuda::DeviceBuffer<std::uint8_t> device_bytes;
    if (!report(pinned_input.reserve(values), "allocate pinned input") ||
        !report(pinned_output.reserve(values), "allocate pinned output") ||
        !report(pinned_bytes.reserve(blocks * block_bytes), "allocate pinned compressed buffer") ||
        !report(device_bytes.reserve(0, blocks * block_bytes), "allocate device compressed buffer")) return 1;
    std::copy(input.begin(), input.end(), pinned_input.data());
    if (!report(context.enqueue_compress(pinned_input.span(), device_bytes.span(), blocks, 1.0F),
                "enqueue pinned host to device compression") ||
        !report(context.wait(), "wait for device output")) return 1;
    if (!report(context.enqueue_decompress(
                    pernix::cuda::DeviceSpan<const std::uint8_t>{device_bytes.data(), device_bytes.size()},
                    pinned_output.span(), blocks, 0.25F, true), "enqueue device to pinned host decompression") ||
        !report(context.wait(), "wait for pinned host output")) return 1;
    if (!std::equal(decoded.begin(), decoded.end(), pinned_output.data())) {
        std::fprintf(stderr, "pinned/device execution differs from pageable execution\n");
        return 1;
    }

    std::printf("CPU and CUDA bytes match; pageable and pinned/device execution verified (%zu chunk(s), %u stream(s)).\n",
                cuda.chunks, config.stream_count);
    return 0;
}
