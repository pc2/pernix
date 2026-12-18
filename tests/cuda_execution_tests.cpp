#include <pernix/cuda/cuda.hpp>
#include <pernix/cuda/runtime.hpp>

#include "../validation/oracle.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

bool select_p4000_or_skip() {
    int count = 0;
    const auto status = pernix::cuda::device_count(count);
    return status.ok() && count > 0 && cudaSetDevice(0) == cudaSuccess;
}

TEST(CudaResources, MoveOnlyPinnedAndDeviceBuffersSupportAsyncAndPageableCopies) {
    if (!select_p4000_or_skip()) GTEST_SKIP() << "CUDA device unavailable";
    static_assert(!std::is_copy_constructible_v<pernix::cuda::DeviceBuffer<int>>);
    static_assert(std::is_move_constructible_v<pernix::cuda::DeviceBuffer<int>>);
    static_assert(!std::is_copy_constructible_v<pernix::cuda::PinnedHostBuffer<int>>);

    pernix::cuda::DeviceBuffer<int> device;
    ASSERT_TRUE(device.reserve(0, 8));
    EXPECT_EQ(device.capacity(), 8U);
    pernix::cuda::PinnedHostBuffer<int> pinned;
    ASSERT_TRUE(pinned.reserve(8));
    for (int i = 0; i < 8; ++i) pinned.data()[i] = i * 7 - 3;

    pernix::cuda::OwnedStream stream;
    ASSERT_TRUE(stream.create(0));
    pernix::cuda::Execution execution{};
    ASSERT_TRUE(pernix::cuda::current_execution(execution, stream.get()));
    pernix::cuda::CompletionEvent completion;
    ASSERT_TRUE(completion.create(0));
    EXPECT_TRUE(pernix::cuda::copy_device_to_device_async(
        pernix::cuda::DeviceSpan<int>{device.data(), 8},
        pernix::cuda::DeviceSpan<const int>{device.data(), 8}, execution));
    const auto overlapping_copy = pernix::cuda::copy_device_to_device_async(
        pernix::cuda::DeviceSpan<int>{device.data() + 1, 7},
        pernix::cuda::DeviceSpan<const int>{device.data(), 7}, execution);
    EXPECT_EQ(overlapping_copy.code, pernix::cuda::StatusCode::InvalidArgument);
    ASSERT_TRUE(pernix::cuda::copy_to_device_async(
        pernix::cuda::DeviceSpan<int>{device.data(), 8},
        pernix::cuda::PinnedHostSpan<const int>{pinned.data(), 8}, execution));
    ASSERT_TRUE(completion.record(stream.get()));
    const auto early = completion.query();
    EXPECT_TRUE(early.ok() || early.code == pernix::cuda::StatusCode::OperationPending);
    ASSERT_TRUE(completion.wait());

    std::fill_n(pinned.data(), 8, 0);
    ASSERT_TRUE(pernix::cuda::copy_to_host_async(
        pinned.span(), pernix::cuda::DeviceSpan<const int>{device.data(), 8}, execution));
    ASSERT_TRUE(completion.record(stream.get()));
    ASSERT_TRUE(completion.wait());
    for (int i = 0; i < 8; ++i) EXPECT_EQ(pinned.data()[i], i * 7 - 3);

    std::array<int, 8> pageable{};
    for (int i = 0; i < 8; ++i) pageable[static_cast<std::size_t>(i)] = i + 19;
    ASSERT_TRUE(pernix::cuda::copy_to_device(
        pernix::cuda::DeviceSpan<int>{device.data(), 8},
        pernix::cuda::HostSpan<const int>{pageable.data(), pageable.size()}, execution));
    std::array<int, 8> copied{};
    ASSERT_TRUE(pernix::cuda::copy_to_host(
        pernix::cuda::HostSpan<int>{copied.data(), copied.size()},
        pernix::cuda::DeviceSpan<const int>{device.data(), 8}, execution));
    EXPECT_EQ(copied, pageable);

    auto moved = std::move(device);
    EXPECT_EQ(device.data(), nullptr);
    EXPECT_NE(moved.data(), nullptr);
    ASSERT_TRUE(stream.close());
}

template <pernix::cuda::PipelineStrategy Strategy>
void bounded_host_roundtrip() {
    constexpr unsigned bits = 12;
    constexpr unsigned block_bytes = 64;
    constexpr std::size_t blocks = 101;
    constexpr std::size_t values_per_block = block_bytes * 8U / bits;
    if (!select_p4000_or_skip()) {
        GTEST_SKIP() << "CUDA device unavailable";
        return;
    }

    std::vector<float> input(values_per_block * blocks);
    for (std::size_t i = 0; i < input.size(); ++i)
        input[i] = static_cast<float>(static_cast<int>((i * 17U) % 31U) - 15) * 0.125F;
    std::vector<std::uint8_t> expected(block_bytes * blocks, 0xa5U);
    ASSERT_TRUE(pernix::validation::compress_oracle<float>(input, bits, block_bytes, 1.0F, expected));
    std::vector<float> expected_output(input.size());
    ASSERT_TRUE(pernix::validation::dequantize_oracle<float>(expected, bits, block_bytes, blocks,
                                                              0.25F, true, expected_output));

    pernix::cuda::HostPipelineConfig config{};
    config.device_ordinal = 0;
    config.bit_width = bits;
    config.block_bytes = block_bytes;
    config.strategy = Strategy;
    config.target_chunk_uncompressed_bytes = 4096;
    config.device_memory_budget_bytes = 8192;
    config.pinned_memory_budget_bytes = 8192;
    config.device_memory_reserve_bytes = 64U * 1024U * 1024U;
    config.stream_count = 2;

    pernix::cuda::HostPipelineContext<float> context;
    ASSERT_TRUE(context.create(config));
    EXPECT_LT(context.info().max_codec_blocks_per_chunk, blocks);
    EXPECT_LE(context.info().total_device_bytes, config.device_memory_budget_bytes);
    EXPECT_LE(context.info().total_pinned_bytes, config.pinned_memory_budget_bytes);
    std::vector<std::uint8_t> actual(block_bytes * blocks, 0x7dU);
    ASSERT_TRUE(context.compress({input.data(), input.size()}, {actual.data(), actual.size()}, blocks, 1.0F));
    EXPECT_EQ(actual, expected);

    std::vector<float> decoded(input.size(), -99.0F);
    ASSERT_TRUE(context.decompress({actual.data(), actual.size()}, {decoded.data(), decoded.size()},
                                   blocks, 0.25F, true));
    EXPECT_EQ(decoded, expected_output);
    ASSERT_TRUE(context.reset());
}

TEST(CudaHostPipeline, FusedBoundedTwoStreamCompressionAndDecompression) {
    bounded_host_roundtrip<pernix::cuda::PipelineStrategy::Fused>();
}

TEST(CudaHostPipeline, StagedBoundedSingleCodecBlockChunks) {
    bounded_host_roundtrip<pernix::cuda::PipelineStrategy::Staged>();
}

TEST(CudaHostPipeline, CallerPinnedAsyncOperationRequiresCompletionBeforeReuse) {
    if (!select_p4000_or_skip()) GTEST_SKIP() << "CUDA device unavailable";
    constexpr unsigned bits = 8;
    constexpr unsigned block_bytes = 64;
    constexpr std::size_t blocks = 37;
    constexpr std::size_t values = block_bytes * 8U / bits * blocks;
    pernix::cuda::HostPipelineConfig config{};
    config.device_ordinal = 0;
    config.bit_width = bits;
    config.block_bytes = block_bytes;
    config.target_chunk_uncompressed_bytes = 512;
    config.device_memory_budget_bytes = 8192;
    config.pinned_memory_budget_bytes = 8192;
    config.device_memory_reserve_bytes = 64U * 1024U * 1024U;
    config.stream_count = 1;

    pernix::cuda::HostPipelineContext<float> context;
    ASSERT_TRUE(context.create(config));
    ASSERT_LT(context.info().max_codec_blocks_per_chunk, blocks);
    pernix::cuda::PinnedHostBuffer<float> input;
    pernix::cuda::PinnedHostBuffer<std::uint8_t> output;
    ASSERT_TRUE(input.reserve(values));
    ASSERT_TRUE(output.reserve(block_bytes * blocks));
    for (std::size_t i = 0; i < values; ++i) input.data()[i] = static_cast<float>(static_cast<int>(i % 9U) - 4);
    ASSERT_TRUE(context.enqueue_compress(input.span(), output.span(), blocks, 1.0F));
    const auto pending = context.query();
    EXPECT_TRUE(pending.ok() || pending.code == pernix::cuda::StatusCode::OperationPending);
    ASSERT_TRUE(context.wait());
    std::vector<std::uint8_t> expected(block_bytes * blocks);
    ASSERT_TRUE(pernix::validation::compress_oracle<float>(
        std::span<const float>{input.data(), values}, bits, block_bytes, 1.0F, expected));
    EXPECT_TRUE(std::equal(expected.begin(), expected.end(), output.data()));

    pernix::cuda::PinnedHostBuffer<float> decoded;
    ASSERT_TRUE(decoded.reserve(values));
    ASSERT_TRUE(context.enqueue_decompress(
        pernix::cuda::PinnedHostSpan<const std::uint8_t>{output.data(), block_bytes * blocks},
        decoded.span(), blocks, 0.5F, true));
    ASSERT_TRUE(context.wait());
    std::vector<float> expected_decoded(values);
    ASSERT_TRUE(pernix::validation::dequantize_oracle<float>(expected, bits, block_bytes, blocks,
                                                             0.5F, true, expected_decoded));
    EXPECT_TRUE(std::equal(expected_decoded.begin(), expected_decoded.end(), decoded.data()));
}

TEST(CudaHostPipeline, ResetWaitsForQueuedPinnedOutputBeforeReleasingResources) {
    if (!select_p4000_or_skip()) GTEST_SKIP() << "CUDA device unavailable";
    constexpr unsigned bits = 8;
    constexpr unsigned block_bytes = 64;
    constexpr std::size_t blocks = 29;
    constexpr std::size_t values = block_bytes * 8U / bits * blocks;

    pernix::cuda::HostPipelineConfig config{};
    config.device_ordinal = 0;
    config.bit_width = bits;
    config.block_bytes = block_bytes;
    config.target_chunk_uncompressed_bytes = 1024;
    config.device_memory_budget_bytes = 16U * 1024U;
    config.pinned_memory_budget_bytes = 16U * 1024U;
    config.device_memory_reserve_bytes = 64U * 1024U * 1024U;
    config.stream_count = 1;

    pernix::cuda::HostPipelineContext<float> context;
    ASSERT_TRUE(context.create(config));
    pernix::cuda::PinnedHostBuffer<float> input;
    pernix::cuda::PinnedHostBuffer<std::uint8_t> output;
    ASSERT_TRUE(input.reserve(values));
    ASSERT_TRUE(output.reserve(blocks * block_bytes));
    for (std::size_t i = 0; i < values; ++i)
        input.data()[i] = static_cast<float>(static_cast<int>((i * 11U) % 23U) - 11);
    std::fill_n(output.data(), blocks * block_bytes, 0xa5U);

    ASSERT_TRUE(context.enqueue_compress(input.span(), output.span(), blocks, 1.0F));
    ASSERT_TRUE(context.reset());

    std::vector<std::uint8_t> expected(blocks * block_bytes);
    ASSERT_TRUE(pernix::validation::compress_oracle<float>(
        std::span<const float>{input.data(), values}, bits, block_bytes, 1.0F, expected));
    EXPECT_TRUE(std::equal(expected.begin(), expected.end(), output.data()));
}

TEST(CudaHostPipeline, PinnedHostAndDeviceMemoryDomainsComposeCompleteOperations) {
    if (!select_p4000_or_skip()) GTEST_SKIP() << "CUDA device unavailable";
    constexpr unsigned bits = 12;
    constexpr unsigned block_bytes = 64;
    constexpr std::size_t blocks = 37;
    constexpr std::size_t values_per_block = block_bytes * 8U / bits;
    constexpr std::size_t values = values_per_block * blocks;

    std::vector<float> source(values);
    for (std::size_t i = 0; i < values; ++i)
        source[i] = static_cast<float>(static_cast<int>((i * 13U) % 29U) - 14) * 0.125F;
    std::vector<std::uint8_t> expected_bytes(blocks * block_bytes);
    ASSERT_TRUE(pernix::validation::compress_oracle<float>(source, bits, block_bytes, 1.0F, expected_bytes));
    std::vector<float> expected_values(values);
    ASSERT_TRUE(pernix::validation::dequantize_oracle<float>(expected_bytes, bits, block_bytes, blocks,
                                                              0.5F, true, expected_values));

    pernix::cuda::HostPipelineConfig config{};
    config.device_ordinal = 0;
    config.bit_width = bits;
    config.block_bytes = block_bytes;
    config.target_chunk_uncompressed_bytes = 1024;
    config.device_memory_budget_bytes = 32U * 1024U;
    config.pinned_memory_budget_bytes = 32U * 1024U;
    config.device_memory_reserve_bytes = 64U * 1024U * 1024U;
    config.stream_count = 1;
    pernix::cuda::HostPipelineContext<float> context;
    ASSERT_TRUE(context.create(config));

    pernix::cuda::PinnedHostBuffer<float> pinned_input;
    pernix::cuda::PinnedHostBuffer<std::uint8_t> pinned_bytes;
    pernix::cuda::PinnedHostBuffer<float> pinned_output;
    ASSERT_TRUE(pinned_input.reserve(values));
    ASSERT_TRUE(pinned_bytes.reserve(expected_bytes.size()));
    ASSERT_TRUE(pinned_output.reserve(values));
    std::copy(source.begin(), source.end(), pinned_input.data());

    pernix::cuda::DeviceBuffer<std::uint8_t> device_bytes;
    pernix::cuda::DeviceBuffer<float> device_values;
    ASSERT_TRUE(device_bytes.reserve(0, expected_bytes.size()));
    ASSERT_TRUE(device_values.reserve(0, values));

    // Pinned host -> device compression.
    ASSERT_TRUE(context.enqueue_compress(pinned_input.span(), device_bytes.span(), blocks, 1.0F));
    ASSERT_TRUE(context.wait());
    pernix::cuda::Execution execution{};
    ASSERT_TRUE(pernix::cuda::current_execution(execution));
    std::vector<std::uint8_t> copied_bytes(expected_bytes.size());
    ASSERT_TRUE(pernix::cuda::copy_to_host(
        pernix::cuda::HostSpan<std::uint8_t>{copied_bytes.data(), copied_bytes.size()},
        pernix::cuda::DeviceSpan<const std::uint8_t>{device_bytes.data(), device_bytes.size()}, execution));
    EXPECT_EQ(copied_bytes, expected_bytes);

    // Pinned host -> device decompression.
    std::copy(expected_bytes.begin(), expected_bytes.end(), pinned_bytes.data());
    ASSERT_TRUE(context.enqueue_decompress(pinned_bytes.span(), device_values.span(), blocks, 0.5F, true));
    ASSERT_TRUE(context.wait());
    std::vector<float> copied_values(values);
    ASSERT_TRUE(pernix::cuda::copy_to_host(
        pernix::cuda::HostSpan<float>{copied_values.data(), copied_values.size()},
        pernix::cuda::DeviceSpan<const float>{device_values.data(), device_values.size()}, execution));
    EXPECT_EQ(copied_values, expected_values);

    // Device -> pinned host compression.
    ASSERT_TRUE(pernix::cuda::copy_to_device(
        pernix::cuda::DeviceSpan<float>{device_values.data(), device_values.size()},
        pernix::cuda::HostSpan<const float>{source.data(), source.size()}, execution));
    ASSERT_TRUE(context.enqueue_compress(
        pernix::cuda::DeviceSpan<const float>{device_values.data(), device_values.size()},
        pinned_bytes.span(), blocks, 1.0F));
    ASSERT_TRUE(context.wait());
    EXPECT_TRUE(std::equal(expected_bytes.begin(), expected_bytes.end(), pinned_bytes.data()));

    // Device -> pinned host decompression.
    ASSERT_TRUE(pernix::cuda::copy_to_device(
        pernix::cuda::DeviceSpan<std::uint8_t>{device_bytes.data(), device_bytes.size()},
        pernix::cuda::HostSpan<const std::uint8_t>{expected_bytes.data(), expected_bytes.size()}, execution));
    ASSERT_TRUE(context.enqueue_decompress(
        pernix::cuda::DeviceSpan<const std::uint8_t>{device_bytes.data(), device_bytes.size()},
        pinned_output.span(), blocks, 0.5F, true));
    ASSERT_TRUE(context.wait());
    EXPECT_TRUE(std::equal(expected_values.begin(), expected_values.end(), pinned_output.data()));
}

TEST(CudaHostPipeline, PageableHostAndDeviceMemoryDomainsComposeCompleteOperations) {
    if (!select_p4000_or_skip()) GTEST_SKIP() << "CUDA device unavailable";
    constexpr unsigned bits = 12;
    constexpr unsigned block_bytes = 64;
    constexpr std::size_t blocks = 37;
    constexpr std::size_t values_per_block = block_bytes * 8U / bits;
    constexpr std::size_t values = values_per_block * blocks;

    std::vector<float> source(values);
    for (std::size_t i = 0; i < values; ++i)
        source[i] = static_cast<float>(static_cast<int>((i * 19U) % 37U) - 18) * 0.125F;
    std::vector<std::uint8_t> expected_bytes(blocks * block_bytes);
    ASSERT_TRUE(pernix::validation::compress_oracle<float>(source, bits, block_bytes, 1.0F, expected_bytes));
    std::vector<float> expected_values(values);
    ASSERT_TRUE(pernix::validation::dequantize_oracle<float>(expected_bytes, bits, block_bytes, blocks,
                                                              0.5F, true, expected_values));

    pernix::cuda::HostPipelineConfig config{};
    config.device_ordinal = 0;
    config.bit_width = bits;
    config.block_bytes = block_bytes;
    config.target_chunk_uncompressed_bytes = 1024;
    config.device_memory_budget_bytes = 32U * 1024U;
    config.pinned_memory_budget_bytes = 32U * 1024U;
    config.device_memory_reserve_bytes = 64U * 1024U * 1024U;
    config.stream_count = 2;
    pernix::cuda::HostPipelineContext<float> context;
    ASSERT_TRUE(context.create(config));
    ASSERT_LT(context.info().max_codec_blocks_per_chunk, blocks);

    pernix::cuda::DeviceBuffer<float> device_values;
    pernix::cuda::DeviceBuffer<std::uint8_t> device_bytes;
    ASSERT_TRUE(device_values.reserve(0, values));
    ASSERT_TRUE(device_bytes.reserve(0, expected_bytes.size()));
    pernix::cuda::Execution execution{};
    ASSERT_TRUE(pernix::cuda::current_execution(execution));

    // Pageable host -> device compression; the host source is copied before
    // enqueue returns and the caller-owned device result completes at wait().
    ASSERT_TRUE(context.enqueue_compress_pageable_to_device(
        pernix::cuda::HostSpan<const float>{source.data(), source.size()}, device_bytes.span(), blocks, 1.0F));
    ASSERT_TRUE(context.wait());
    std::vector<std::uint8_t> actual_bytes(expected_bytes.size());
    ASSERT_TRUE(pernix::cuda::copy_to_host(
        pernix::cuda::HostSpan<std::uint8_t>{actual_bytes.data(), actual_bytes.size()},
        pernix::cuda::DeviceSpan<const std::uint8_t>{device_bytes.data(), device_bytes.size()}, execution));
    EXPECT_EQ(actual_bytes, expected_bytes);

    // Pageable host -> device decompression.
    pernix::cuda::DeviceBuffer<float> device_decoded;
    ASSERT_TRUE(device_decoded.reserve(0, values));
    ASSERT_TRUE(context.enqueue_decompress_pageable_to_device(
        pernix::cuda::HostSpan<const std::uint8_t>{expected_bytes.data(), expected_bytes.size()},
        device_decoded.span(), blocks, 0.5F, true));
    ASSERT_TRUE(context.wait());
    std::vector<float> actual_values(values);
    ASSERT_TRUE(pernix::cuda::copy_to_host(
        pernix::cuda::HostSpan<float>{actual_values.data(), actual_values.size()},
        pernix::cuda::DeviceSpan<const float>{device_decoded.data(), device_decoded.size()}, execution));
    EXPECT_EQ(actual_values, expected_values);

    // Seed a device input, then exercise the blocking pageable output paths.
    ASSERT_TRUE(pernix::cuda::copy_to_device(
        device_values.span(), pernix::cuda::HostSpan<const float>{source.data(), source.size()}, execution));
    std::fill(actual_bytes.begin(), actual_bytes.end(), 0xa5U);
    ASSERT_TRUE(context.compress_device_to_host(
        pernix::cuda::DeviceSpan<const float>{device_values.data(), device_values.size()},
        pernix::cuda::HostSpan<std::uint8_t>{actual_bytes.data(), actual_bytes.size()}, blocks, 1.0F));
    EXPECT_EQ(actual_bytes, expected_bytes);

    ASSERT_TRUE(pernix::cuda::copy_to_device(
        device_bytes.span(), pernix::cuda::HostSpan<const std::uint8_t>{expected_bytes.data(), expected_bytes.size()},
        execution));
    std::fill(actual_values.begin(), actual_values.end(), -999.0F);
    ASSERT_TRUE(context.decompress_device_to_host(
        pernix::cuda::DeviceSpan<const std::uint8_t>{device_bytes.data(), device_bytes.size()},
        pernix::cuda::HostSpan<float>{actual_values.data(), actual_values.size()}, blocks, 0.5F, true));
    EXPECT_EQ(actual_values, expected_values);
}

TEST(CudaHostPipeline, DoublePrecisionChunkedStrategiesMatchIndependentOracle) {
    if (!select_p4000_or_skip()) GTEST_SKIP() << "CUDA device unavailable";
    constexpr unsigned bits = 17;
    constexpr unsigned block_bytes = 128;
    constexpr std::size_t blocks = 7;
    constexpr std::size_t values_per_block = block_bytes * 8U / bits;
    constexpr std::size_t values = values_per_block * blocks;

    std::vector<double> source(values);
    for (std::size_t i = 0; i < values; ++i)
        source[i] = static_cast<double>(static_cast<int>((i * 19U) % 97U) - 48) + (i % 2U ? 0.25 : -0.75);
    std::vector<std::uint8_t> expected_bytes(blocks * block_bytes);
    ASSERT_TRUE(pernix::validation::compress_oracle<double>(source, bits, block_bytes, 1.0, expected_bytes));
    std::vector<double> expected_values(values);
    ASSERT_TRUE(pernix::validation::dequantize_oracle<double>(expected_bytes, bits, block_bytes, blocks,
                                                               0.125, true, expected_values));

    for (const auto strategy : {pernix::cuda::PipelineStrategy::Staged, pernix::cuda::PipelineStrategy::Fused}) {
        pernix::cuda::HostPipelineConfig config{};
        config.device_ordinal = 0;
        config.bit_width = bits;
        config.block_bytes = block_bytes;
        config.strategy = strategy;
        config.target_chunk_uncompressed_bytes = 512;
        config.device_memory_budget_bytes = 64U * 1024U;
        config.pinned_memory_budget_bytes = 64U * 1024U;
        config.device_memory_reserve_bytes = 64U * 1024U * 1024U;
        config.stream_count = 2;
        pernix::cuda::HostPipelineContext<double> context;
        ASSERT_TRUE(context.create(config));
        std::vector<std::uint8_t> actual_bytes(expected_bytes.size(), 0xA5U);
        ASSERT_TRUE(context.compress({source.data(), source.size()}, {actual_bytes.data(), actual_bytes.size()},
                                     blocks, 1.0));
        EXPECT_EQ(actual_bytes, expected_bytes);
        std::vector<double> actual_values(values, -1.0);
        ASSERT_TRUE(context.decompress({expected_bytes.data(), expected_bytes.size()},
                                       {actual_values.data(), actual_values.size()}, blocks, 0.125, true));
        EXPECT_EQ(actual_values, expected_values);

        if (strategy == pernix::cuda::PipelineStrategy::Fused) {
            pernix::runtime::HostPipelineRequest request{};
            request.domain.preference = pernix::execution::DomainPreference::CudaOnly;
            request.domain.permit_transfers = true;
            request.bit_width = bits;
            request.block_bytes = block_bytes;
            request.cuda_strategy = strategy;
            std::fill(actual_bytes.begin(), actual_bytes.end(), 0U);
            const auto compressed = pernix::runtime::compress_host<double>(
                source, 1.0, actual_bytes, blocks, request, &context);
            ASSERT_TRUE(compressed) << compressed.cuda_status.message();
            EXPECT_EQ(compressed.selection.actual, pernix::execution::Domain::Cuda);
            EXPECT_EQ(actual_bytes, expected_bytes);
            std::fill(actual_values.begin(), actual_values.end(), -1.0);
            const auto decompressed = pernix::runtime::decompress_host<double>(
                expected_bytes, 0.125, actual_values, blocks, true, request, &context);
            ASSERT_TRUE(decompressed) << decompressed.cuda_status.message();
            EXPECT_EQ(actual_values, expected_values);
        }
    }
}

TEST(CudaDomainRuntime, CpuAndOptInCudaOperationsReportTheirActualDomain) {
    constexpr unsigned bits = 8;
    constexpr unsigned block_bytes = 64;
    constexpr std::size_t blocks = 2;
    constexpr std::size_t values = block_bytes * 8U / bits * blocks;
    std::vector<float> input(values);
    for (std::size_t i = 0; i < values; ++i) input[i] = static_cast<float>(static_cast<int>(i % 13U) - 6);
    std::vector<std::uint8_t> expected(block_bytes * blocks);
    ASSERT_TRUE(pernix::validation::compress_oracle<float>(input, bits, block_bytes, 1.0F, expected));

    pernix::runtime::HostPipelineRequest request{};
    request.domain.preference = pernix::execution::DomainPreference::Automatic;
    request.bit_width = bits;
    request.block_bytes = block_bytes;
    std::vector<std::uint8_t> cpu_output(expected.size());
    const auto cpu = pernix::runtime::compress_host<float>(input, 1.0F, cpu_output, blocks, request);
    ASSERT_TRUE(cpu) << static_cast<int>(cpu.cpu_status);
    EXPECT_EQ(cpu.selection.actual, pernix::execution::Domain::Cpu);
    EXPECT_EQ(cpu.selection.reason, pernix::execution::DomainSelectionReason::HostDefault);
    EXPECT_EQ(cpu_output, expected);

    if (!select_p4000_or_skip()) GTEST_SKIP() << "CUDA device unavailable";
    pernix::cuda::HostPipelineConfig config{};
    config.device_ordinal = 0;
    config.bit_width = bits;
    config.block_bytes = block_bytes;
    config.strategy = pernix::cuda::PipelineStrategy::Fused;
    config.target_chunk_uncompressed_bytes = 4096;
    config.device_memory_budget_bytes = 64U * 1024U;
    config.pinned_memory_budget_bytes = 64U * 1024U;
    config.device_memory_reserve_bytes = 64U * 1024U * 1024U;
    pernix::cuda::HostPipelineContext<float> context;
    ASSERT_TRUE(context.create(config));
    request.domain.preference = pernix::execution::DomainPreference::CudaOnly;
    request.domain.permit_transfers = true;
    request.cuda_strategy = pernix::cuda::PipelineStrategy::Fused;
    std::vector<std::uint8_t> gpu_output(expected.size());
    const auto gpu = pernix::runtime::compress_host<float>(input, 1.0F, gpu_output, blocks, request, &context);
    ASSERT_TRUE(gpu) << gpu.cuda_status.message();
    EXPECT_EQ(gpu.selection.actual, pernix::execution::Domain::Cuda);
    EXPECT_TRUE(gpu.selection.transfers_required);
    EXPECT_EQ(gpu.implementation, "cuda/host-chunked/fused");
    EXPECT_EQ(gpu.transfer_strategy, pernix::runtime::HostTransferStrategy::InternalPinnedStaging);
    EXPECT_EQ(gpu_output, expected);

    request.domain.preference = pernix::execution::DomainPreference::Automatic;
    request.domain.permit_cuda_offload = true;
    std::fill(gpu_output.begin(), gpu_output.end(), 0U);
    const auto automatic = pernix::runtime::compress_host<float>(input, 1.0F, gpu_output, blocks, request, &context);
    ASSERT_TRUE(automatic) << automatic.cuda_status.message();
    EXPECT_EQ(automatic.selection.actual, pernix::execution::Domain::Cuda);
    EXPECT_EQ(automatic.selection.reason, pernix::execution::DomainSelectionReason::OptInCudaOffload);
    EXPECT_EQ(gpu_output, expected);

    pernix::cuda::PinnedHostBuffer<float> pinned_input;
    pernix::cuda::PinnedHostBuffer<std::uint8_t> pinned_output;
    pernix::cuda::PinnedHostBuffer<float> pinned_decoded;
    ASSERT_TRUE(pinned_input.reserve(values));
    ASSERT_TRUE(pinned_output.reserve(expected.size()));
    ASSERT_TRUE(pinned_decoded.reserve(values));
    std::copy(input.begin(), input.end(), pinned_input.data());
    request.domain.preference = pernix::execution::DomainPreference::CudaOnly;
    request.domain.input_memory = pernix::execution::MemoryDomain::PinnedHost;
    request.domain.output_memory = pernix::execution::MemoryDomain::PinnedHost;
    const std::span<const float> pinned_input_span{pinned_input.data(), values};
    const std::span<std::uint8_t> pinned_output_span{pinned_output.data(), expected.size()};
    const auto direct_pinned = pernix::runtime::compress_host<float>(
        pinned_input_span, 1.0F, pinned_output_span, blocks, request, &context);
    ASSERT_TRUE(direct_pinned) << direct_pinned.cuda_status.message();
    EXPECT_EQ(direct_pinned.transfer_strategy, pernix::runtime::HostTransferStrategy::CallerPinned);
    EXPECT_TRUE(std::equal(expected.begin(), expected.end(), pinned_output.data()));

    const std::span<const std::uint8_t> pinned_bytes_span{pinned_output.data(), expected.size()};
    const std::span<float> pinned_decoded_span{pinned_decoded.data(), values};
    const auto direct_pinned_decode = pernix::runtime::decompress_host<float>(
        pinned_bytes_span, 0.5F, pinned_decoded_span, blocks, true, request, &context);
    ASSERT_TRUE(direct_pinned_decode) << direct_pinned_decode.cuda_status.message();
    EXPECT_EQ(direct_pinned_decode.transfer_strategy, pernix::runtime::HostTransferStrategy::CallerPinned);

    // Automatic execution must not replace an explicitly selected CPU policy
    // with the canonical CUDA implementation.
    request.numerical_backend = pernix::StageBackend::Scalar;
    request.domain.input_memory = pernix::execution::MemoryDomain::PageableHost;
    request.domain.output_memory = pernix::execution::MemoryDomain::PageableHost;
    request.domain.preference = pernix::execution::DomainPreference::CudaOnly;
    std::fill(gpu_output.begin(), gpu_output.end(), 0xA5U);
    const auto rejected_custom_cuda = pernix::runtime::compress_host<float>(
        input, 1.0F, gpu_output, blocks, request, &context);
    EXPECT_EQ(rejected_custom_cuda.status, pernix::runtime::HostOperationStatus::SelectionFailure);
    EXPECT_EQ(rejected_custom_cuda.selection.status,
              pernix::execution::DomainSelectionStatus::CudaImplementationUnsupported);
    EXPECT_TRUE(std::all_of(gpu_output.begin(), gpu_output.end(), [](const auto value) { return value == 0xA5U; }));

    request.domain.preference = pernix::execution::DomainPreference::Automatic;
    std::fill(gpu_output.begin(), gpu_output.end(), 0U);
    const auto custom_cpu = pernix::runtime::compress_host<float>(input, 1.0F, gpu_output, blocks, request, &context);
    ASSERT_TRUE(custom_cpu) << static_cast<int>(custom_cpu.cpu_status);
    EXPECT_EQ(custom_cpu.selection.actual, pernix::execution::Domain::Cpu);
    EXPECT_EQ(custom_cpu.selection.reason, pernix::execution::DomainSelectionReason::CpuFallback);
    EXPECT_EQ(gpu_output, expected);
}

TEST(CudaDomainRuntime, DeviceResidentRequestsSelectAndEnqueueTheExistingPipeline) {
    if (!select_p4000_or_skip()) GTEST_SKIP() << "CUDA device unavailable";
    constexpr unsigned bits = 12;
    constexpr unsigned block_bytes = 64;
    constexpr std::size_t blocks = 3;
    constexpr std::size_t values_per_block = block_bytes * 8U / bits;
    constexpr std::size_t values = values_per_block * blocks;
    std::vector<float> source(values);
    for (std::size_t i = 0; i < values; ++i)
        source[i] = static_cast<float>(static_cast<int>((i * 7U) % 19U) - 9) * 0.25F;
    std::vector<std::uint8_t> expected_bytes(blocks * block_bytes);
    ASSERT_TRUE(pernix::validation::compress_oracle<float>(source, bits, block_bytes, 1.0F, expected_bytes));
    std::vector<float> expected_values(values);
    ASSERT_TRUE(pernix::validation::dequantize_oracle<float>(expected_bytes, bits, block_bytes, blocks,
                                                              0.5F, true, expected_values));

    pernix::cuda::Execution execution{};
    ASSERT_TRUE(pernix::cuda::current_execution(execution));
    pernix::cuda::DeviceBuffer<float> device_input;
    pernix::cuda::DeviceBuffer<std::uint8_t> device_bytes;
    pernix::cuda::DeviceBuffer<float> device_output;
    pernix::cuda::DeviceBuffer<std::byte> workspace;
    ASSERT_TRUE(device_input.reserve(execution.device_ordinal(), values));
    ASSERT_TRUE(device_bytes.reserve(execution.device_ordinal(), expected_bytes.size()));
    ASSERT_TRUE(device_output.reserve(execution.device_ordinal(), values));
    ASSERT_TRUE(workspace.reserve(execution.device_ordinal(), values * sizeof(std::uint32_t)));
    ASSERT_TRUE(pernix::cuda::copy_to_device(
        device_input.span(), pernix::cuda::HostSpan<const float>{source.data(), source.size()}, execution));
    ASSERT_TRUE(pernix::cuda::copy_to_device(
        device_bytes.span(), pernix::cuda::HostSpan<const std::uint8_t>{expected_bytes.data(), expected_bytes.size()},
        execution));

    pernix::runtime::HostPipelineRequest request{};
    request.domain.preference = pernix::execution::DomainPreference::Automatic;
    request.domain.input_memory = pernix::execution::MemoryDomain::CudaDevice;
    request.domain.output_memory = pernix::execution::MemoryDomain::CudaDevice;
    request.domain.cuda_device_ordinal = execution.device_ordinal();
    request.bit_width = bits;
    request.block_bytes = block_bytes;
    for (const auto strategy : {pernix::cuda::PipelineStrategy::Staged,
                                 pernix::cuda::PipelineStrategy::Fused}) {
        request.cuda_strategy = strategy;
        const auto compressed = pernix::runtime::enqueue_compress_device<float>(
            pernix::cuda::DeviceSpan<const float>{device_input.data(), values}, 1.0F,
            device_bytes.span(), workspace.span(), blocks, request, execution);
        ASSERT_TRUE(compressed) << compressed.cuda_status.message();
        EXPECT_EQ(compressed.selection.actual, pernix::execution::Domain::Cuda);
        EXPECT_EQ(compressed.selection.reason, pernix::execution::DomainSelectionReason::DeviceResident);
        EXPECT_TRUE(compressed.completion_pending);
        ASSERT_TRUE(pernix::cuda::synchronize(execution));
        std::vector<std::uint8_t> actual_bytes(blocks * block_bytes);
        ASSERT_TRUE(pernix::cuda::copy_to_host(
            pernix::cuda::HostSpan<std::uint8_t>{actual_bytes.data(), actual_bytes.size()},
            pernix::cuda::DeviceSpan<const std::uint8_t>{device_bytes.data(), device_bytes.size()}, execution));
        EXPECT_EQ(actual_bytes, expected_bytes);

        const auto decompressed = pernix::runtime::enqueue_decompress_device<float>(
            pernix::cuda::DeviceSpan<const std::uint8_t>{device_bytes.data(), device_bytes.size()}, 0.5F,
            device_output.span(), workspace.span(), blocks, true, request, execution);
        ASSERT_TRUE(decompressed) << decompressed.cuda_status.message();
        EXPECT_TRUE(decompressed.completion_pending);
        ASSERT_TRUE(pernix::cuda::synchronize(execution));
        std::vector<float> actual_values(values);
        ASSERT_TRUE(pernix::cuda::copy_to_host(
            pernix::cuda::HostSpan<float>{actual_values.data(), actual_values.size()},
            pernix::cuda::DeviceSpan<const float>{device_output.data(), device_output.size()}, execution));
        EXPECT_EQ(actual_values, expected_values);
    }
}

}  // namespace
