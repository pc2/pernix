#include <pernix/execution_domain.hpp>
#include <pernix/detail/chunk_plan.hpp>

#include <gtest/gtest.h>

#include <cstddef>
#include <limits>

namespace {

using pernix::execution::Domain;
using pernix::execution::DomainPreference;
using pernix::execution::DomainRequest;
using pernix::execution::DomainSelectionReason;
using pernix::execution::DomainSelectionStatus;
using pernix::execution::MemoryDomain;

TEST(ExecutionDomainSelection, HostRequestsRemainCpuByDefault) {
    DomainRequest request{};
    request.preference = DomainPreference::Automatic;
    request.cuda_compiled = true;
    request.cuda_runtime_available = true;
    request.cuda_device_available = true;
    request.cuda_compatible = true;
    const auto selected = pernix::execution::select_domain(request);
    ASSERT_TRUE(selected);
    EXPECT_EQ(selected.actual, Domain::Cpu);
    EXPECT_EQ(selected.reason, DomainSelectionReason::HostDefault);
    EXPECT_FALSE(selected.transfers_required);
}

TEST(ExecutionDomainSelection, HostOffloadRequiresExplicitOptInAndTransfers) {
    DomainRequest request{};
    request.preference = DomainPreference::Automatic;
    request.cuda_compiled = request.cuda_runtime_available = request.cuda_device_available = request.cuda_compatible = true;
    request.permit_cuda_offload = true;
    auto selected = pernix::execution::select_domain(request);
    EXPECT_EQ(selected.actual, Domain::Cpu);
    EXPECT_EQ(selected.reason, DomainSelectionReason::CpuFallback);
    EXPECT_EQ(selected.cuda_fallback_status, DomainSelectionStatus::TransferNotPermitted);
    request.permit_transfers = true;
    selected = pernix::execution::select_domain(request);
    ASSERT_TRUE(selected);
    EXPECT_EQ(selected.actual, Domain::Cuda);
    EXPECT_EQ(selected.reason, DomainSelectionReason::OptInCudaOffload);
    EXPECT_TRUE(selected.transfers_required);
}

TEST(ExecutionDomainSelection, OptInCanReportCpuFallbackWithoutLosingCudaFailureReason) {
    DomainRequest request{};
    request.preference = DomainPreference::Automatic;
    request.cuda_compiled = request.cuda_runtime_available = request.cuda_device_available = true;
    request.cuda_compatible = false;
    request.permit_cuda_offload = request.permit_transfers = true;
    const auto selected = pernix::execution::select_domain(request);
    ASSERT_TRUE(selected);
    EXPECT_EQ(selected.preference, DomainPreference::Automatic);
    EXPECT_EQ(selected.requested, Domain::Cuda);
    EXPECT_EQ(selected.actual, Domain::Cpu);
    EXPECT_EQ(selected.reason, DomainSelectionReason::CpuFallback);
    EXPECT_EQ(selected.cuda_fallback_status, DomainSelectionStatus::CudaImplementationUnsupported);
    EXPECT_FALSE(selected.transfers_required);
}

TEST(ExecutionDomainSelection, DeviceResidentRequestsCannotFallBackToCpu) {
    DomainRequest request{};
    request.preference = DomainPreference::Automatic;
    request.input_memory = MemoryDomain::CudaDevice;
    request.output_memory = MemoryDomain::CudaDevice;
    request.cpu_compatible = true;
    const auto selected = pernix::execution::select_domain(request);
    EXPECT_EQ(selected.status, DomainSelectionStatus::CudaNotCompiled);
    EXPECT_EQ(selected.actual, Domain::Cuda);
    EXPECT_EQ(selected.reason, DomainSelectionReason::DeviceResident);
}

TEST(ExecutionDomainSelection, MixedMemoryRequiresTransferPermission) {
    DomainRequest request{};
    request.preference = DomainPreference::CudaOnly;
    request.input_memory = MemoryDomain::PageableHost;
    request.output_memory = MemoryDomain::CudaDevice;
    request.cuda_compiled = request.cuda_runtime_available = request.cuda_device_available = request.cuda_compatible = true;
    auto selected = pernix::execution::select_domain(request);
    EXPECT_EQ(selected.status, DomainSelectionStatus::TransferNotPermitted);
    request.permit_transfers = true;
    selected = pernix::execution::select_domain(request);
    ASSERT_TRUE(selected);
    EXPECT_TRUE(selected.transfers_required);
}

TEST(ExecutionDomainSelection, ExplicitCpuRejectsDeviceMemory) {
    DomainRequest request{};
    request.preference = DomainPreference::CpuOnly;
    request.input_memory = MemoryDomain::CudaDevice;
    const auto selected = pernix::execution::select_domain(request);
    EXPECT_EQ(selected.status, DomainSelectionStatus::CpuUnsupported);
}

TEST(ChunkPlan, ComputesBoundedWholeBlockChunksAndFinalRemainder) {
    pernix::detail::ChunkPlanRequest request{};
    request.operation = pernix::detail::ChunkOperation::Compress;
    request.bit_width = 12;
    request.block_bytes = 64;
    request.element_bytes = sizeof(float);
    request.total_codec_blocks = 11;
    request.target_uncompressed_bytes = 672;
    request.device_memory_budget = 128 * 1024;
    request.pinned_memory_budget = 128 * 1024;
    request.slots = 2;
    request.staged = true;
    const auto plan = pernix::detail::plan_codec_chunks(request);
    ASSERT_TRUE(plan.ok());
    EXPECT_EQ(plan.chunk_count, 3U);
    EXPECT_EQ(plan.blocks_in_chunk(0, request.total_codec_blocks), 4U);
    EXPECT_EQ(plan.first_block(1), 4U);
    EXPECT_EQ(plan.blocks_in_chunk(2, request.total_codec_blocks), 3U);
    EXPECT_LE(plan.total_device_bytes, request.device_memory_budget);
    EXPECT_LE(plan.total_pinned_bytes, request.pinned_memory_budget);
    EXPECT_GT(plan.device_bytes_per_slot, plan.pinned_bytes_per_slot);
}

TEST(ChunkPlan, ZeroWorkNeedsNoMemoryBudget) {
    pernix::detail::ChunkPlanRequest request{};
    request.bit_width = 8;
    request.block_bytes = 64;
    request.element_bytes = sizeof(double);
    request.total_codec_blocks = 0;
    request.target_uncompressed_bytes = 0;
    request.slots = 1;
    const auto plan = pernix::detail::plan_codec_chunks(request);
    ASSERT_TRUE(plan.ok());
    EXPECT_EQ(plan.chunk_count, 0U);
    EXPECT_EQ(plan.total_device_bytes, 0U);
}

TEST(ChunkPlan, RejectsBudgetThatCannotHoldOneCodecBlockPerSlot) {
    pernix::detail::ChunkPlanRequest request{};
    request.bit_width = 8;
    request.block_bytes = 64;
    request.element_bytes = sizeof(float);
    request.total_codec_blocks = 1;
    request.target_uncompressed_bytes = 1024;
    request.device_memory_budget = 1;
    request.pinned_memory_budget = 1024;
    const auto plan = pernix::detail::plan_codec_chunks(request);
    EXPECT_EQ(plan.error, pernix::detail::ChunkPlanError::BudgetTooSmall);
}

TEST(ChunkPlan, DetectsSizeOverflowAndInvalidSlotCount) {
    pernix::detail::ChunkPlanRequest request{};
    request.bit_width = 1;
    request.block_bytes = 64;
    request.element_bytes = std::numeric_limits<std::size_t>::max();
    request.total_codec_blocks = 1;
    request.target_uncompressed_bytes = 1;
    request.device_memory_budget = std::numeric_limits<std::size_t>::max();
    request.pinned_memory_budget = std::numeric_limits<std::size_t>::max();
    EXPECT_EQ(pernix::detail::plan_codec_chunks(request).error, pernix::detail::ChunkPlanError::ArithmeticOverflow);
    request.element_bytes = sizeof(float);
    request.slots = 5;
    EXPECT_EQ(pernix::detail::plan_codec_chunks(request).error, pernix::detail::ChunkPlanError::InvalidConfiguration);
}

}  // namespace
