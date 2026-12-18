#ifndef PERNIX_CUDA_HOST_PIPELINE_HPP
#define PERNIX_CUDA_HOST_PIPELINE_HPP

#include <pernix/cuda/pipeline.hpp>
#include <pernix/cuda/resources.hpp>
#include <pernix/detail/chunk_plan.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

namespace pernix::cuda {

struct HostPipelineConfig {
    int device_ordinal{};
    unsigned bit_width{};
    unsigned block_bytes{};
    PipelineStrategy strategy{PipelineStrategy::Fused};
    std::size_t target_chunk_uncompressed_bytes{4U * 1024U * 1024U};
    std::size_t device_memory_budget_bytes{256U * 1024U * 1024U};
    std::size_t pinned_memory_budget_bytes{256U * 1024U * 1024U};
    std::size_t device_memory_reserve_bytes{256U * 1024U * 1024U};
    unsigned stream_count{1};
};

struct HostPipelineInfo {
    int device_ordinal{-1};
    std::size_t max_codec_blocks_per_chunk{};
    std::size_t device_bytes_per_slot{};
    std::size_t pinned_bytes_per_slot{};
    std::size_t total_device_bytes{};
    std::size_t total_pinned_bytes{};
    unsigned stream_count{};
    int async_engine_count{};
    bool concurrent_kernels{};
    PipelineStrategy strategy{PipelineStrategy::Fused};
};

// Reusable host-to-host CUDA execution context. Pageable input is copied into
// bounded pinned staging, then each chunk queues H2D, the existing staged or
// fused device pipeline, and D2H in one nonblocking stream. Two streams use
// independent device and pinned slots. The context is single-caller; distinct
// contexts may execute concurrently when the caller provides independent data.
template <typename FloatT>
class HostPipelineContext {
    static_assert(std::is_same_v<FloatT, float> || std::is_same_v<FloatT, double>);
public:
    HostPipelineContext() noexcept = default;
    ~HostPipelineContext() { static_cast<void>(reset()); }
    HostPipelineContext(const HostPipelineContext&) = delete;
    HostPipelineContext& operator=(const HostPipelineContext&) = delete;
    HostPipelineContext(HostPipelineContext&& other) noexcept { take(other); }
    HostPipelineContext& operator=(HostPipelineContext&& other) noexcept {
        if (this != &other) {
            static_cast<void>(reset());
            take(other);
        }
        return *this;
    }

    [[nodiscard]] Status create(const HostPipelineConfig& config) noexcept {
        if (initialized_ || config.device_ordinal < 0 || config.bit_width == 0 || config.bit_width > 32 ||
            !detail::valid_block_bytes(config.block_bytes) ||
            (config.strategy != PipelineStrategy::Staged && config.strategy != PipelineStrategy::Fused) ||
            (config.stream_count != 1 && config.stream_count != 2) || config.target_chunk_uncompressed_bytes == 0)
            return {StatusCode::InvalidArgument, cudaSuccess};

        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        int previous = -1;
        bool changed = false;
        auto status = resource_detail::enter_device(config.device_ordinal, previous, changed);
        if (!status) return status;
        auto error = cudaMemGetInfo(&free_bytes, &total_bytes);
        if (error != cudaSuccess) status = {StatusCode::RuntimeFailure, error};
        if (status && free_bytes <= config.device_memory_reserve_bytes)
            status = {StatusCode::MemoryBudgetExceeded, cudaErrorMemoryAllocation};
        if (!status) return resource_detail::leave_device(previous, changed, status);

        cudaDeviceProp native{};
        error = cudaGetDeviceProperties(&native, config.device_ordinal);
        if (error != cudaSuccess) status = {StatusCode::DeviceUnavailable, error};
        if (!status) return resource_detail::leave_device(previous, changed, status);

        auto effective_device_budget = std::min(config.device_memory_budget_bytes,
                                                 free_bytes - config.device_memory_reserve_bytes);
        pernix::detail::ChunkPlanRequest plan_request{};
        plan_request.operation = pernix::detail::ChunkOperation::Compress;
        plan_request.bit_width = config.bit_width;
        plan_request.block_bytes = config.block_bytes;
        plan_request.element_bytes = sizeof(FloatT);
        plan_request.total_codec_blocks = std::numeric_limits<std::size_t>::max();
        plan_request.target_uncompressed_bytes = config.target_chunk_uncompressed_bytes;
        plan_request.device_memory_budget = effective_device_budget;
        plan_request.pinned_memory_budget = config.pinned_memory_budget_bytes;
        plan_request.slots = config.stream_count;
        plan_request.staged = config.strategy == PipelineStrategy::Staged;
        const auto plan = pernix::detail::plan_codec_chunks(plan_request);
        if (!plan.ok()) {
            status = {plan.error == pernix::detail::ChunkPlanError::BudgetTooSmall ? StatusCode::MemoryBudgetExceeded
                                                                                   : StatusCode::InvalidArgument,
                      cudaSuccess};
            return resource_detail::leave_device(previous, changed, status);
        }

        HostPipelineContext candidate;
        candidate.config_ = config;
        candidate.info_ = {config.device_ordinal, plan.max_codec_blocks_per_chunk,
                           plan.device_bytes_per_slot, plan.pinned_bytes_per_slot,
                           plan.total_device_bytes, plan.total_pinned_bytes,
                           config.stream_count, native.asyncEngineCount, native.concurrentKernels != 0,
                           config.strategy};
        candidate.values_per_codec_block_ = plan.values_per_codec_block;
        candidate.initialized_ = true;
        std::size_t max_values = 0;
        std::size_t max_packed = 0;
        std::size_t max_workspace = 0;
        if (!checked_multiply(plan.max_codec_blocks_per_chunk, plan.values_per_codec_block, max_values) ||
            !checked_multiply(plan.max_codec_blocks_per_chunk, config.block_bytes, max_packed) ||
            (config.strategy == PipelineStrategy::Staged &&
             !checked_multiply(max_values, sizeof(std::uint32_t), max_workspace))) {
            status = {StatusCode::InvalidArgument, cudaSuccess};
            static_cast<void>(candidate.reset());
            return resource_detail::leave_device(previous, changed, status);
        }

        for (unsigned index = 0; index < config.stream_count; ++index) {
            auto& slot = candidate.slots_[index];
            if (!(status = slot.stream.create(config.device_ordinal)) ||
                !(status = current_execution(slot.execution, slot.stream.get())) ||
                !(status = slot.completion.create(config.device_ordinal)) ||
                !(status = slot.device_floats.reserve(config.device_ordinal, max_values)) ||
                !(status = slot.device_bytes.reserve(config.device_ordinal, max_packed)) ||
                !(status = slot.device_workspace.reserve(config.device_ordinal, max_workspace)) ||
                !(status = slot.pinned_floats.reserve(max_values)) ||
                !(status = slot.pinned_bytes.reserve(max_packed))) {
                static_cast<void>(candidate.reset());
                return resource_detail::leave_device(previous, changed, status);
            }
        }
        status = resource_detail::leave_device(previous, changed, status);
        if (!status) {
            static_cast<void>(candidate.reset());
            return status;
        }
        *this = std::move(candidate);
        return {};
    }

    // Blocking pageable-host convenience path. It includes CPU staging copies,
    // H2D, codec execution, D2H, and output staging copies. Chunks never split a
    // codec block. With two slots, separate streams may overlap eligible work.
    [[nodiscard]] Status compress(HostSpan<const FloatT> input, HostSpan<std::uint8_t> output,
                                  const std::size_t blocks, const FloatT inverse_scale,
                                  const RoundingMode rounding = RoundingMode::NearestEven) noexcept {
        if (!initialized_) return {StatusCode::InvalidArgument, cudaSuccess};
        resource_detail::DeviceScope device_scope(config_.device_ordinal);
        if (!device_scope.status()) return device_scope.status();
        std::size_t value_count = 0;
        std::size_t packed_bytes = 0;
        auto status = validate_host_request(input.data(), input.size(), output.data(), output.size(), blocks,
                                           true, value_count, packed_bytes);
        if (!status) return status;
        if (!valid_scale_host(inverse_scale) || !detail::valid_rounding(rounding))
            return {StatusCode::InvalidArgument, cudaSuccess};
        if (blocks == 0) return {};
        if (host_ranges_overlap(input.data(), value_count * sizeof(FloatT), output.data(), packed_bytes))
            return {StatusCode::InvalidArgument, cudaSuccess};

        for (std::size_t first = 0, chunk = 0; first < blocks; ++chunk) {
            auto& slot = slots_[chunk % config_.stream_count];
            status = retire_internal_slot(slot, output.data());
            if (!status) {
                drain_slots();
                return status;
            }
            const auto chunk_blocks = std::min(info_.max_codec_blocks_per_chunk, blocks - first);
            const auto values = chunk_blocks * values_per_codec_block_;
            const auto packed = chunk_blocks * config_.block_bytes;
            const auto value_offset = first * values_per_codec_block_;
            const auto byte_offset = first * config_.block_bytes;
            std::memcpy(slot.pinned_floats.data(), input.data() + value_offset, values * sizeof(FloatT));
            status = copy_to_device_async(DeviceSpan<FloatT>{slot.device_floats.data(), values},
                                          PinnedHostSpan<const FloatT>{slot.pinned_floats.data(), values}, slot.execution);
            if (status) {
                status = RuntimePipeline<FloatT>::compress(
                    DeviceSpan<const FloatT>{slot.device_floats.data(), values}, inverse_scale,
                    DeviceSpan<std::uint8_t>{slot.device_bytes.data(), packed},
                    slot.device_workspace.span(), config_.bit_width, config_.block_bytes, chunk_blocks,
                    slot.execution, rounding, config_.strategy);
            }
            if (status) {
                status = copy_to_host_async(PinnedHostSpan<std::uint8_t>{slot.pinned_bytes.data(), packed},
                                            DeviceSpan<const std::uint8_t>{slot.device_bytes.data(), packed}, slot.execution);
            }
            if (status) status = slot.completion.record(slot.stream.get());
            if (!status) {
                static_cast<void>(slot.stream.synchronize());
                drain_slots();
                return status;
            }
            slot.pending = true;
            slot.external_pending = false;
            slot.pending_compress = true;
            slot.pending_output_offset = byte_offset;
            slot.pending_output_bytes = packed;
            first += chunk_blocks;
        }
        for (unsigned index = 0; index < config_.stream_count; ++index) {
            status = retire_internal_slot(slots_[index], output.data());
            if (!status) {
                drain_slots();
                return status;
            }
        }
        return device_scope.finish({});
    }

    [[nodiscard]] Status decompress(HostSpan<const std::uint8_t> input, HostSpan<FloatT> output,
                                    const std::size_t blocks, const FloatT scale, const bool signed_values,
                                    const RoundingMode rounding = RoundingMode::NearestEven) noexcept {
        if (!initialized_) return {StatusCode::InvalidArgument, cudaSuccess};
        resource_detail::DeviceScope device_scope(config_.device_ordinal);
        if (!device_scope.status()) return device_scope.status();
        std::size_t value_count = 0;
        std::size_t packed_bytes = 0;
        auto status = validate_host_request(input.data(), input.size(), output.data(), output.size(), blocks,
                                           false, value_count, packed_bytes);
        if (!status) return status;
        if (!valid_scale_host(scale) || !detail::valid_rounding(rounding))
            return {StatusCode::InvalidArgument, cudaSuccess};
        if (blocks == 0) return {};
        if (host_ranges_overlap(input.data(), packed_bytes, output.data(), value_count * sizeof(FloatT)))
            return {StatusCode::InvalidArgument, cudaSuccess};

        for (std::size_t first = 0, chunk = 0; first < blocks; ++chunk) {
            auto& slot = slots_[chunk % config_.stream_count];
            status = retire_internal_slot(slot, output.data());
            if (!status) {
                drain_slots();
                return status;
            }
            const auto chunk_blocks = std::min(info_.max_codec_blocks_per_chunk, blocks - first);
            const auto values = chunk_blocks * values_per_codec_block_;
            const auto packed = chunk_blocks * config_.block_bytes;
            const auto value_offset = first * values_per_codec_block_;
            const auto byte_offset = first * config_.block_bytes;
            std::memcpy(slot.pinned_bytes.data(), input.data() + byte_offset, packed);
            status = copy_to_device_async(DeviceSpan<std::uint8_t>{slot.device_bytes.data(), packed},
                                          PinnedHostSpan<const std::uint8_t>{slot.pinned_bytes.data(), packed}, slot.execution);
            if (status) {
                status = RuntimePipeline<FloatT>::decompress(
                    DeviceSpan<const std::uint8_t>{slot.device_bytes.data(), packed}, scale,
                    DeviceSpan<FloatT>{slot.device_floats.data(), values}, slot.device_workspace.span(),
                    config_.bit_width, config_.block_bytes, chunk_blocks, signed_values,
                    slot.execution, rounding, config_.strategy);
            }
            if (status) {
                status = copy_to_host_async(PinnedHostSpan<FloatT>{slot.pinned_floats.data(), values},
                                            DeviceSpan<const FloatT>{slot.device_floats.data(), values}, slot.execution);
            }
            if (status) status = slot.completion.record(slot.stream.get());
            if (!status) {
                static_cast<void>(slot.stream.synchronize());
                drain_slots();
                return status;
            }
            slot.pending = true;
            slot.external_pending = false;
            slot.pending_compress = false;
            slot.pending_output_offset = value_offset * sizeof(FloatT);
            slot.pending_output_bytes = values * sizeof(FloatT);
            first += chunk_blocks;
        }
        for (unsigned index = 0; index < config_.stream_count; ++index) {
            status = retire_internal_slot(slots_[index], output.data());
            if (!status) {
                drain_slots();
                return status;
            }
        }
        return device_scope.finish({});
    }

    // Pageable host input is copied synchronously in bounded codec-block
    // chunks before the final device operation is enqueued. The caller may
    // reuse the host input after this returns, but must keep the device output
    // alive until wait() succeeds.
    [[nodiscard]] Status enqueue_compress_pageable_to_device(HostSpan<const FloatT> input,
                                                             DeviceSpan<std::uint8_t> output,
                                                             const std::size_t blocks,
                                                             const FloatT inverse_scale,
                                                             const RoundingMode rounding = RoundingMode::NearestEven) noexcept {
        return enqueue_pageable_to_device(true, input.data(), input.size(), output.data(), output.size(),
                                          blocks, inverse_scale, false, rounding);
    }

    [[nodiscard]] Status enqueue_decompress_pageable_to_device(HostSpan<const std::uint8_t> input,
                                                               DeviceSpan<FloatT> output,
                                                               const std::size_t blocks, const FloatT scale,
                                                               const bool signed_values,
                                                               const RoundingMode rounding = RoundingMode::NearestEven) noexcept {
        return enqueue_pageable_to_device(false, input.data(), input.size(), output.data(), output.size(),
                                          blocks, scale, signed_values, rounding);
    }

    // Blocking pageable-output counterparts. Input spans must refer to device
    // allocations on config().device_ordinal and be ready for the context
    // stream; callers using another stream must establish an event dependency
    // before calling these methods.
    [[nodiscard]] Status compress_device_to_host(DeviceSpan<const FloatT> input,
                                                 HostSpan<std::uint8_t> output,
                                                 const std::size_t blocks, const FloatT inverse_scale,
                                                 const RoundingMode rounding = RoundingMode::NearestEven) noexcept {
        return device_to_pageable(true, input.data(), input.size(), output.data(), output.size(),
                                  blocks, inverse_scale, false, rounding);
    }

    [[nodiscard]] Status decompress_device_to_host(DeviceSpan<const std::uint8_t> input,
                                                   HostSpan<FloatT> output,
                                                   const std::size_t blocks, const FloatT scale,
                                                   const bool signed_values,
                                                   const RoundingMode rounding = RoundingMode::NearestEven) noexcept {
        return device_to_pageable(false, input.data(), input.size(), output.data(), output.size(),
                                  blocks, scale, signed_values, rounding);
    }

    // Asynchronous calls use caller-owned pinned buffers directly and may cover
    // multiple bounded chunks. The caller must keep both spans valid and avoid
    // modifying them until wait() succeeds. The context and its resources also
    // remain live through completion.
    [[nodiscard]] Status enqueue_compress(PinnedHostSpan<const FloatT> input,
                                          PinnedHostSpan<std::uint8_t> output,
                                          const std::size_t blocks, const FloatT inverse_scale,
                                          const RoundingMode rounding = RoundingMode::NearestEven) noexcept {
        return enqueue_chunks(true, input.data(), input.size(), output.data(), output.size(), blocks,
                             inverse_scale, false, rounding);
    }

    [[nodiscard]] Status enqueue_decompress(PinnedHostSpan<const std::uint8_t> input,
                                            PinnedHostSpan<FloatT> output,
                                            const std::size_t blocks, const FloatT scale,
                                            const bool signed_values,
                                            const RoundingMode rounding = RoundingMode::NearestEven) noexcept {
        return enqueue_chunks(false, input.data(), input.size(), output.data(), output.size(), blocks,
                             scale, signed_values, rounding);
    }

    // Pinned-host/device overloads keep the requested output in its declared
    // memory domain. Device spans must refer to allocations on config().device_ordinal
    // and remain alive through wait(); pinned spans have the same lifetime rule.
    [[nodiscard]] Status enqueue_compress(PinnedHostSpan<const FloatT> input,
                                          DeviceSpan<std::uint8_t> output,
                                          const std::size_t blocks, const FloatT inverse_scale,
                                          const RoundingMode rounding = RoundingMode::NearestEven) noexcept {
        return enqueue_host_to_device(true, input.data(), input.size(), output.data(), output.size(),
                                      blocks, inverse_scale, false, rounding);
    }

    [[nodiscard]] Status enqueue_decompress(PinnedHostSpan<const std::uint8_t> input,
                                            DeviceSpan<FloatT> output, const std::size_t blocks,
                                            const FloatT scale, const bool signed_values,
                                            const RoundingMode rounding = RoundingMode::NearestEven) noexcept {
        return enqueue_host_to_device(false, input.data(), input.size(), output.data(), output.size(),
                                      blocks, scale, signed_values, rounding);
    }

    [[nodiscard]] Status enqueue_compress(DeviceSpan<const FloatT> input,
                                          PinnedHostSpan<std::uint8_t> output,
                                          const std::size_t blocks, const FloatT inverse_scale,
                                          const RoundingMode rounding = RoundingMode::NearestEven) noexcept {
        return enqueue_device_to_host(true, input.data(), input.size(), output.data(), output.size(),
                                      blocks, inverse_scale, false, rounding);
    }

    [[nodiscard]] Status enqueue_decompress(DeviceSpan<const std::uint8_t> input,
                                            PinnedHostSpan<FloatT> output, const std::size_t blocks,
                                            const FloatT scale, const bool signed_values,
                                            const RoundingMode rounding = RoundingMode::NearestEven) noexcept {
        return enqueue_device_to_host(false, input.data(), input.size(), output.data(), output.size(),
                                      blocks, scale, signed_values, rounding);
    }

    [[nodiscard]] Status query() noexcept {
        if (!initialized_) return {StatusCode::InvalidArgument, cudaSuccess};
        for (unsigned index = 0; index < config_.stream_count; ++index) {
            auto& slot = slots_[index];
            if (!slot.pending) continue;
            const auto status = slot.completion.query();
            if (status.code != StatusCode::OperationPending) {
                slot.pending = false;
                slot.external_pending = false;
            }
            if (!status) return status;
        }
        return {};
    }

    [[nodiscard]] Status wait() noexcept {
        if (!initialized_) return {StatusCode::InvalidArgument, cudaSuccess};
        Status first_error{};
        for (unsigned index = 0; index < config_.stream_count; ++index) {
            auto& slot = slots_[index];
            if (!slot.pending) continue;
            const auto status = slot.completion.wait();
            slot.pending = false;
            slot.external_pending = false;
            slot.pending_compress = false;
            if (!status && first_error) first_error = status;
        }
        return first_error;
    }

    [[nodiscard]] Status reset() noexcept {
        Status first_error{};
        for (auto& slot : slots_) {
            const auto stream_status = slot.stream.close();
            if (!stream_status && first_error) first_error = stream_status;
            slot.pending = false;
            slot.external_pending = false;
            slot.pending_compress = false;
            for (const auto status : {slot.device_floats.reset(), slot.device_bytes.reset(),
                                      slot.device_workspace.reset(), slot.pinned_floats.reset(),
                                      slot.pinned_bytes.reset(), slot.completion.reset()}) {
                if (!status && first_error) first_error = status;
            }
            slot.execution = {};
        }
        initialized_ = false;
        config_ = {};
        info_ = {};
        values_per_codec_block_ = 0;
        return first_error;
    }

    [[nodiscard]] bool initialized() const noexcept { return initialized_; }
    [[nodiscard]] const HostPipelineInfo& info() const noexcept { return info_; }
    [[nodiscard]] const HostPipelineConfig& config() const noexcept { return config_; }
    [[nodiscard]] std::size_t values_per_codec_block() const noexcept { return values_per_codec_block_; }

private:
    struct Slot {
        DeviceBuffer<FloatT> device_floats;
        DeviceBuffer<std::uint8_t> device_bytes;
        DeviceBuffer<std::byte> device_workspace;
        PinnedHostBuffer<FloatT> pinned_floats;
        PinnedHostBuffer<std::uint8_t> pinned_bytes;
        OwnedStream stream;
        CompletionEvent completion;
        Execution execution;
        bool pending{};
        bool external_pending{};
        bool pending_compress{};
        std::size_t pending_output_offset{};
        std::size_t pending_output_bytes{};
    };

    static bool checked_multiply(const std::size_t a, const std::size_t b, std::size_t& out) noexcept {
        if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) return false;
        out = a * b;
        return true;
    }
    static bool valid_scale_host(const FloatT value) noexcept {
        return std::isfinite(value) && value > FloatT{0};
    }
    static bool host_ranges_overlap(const void* first, const std::size_t first_bytes,
                                    const void* second, const std::size_t second_bytes) noexcept {
        if (first_bytes == 0 || second_bytes == 0 || first == nullptr || second == nullptr) return false;
        const auto a = reinterpret_cast<std::uintptr_t>(first);
        const auto b = reinterpret_cast<std::uintptr_t>(second);
        if (first_bytes > std::numeric_limits<std::uintptr_t>::max() - a ||
            second_bytes > std::numeric_limits<std::uintptr_t>::max() - b) return true;
        return a < b + second_bytes && b < a + first_bytes;
    }

    Status validate_host_request(const void* input, const std::size_t input_count,
                                 const void* output, const std::size_t output_count,
                                 const std::size_t blocks, const bool compressing, std::size_t& values,
                                 std::size_t& packed) const noexcept {
        if (!initialized_) return {StatusCode::InvalidArgument, cudaSuccess};
        if (!checked_multiply(blocks, values_per_codec_block_, values) ||
            !checked_multiply(blocks, config_.block_bytes, packed))
            return {StatusCode::InvalidArgument, cudaSuccess};
        std::size_t floating_bytes = 0;
        if (!checked_multiply(values, sizeof(FloatT), floating_bytes))
            return {StatusCode::InvalidArgument, cudaSuccess};
        const auto required_input = compressing ? values : packed;
        const auto required_output = compressing ? packed : values;
        if (input_count < required_input || output_count < required_output)
            return {StatusCode::BufferTooSmall, cudaSuccess};
        if (blocks != 0 && (input == nullptr || output == nullptr))
            return {StatusCode::InvalidArgument, cudaSuccess};
        return {};
    }

    Status retire_internal_slot(Slot& slot, void* output) noexcept {
        if (!slot.pending) return {};
        const auto status = slot.completion.wait();
        slot.pending = false;
        if (!status) return status;
        if (slot.external_pending) {
            slot.external_pending = false;
            slot.pending_compress = false;
            return {};
        }
        auto* destination = static_cast<std::byte*>(output) + slot.pending_output_offset;
        if (slot.pending_compress) {
            std::memcpy(destination, slot.pinned_bytes.data(), slot.pending_output_bytes);
        } else {
            std::memcpy(destination, slot.pinned_floats.data(), slot.pending_output_bytes);
        }
        return {};
    }

    void drain_slots() noexcept {
        for (unsigned index = 0; index < config_.stream_count; ++index) {
            auto& slot = slots_[index];
            if (slot.pending) {
                static_cast<void>(slot.completion.wait());
                slot.pending = false;
                slot.external_pending = false;
                slot.pending_compress = false;
            } else {
                static_cast<void>(slot.stream.synchronize());
            }
        }
    }

    template <typename InputT, typename OutputT>
    Status enqueue_chunks(const bool compressing, const InputT* input, const std::size_t input_count,
                          OutputT* output, const std::size_t output_count, const std::size_t blocks,
                          const FloatT scale, const bool signed_values, const RoundingMode rounding) noexcept {
        if (!initialized_) return {StatusCode::InvalidArgument, cudaSuccess};
        resource_detail::DeviceScope device_scope(config_.device_ordinal);
        if (!device_scope.status()) return device_scope.status();
        std::size_t values = 0;
        std::size_t packed = 0;
        if (!checked_multiply(blocks, values_per_codec_block_, values) ||
            !checked_multiply(blocks, config_.block_bytes, packed)) return {StatusCode::InvalidArgument, cudaSuccess};
        std::size_t floating_bytes = 0;
        if (!checked_multiply(values, sizeof(FloatT), floating_bytes)) return {StatusCode::InvalidArgument, cudaSuccess};
        const std::size_t required_input = compressing ? values : packed;
        const std::size_t required_output = compressing ? packed : values;
        if (input_count < required_input || output_count < required_output)
            return {StatusCode::BufferTooSmall, cudaSuccess};
        if (!detail::valid_rounding(rounding) || !valid_scale_host(scale))
            return {StatusCode::InvalidArgument, cudaSuccess};
        if (blocks == 0) return {};
        if (input == nullptr || output == nullptr) return {StatusCode::InvalidArgument, cudaSuccess};
        const auto input_bytes = compressing ? floating_bytes : packed;
        const auto output_bytes = compressing ? packed : floating_bytes;
        if (host_ranges_overlap(input, input_bytes, output, output_bytes))
            return {StatusCode::InvalidArgument, cudaSuccess};

        auto& slot = slots_[0];
        if (slot.pending) {
            const auto query_status = slot.completion.query();
            if (query_status.code == StatusCode::OperationPending) return query_status;
            slot.pending = false;
            slot.external_pending = false;
            slot.pending_compress = false;
            if (!query_status) return query_status;
        }
        Status status{};
        for (std::size_t first_block = 0; first_block < blocks;) {
            const auto chunk_blocks = std::min(info_.max_codec_blocks_per_chunk, blocks - first_block);
            const auto chunk_values = chunk_blocks * values_per_codec_block_;
            const auto chunk_packed = chunk_blocks * config_.block_bytes;
            const auto value_offset = first_block * values_per_codec_block_;
            const auto byte_offset = first_block * config_.block_bytes;
            if (compressing) {
                status = copy_to_device_async(DeviceSpan<FloatT>{slot.device_floats.data(), chunk_values},
                    PinnedHostSpan<const FloatT>{reinterpret_cast<const FloatT*>(input) + value_offset,
                                                 chunk_values}, slot.execution);
                if (status) status = RuntimePipeline<FloatT>::compress(
                    DeviceSpan<const FloatT>{slot.device_floats.data(), chunk_values}, scale,
                    DeviceSpan<std::uint8_t>{slot.device_bytes.data(), chunk_packed}, slot.device_workspace.span(),
                    config_.bit_width, config_.block_bytes, chunk_blocks, slot.execution, rounding, config_.strategy);
                if (status) status = copy_to_host_async(
                    PinnedHostSpan<std::uint8_t>{reinterpret_cast<std::uint8_t*>(output) + byte_offset,
                                                 chunk_packed},
                    DeviceSpan<const std::uint8_t>{slot.device_bytes.data(), chunk_packed}, slot.execution);
            } else {
                status = copy_to_device_async(DeviceSpan<std::uint8_t>{slot.device_bytes.data(), chunk_packed},
                    PinnedHostSpan<const std::uint8_t>{reinterpret_cast<const std::uint8_t*>(input) + byte_offset,
                                                       chunk_packed}, slot.execution);
                if (status) status = RuntimePipeline<FloatT>::decompress(
                    DeviceSpan<const std::uint8_t>{slot.device_bytes.data(), chunk_packed}, scale,
                    DeviceSpan<FloatT>{slot.device_floats.data(), chunk_values}, slot.device_workspace.span(),
                    config_.bit_width, config_.block_bytes, chunk_blocks, signed_values,
                    slot.execution, rounding, config_.strategy);
                if (status) status = copy_to_host_async(
                    PinnedHostSpan<FloatT>{reinterpret_cast<FloatT*>(output) + value_offset, chunk_values},
                    DeviceSpan<const FloatT>{slot.device_floats.data(), chunk_values}, slot.execution);
            }
            if (!status) {
                static_cast<void>(slot.stream.synchronize());
                return status;
            }
            first_block += chunk_blocks;
        }
        if (status) status = slot.completion.record(slot.stream.get());
        if (!status) {
            static_cast<void>(slot.stream.synchronize());
            return status;
        }
        slot.pending = true;
        slot.external_pending = true;
        return device_scope.finish({});
    }

    Status prepare_async_slot(Slot& slot) noexcept {
        if (!slot.pending) return {};
        const auto status = slot.completion.query();
        if (status.code == StatusCode::OperationPending) return status;
        slot.pending = false;
        slot.external_pending = false;
        slot.pending_compress = false;
        return status;
    }

    template <typename HostInputT, typename DeviceOutputT>
    Status enqueue_pageable_to_device(const bool compressing, const HostInputT* input,
                                      const std::size_t input_count, DeviceOutputT* output,
                                      const std::size_t output_count, const std::size_t blocks,
                                      const FloatT scale, const bool signed_values,
                                      const RoundingMode rounding) noexcept {
        if (!initialized_) return {StatusCode::InvalidArgument, cudaSuccess};
        resource_detail::DeviceScope device_scope(config_.device_ordinal);
        if (!device_scope.status()) return device_scope.status();
        std::size_t values = 0;
        std::size_t packed = 0;
        if (!checked_multiply(blocks, values_per_codec_block_, values) ||
            !checked_multiply(blocks, config_.block_bytes, packed))
            return {StatusCode::InvalidArgument, cudaSuccess};
        if (input_count < (compressing ? values : packed) ||
            output_count < (compressing ? packed : values))
            return {StatusCode::BufferTooSmall, cudaSuccess};
        if (!detail::valid_rounding(rounding) || !valid_scale_host(scale))
            return {StatusCode::InvalidArgument, cudaSuccess};
        if (blocks == 0) return device_scope.finish({});
        if (input == nullptr || output == nullptr) return {StatusCode::InvalidArgument, cudaSuccess};

        auto& slot = slots_[0];
        if (slot.pending) {
            const auto prior = slot.completion.wait();
            slot.pending = false;
            slot.external_pending = false;
            slot.pending_compress = false;
            if (!prior) return prior;
        }
        Status status{};
        for (std::size_t first = 0; first < blocks;) {
            const auto chunk_blocks = std::min(info_.max_codec_blocks_per_chunk, blocks - first);
            const auto chunk_values = chunk_blocks * values_per_codec_block_;
            const auto chunk_packed = chunk_blocks * config_.block_bytes;
            const auto value_offset = first * values_per_codec_block_;
            const auto byte_offset = first * config_.block_bytes;
            if (compressing) {
                status = copy_to_device(DeviceSpan<FloatT>{slot.device_floats.data(), chunk_values},
                    HostSpan<const FloatT>{reinterpret_cast<const FloatT*>(input) + value_offset, chunk_values},
                    slot.execution);
                if (status) status = RuntimePipeline<FloatT>::compress(
                    DeviceSpan<const FloatT>{slot.device_floats.data(), chunk_values}, scale,
                    DeviceSpan<std::uint8_t>{reinterpret_cast<std::uint8_t*>(output) + byte_offset, chunk_packed},
                    slot.device_workspace.span(), config_.bit_width, config_.block_bytes, chunk_blocks,
                    slot.execution, rounding, config_.strategy);
            } else {
                status = copy_to_device(DeviceSpan<std::uint8_t>{slot.device_bytes.data(), chunk_packed},
                    HostSpan<const std::uint8_t>{reinterpret_cast<const std::uint8_t*>(input) + byte_offset,
                                                 chunk_packed}, slot.execution);
                if (status) status = RuntimePipeline<FloatT>::decompress(
                    DeviceSpan<const std::uint8_t>{slot.device_bytes.data(), chunk_packed}, scale,
                    DeviceSpan<FloatT>{reinterpret_cast<FloatT*>(output) + value_offset, chunk_values},
                    slot.device_workspace.span(), config_.bit_width, config_.block_bytes, chunk_blocks,
                    signed_values, slot.execution, rounding, config_.strategy);
            }
            if (!status) {
                static_cast<void>(slot.stream.synchronize());
                return status;
            }
            first += chunk_blocks;
        }
        status = slot.completion.record(slot.stream.get());
        if (!status) {
            static_cast<void>(slot.stream.synchronize());
            return status;
        }
        slot.pending = true;
        slot.external_pending = true;
        return device_scope.finish({});
    }

    template <typename DeviceInputT, typename HostOutputT>
    Status device_to_pageable(const bool compressing, const DeviceInputT* input,
                              const std::size_t input_count, HostOutputT* output,
                              const std::size_t output_count, const std::size_t blocks,
                              const FloatT scale, const bool signed_values,
                              const RoundingMode rounding) noexcept {
        if (!initialized_) return {StatusCode::InvalidArgument, cudaSuccess};
        resource_detail::DeviceScope device_scope(config_.device_ordinal);
        if (!device_scope.status()) return device_scope.status();
        std::size_t values = 0;
        std::size_t packed = 0;
        if (!checked_multiply(blocks, values_per_codec_block_, values) ||
            !checked_multiply(blocks, config_.block_bytes, packed))
            return {StatusCode::InvalidArgument, cudaSuccess};
        if (input_count < (compressing ? values : packed) ||
            output_count < (compressing ? packed : values))
            return {StatusCode::BufferTooSmall, cudaSuccess};
        if (!detail::valid_rounding(rounding) || !valid_scale_host(scale))
            return {StatusCode::InvalidArgument, cudaSuccess};
        if (blocks == 0) return device_scope.finish({});
        if (input == nullptr || output == nullptr) return {StatusCode::InvalidArgument, cudaSuccess};

        auto& slot = slots_[0];
        if (slot.pending) {
            const auto prior = slot.completion.wait();
            slot.pending = false;
            slot.external_pending = false;
            slot.pending_compress = false;
            if (!prior) return prior;
        }
        Status status{};
        for (std::size_t first = 0; first < blocks;) {
            const auto chunk_blocks = std::min(info_.max_codec_blocks_per_chunk, blocks - first);
            const auto chunk_values = chunk_blocks * values_per_codec_block_;
            const auto chunk_packed = chunk_blocks * config_.block_bytes;
            const auto value_offset = first * values_per_codec_block_;
            const auto byte_offset = first * config_.block_bytes;
            if (compressing) {
                status = RuntimePipeline<FloatT>::compress(
                    DeviceSpan<const FloatT>{reinterpret_cast<const FloatT*>(input) + value_offset,
                                             chunk_values}, scale,
                    DeviceSpan<std::uint8_t>{slot.device_bytes.data(), chunk_packed},
                    slot.device_workspace.span(), config_.bit_width, config_.block_bytes, chunk_blocks,
                    slot.execution, rounding, config_.strategy);
                if (status) status = copy_to_host(
                    HostSpan<std::uint8_t>{reinterpret_cast<std::uint8_t*>(output) + byte_offset, chunk_packed},
                    DeviceSpan<const std::uint8_t>{slot.device_bytes.data(), chunk_packed}, slot.execution);
            } else {
                status = RuntimePipeline<FloatT>::decompress(
                    DeviceSpan<const std::uint8_t>{reinterpret_cast<const std::uint8_t*>(input) + byte_offset,
                                                   chunk_packed}, scale,
                    DeviceSpan<FloatT>{slot.device_floats.data(), chunk_values}, slot.device_workspace.span(),
                    config_.bit_width, config_.block_bytes, chunk_blocks, signed_values,
                    slot.execution, rounding, config_.strategy);
                if (status) status = copy_to_host(
                    HostSpan<FloatT>{reinterpret_cast<FloatT*>(output) + value_offset, chunk_values},
                    DeviceSpan<const FloatT>{slot.device_floats.data(), chunk_values}, slot.execution);
            }
            if (!status) {
                static_cast<void>(slot.stream.synchronize());
                return status;
            }
            first += chunk_blocks;
        }
        return device_scope.finish({});
    }

    template <typename HostInputT, typename DeviceOutputT>
    Status enqueue_host_to_device(const bool compressing, const HostInputT* input,
                                  const std::size_t input_count, DeviceOutputT* output,
                                  const std::size_t output_count, const std::size_t blocks,
                                  const FloatT scale, const bool signed_values,
                                  const RoundingMode rounding) noexcept {
        if (!initialized_) return {StatusCode::InvalidArgument, cudaSuccess};
        resource_detail::DeviceScope device_scope(config_.device_ordinal);
        if (!device_scope.status()) return device_scope.status();
        std::size_t values = 0;
        std::size_t packed = 0;
        if (!checked_multiply(blocks, values_per_codec_block_, values) ||
            !checked_multiply(blocks, config_.block_bytes, packed))
            return {StatusCode::InvalidArgument, cudaSuccess};
        if (input_count < (compressing ? values : packed) ||
            output_count < (compressing ? packed : values))
            return {StatusCode::BufferTooSmall, cudaSuccess};
        if (!detail::valid_rounding(rounding) || !valid_scale_host(scale))
            return {StatusCode::InvalidArgument, cudaSuccess};
        if (blocks == 0) return {};
        if (input == nullptr || output == nullptr) return {StatusCode::InvalidArgument, cudaSuccess};

        auto& slot = slots_[0];
        auto status = prepare_async_slot(slot);
        if (!status) return status;
        for (std::size_t first = 0; first < blocks;) {
            const auto chunk_blocks = std::min(info_.max_codec_blocks_per_chunk, blocks - first);
            const auto chunk_values = chunk_blocks * values_per_codec_block_;
            const auto chunk_packed = chunk_blocks * config_.block_bytes;
            const auto value_offset = first * values_per_codec_block_;
            const auto byte_offset = first * config_.block_bytes;
            if (compressing) {
                status = copy_to_device_async(DeviceSpan<FloatT>{slot.device_floats.data(), chunk_values},
                    PinnedHostSpan<const FloatT>{reinterpret_cast<const FloatT*>(input) + value_offset,
                                                 chunk_values}, slot.execution);
                if (status) status = RuntimePipeline<FloatT>::compress(
                    DeviceSpan<const FloatT>{slot.device_floats.data(), chunk_values}, scale,
                    DeviceSpan<std::uint8_t>{reinterpret_cast<std::uint8_t*>(output) + byte_offset, chunk_packed},
                    slot.device_workspace.span(), config_.bit_width, config_.block_bytes, chunk_blocks,
                    slot.execution, rounding, config_.strategy);
            } else {
                status = copy_to_device_async(DeviceSpan<std::uint8_t>{slot.device_bytes.data(), chunk_packed},
                    PinnedHostSpan<const std::uint8_t>{reinterpret_cast<const std::uint8_t*>(input) + byte_offset,
                                                       chunk_packed}, slot.execution);
                if (status) status = RuntimePipeline<FloatT>::decompress(
                    DeviceSpan<const std::uint8_t>{slot.device_bytes.data(), chunk_packed}, scale,
                    DeviceSpan<FloatT>{reinterpret_cast<FloatT*>(output) + value_offset, chunk_values},
                    slot.device_workspace.span(), config_.bit_width, config_.block_bytes, chunk_blocks,
                    signed_values, slot.execution, rounding, config_.strategy);
            }
            if (!status) {
                static_cast<void>(slot.stream.synchronize());
                return status;
            }
            first += chunk_blocks;
        }
        status = slot.completion.record(slot.stream.get());
        if (!status) {
            static_cast<void>(slot.stream.synchronize());
            return status;
        }
        slot.pending = true;
        slot.external_pending = true;
        return device_scope.finish({});
    }

    template <typename DeviceInputT, typename HostOutputT>
    Status enqueue_device_to_host(const bool compressing, const DeviceInputT* input,
                                  const std::size_t input_count, HostOutputT* output,
                                  const std::size_t output_count, const std::size_t blocks,
                                  const FloatT scale, const bool signed_values,
                                  const RoundingMode rounding) noexcept {
        if (!initialized_) return {StatusCode::InvalidArgument, cudaSuccess};
        resource_detail::DeviceScope device_scope(config_.device_ordinal);
        if (!device_scope.status()) return device_scope.status();
        std::size_t values = 0;
        std::size_t packed = 0;
        if (!checked_multiply(blocks, values_per_codec_block_, values) ||
            !checked_multiply(blocks, config_.block_bytes, packed))
            return {StatusCode::InvalidArgument, cudaSuccess};
        if (input_count < (compressing ? values : packed) ||
            output_count < (compressing ? packed : values))
            return {StatusCode::BufferTooSmall, cudaSuccess};
        if (!detail::valid_rounding(rounding) || !valid_scale_host(scale))
            return {StatusCode::InvalidArgument, cudaSuccess};
        if (blocks == 0) return {};
        if (input == nullptr || output == nullptr) return {StatusCode::InvalidArgument, cudaSuccess};

        auto& slot = slots_[0];
        auto status = prepare_async_slot(slot);
        if (!status) return status;
        for (std::size_t first = 0; first < blocks;) {
            const auto chunk_blocks = std::min(info_.max_codec_blocks_per_chunk, blocks - first);
            const auto chunk_values = chunk_blocks * values_per_codec_block_;
            const auto chunk_packed = chunk_blocks * config_.block_bytes;
            const auto value_offset = first * values_per_codec_block_;
            const auto byte_offset = first * config_.block_bytes;
            if (compressing) {
                status = RuntimePipeline<FloatT>::compress(
                    DeviceSpan<const FloatT>{reinterpret_cast<const FloatT*>(input) + value_offset, chunk_values},
                    scale, DeviceSpan<std::uint8_t>{slot.device_bytes.data(), chunk_packed},
                    slot.device_workspace.span(), config_.bit_width, config_.block_bytes, chunk_blocks,
                    slot.execution, rounding, config_.strategy);
                if (status) status = copy_to_host_async(
                    PinnedHostSpan<std::uint8_t>{reinterpret_cast<std::uint8_t*>(output) + byte_offset, chunk_packed},
                    DeviceSpan<const std::uint8_t>{slot.device_bytes.data(), chunk_packed}, slot.execution);
            } else {
                status = RuntimePipeline<FloatT>::decompress(
                    DeviceSpan<const std::uint8_t>{reinterpret_cast<const std::uint8_t*>(input) + byte_offset,
                                                   chunk_packed},
                    scale, DeviceSpan<FloatT>{slot.device_floats.data(), chunk_values},
                    slot.device_workspace.span(), config_.bit_width, config_.block_bytes, chunk_blocks,
                    signed_values, slot.execution, rounding, config_.strategy);
                if (status) status = copy_to_host_async(
                    PinnedHostSpan<FloatT>{reinterpret_cast<FloatT*>(output) + value_offset, chunk_values},
                    DeviceSpan<const FloatT>{slot.device_floats.data(), chunk_values}, slot.execution);
            }
            if (!status) {
                static_cast<void>(slot.stream.synchronize());
                return status;
            }
            first += chunk_blocks;
        }
        status = slot.completion.record(slot.stream.get());
        if (!status) {
            static_cast<void>(slot.stream.synchronize());
            return status;
        }
        slot.pending = true;
        slot.external_pending = true;
        return device_scope.finish({});
    }

    void take(HostPipelineContext& other) noexcept {
        config_ = other.config_;
        info_ = other.info_;
        values_per_codec_block_ = other.values_per_codec_block_;
        initialized_ = std::exchange(other.initialized_, false);
        for (std::size_t index = 0; index < slots_.size(); ++index) {
            slots_[index] = std::move(other.slots_[index]);
        }
        other.config_ = {};
        other.info_ = {};
        other.values_per_codec_block_ = 0;
    }

    HostPipelineConfig config_{};
    HostPipelineInfo info_{};
    std::size_t values_per_codec_block_{};
    bool initialized_{};
    std::array<Slot, 2> slots_{};
};

// Host orchestration is library compiled, avoiding duplicate instantiation of
// its runtime pipeline dispatch in every application translation unit.
extern template class HostPipelineContext<float>;
extern template class HostPipelineContext<double>;

}  // namespace pernix::cuda

#endif  // PERNIX_CUDA_HOST_PIPELINE_HPP
