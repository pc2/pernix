#ifndef PERNIX_DETAIL_CHUNK_PLAN_HPP
#define PERNIX_DETAIL_CHUNK_PLAN_HPP

#include <pernix/detail/layout.hpp>

#include <algorithm>
#include <cstddef>
#include <limits>

namespace pernix::detail {

enum class ChunkOperation : unsigned char { Compress, Decompress };
enum class ChunkPlanError : unsigned char { None, InvalidConfiguration, ArithmeticOverflow, BudgetTooSmall };

struct ChunkPlanRequest {
    ChunkOperation operation{ChunkOperation::Compress};
    unsigned bit_width{};
    unsigned block_bytes{};
    std::size_t element_bytes{};
    std::size_t total_codec_blocks{};
    std::size_t target_uncompressed_bytes{};
    std::size_t device_memory_budget{};
    std::size_t pinned_memory_budget{};
    std::size_t slots{1};
    bool staged{};
};

struct ChunkPlan {
    ChunkPlanError error{ChunkPlanError::None};
    std::size_t values_per_codec_block{};
    std::size_t max_codec_blocks_per_chunk{};
    std::size_t chunk_count{};
    std::size_t device_bytes_per_slot{};
    std::size_t pinned_bytes_per_slot{};
    std::size_t total_device_bytes{};
    std::size_t total_pinned_bytes{};

    [[nodiscard]] constexpr bool ok() const noexcept { return error == ChunkPlanError::None; }
    [[nodiscard]] constexpr std::size_t blocks_in_chunk(const std::size_t index,
                                                        const std::size_t total_blocks) const noexcept {
        if (!ok() || index >= chunk_count || max_codec_blocks_per_chunk == 0) return 0;
        const auto first = index * max_codec_blocks_per_chunk;
        if (first >= total_blocks) return 0;
        return std::min(max_codec_blocks_per_chunk, total_blocks - first);
    }
    [[nodiscard]] constexpr std::size_t first_block(const std::size_t index) const noexcept {
        return index * max_codec_blocks_per_chunk;
    }
};

namespace chunk_detail {
constexpr bool checked_multiply(const std::size_t a, const std::size_t b, std::size_t& out) noexcept {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) return false;
    out = a * b;
    return true;
}
constexpr bool checked_add(const std::size_t a, const std::size_t b, std::size_t& out) noexcept {
    if (b > std::numeric_limits<std::size_t>::max() - a) return false;
    out = a + b;
    return true;
}
constexpr std::size_t ceil_div(const std::size_t n, const std::size_t d) noexcept {
    return n / d + (n % d != 0 ? 1U : 0U);
}
}  // namespace chunk_detail

// Plans chunks only at complete codec-block boundaries. Both per-slot budgets
// include input, output, and (for staged strategy) the int32/uint32 workspace.
[[nodiscard]] constexpr ChunkPlan plan_codec_chunks(const ChunkPlanRequest& request) noexcept {
    ChunkPlan result{};
    if (request.bit_width == 0 || request.bit_width > 32 || !is_valid_block_size(request.block_bytes) ||
        request.element_bytes == 0 || request.slots == 0 || request.slots > 4 ||
        (request.total_codec_blocks != 0 && request.target_uncompressed_bytes == 0)) {
        result.error = ChunkPlanError::InvalidConfiguration;
        return result;
    }
    const auto values_per_block = static_cast<std::size_t>(elements_per_block(
        static_cast<u8>(request.bit_width), request.block_bytes));
    result.values_per_codec_block = values_per_block;
    if (request.total_codec_blocks == 0) return result;

    std::size_t float_bytes_per_block = 0;
    std::size_t scratch_bytes_per_block = 0;
    std::size_t packed_bytes_per_block = request.block_bytes;
    if (!chunk_detail::checked_multiply(values_per_block, request.element_bytes, float_bytes_per_block) ||
        (request.staged && !chunk_detail::checked_multiply(values_per_block, sizeof(std::uint32_t), scratch_bytes_per_block))) {
        result.error = ChunkPlanError::ArithmeticOverflow;
        return result;
    }
    std::size_t device_bytes_per_block = 0;
    if (!chunk_detail::checked_add(float_bytes_per_block, packed_bytes_per_block, device_bytes_per_block) ||
        !chunk_detail::checked_add(device_bytes_per_block, scratch_bytes_per_block, device_bytes_per_block)) {
        result.error = ChunkPlanError::ArithmeticOverflow;
        return result;
    }
    std::size_t pinned_bytes_per_block = 0;
    if (!chunk_detail::checked_add(float_bytes_per_block, packed_bytes_per_block, pinned_bytes_per_block)) {
        result.error = ChunkPlanError::ArithmeticOverflow;
        return result;
    }
    std::size_t per_slot_device_budget = request.device_memory_budget / request.slots;
    std::size_t per_slot_pinned_budget = request.pinned_memory_budget / request.slots;
    if (device_bytes_per_block == 0 || per_slot_device_budget < device_bytes_per_block ||
        per_slot_pinned_budget < pinned_bytes_per_block) {
        result.error = ChunkPlanError::BudgetTooSmall;
        return result;
    }
    const auto target_blocks = std::max<std::size_t>(1, request.target_uncompressed_bytes / float_bytes_per_block);
    const auto device_blocks = per_slot_device_budget / device_bytes_per_block;
    const auto pinned_blocks = per_slot_pinned_budget / pinned_bytes_per_block;
    result.max_codec_blocks_per_chunk = std::min({request.total_codec_blocks, target_blocks, device_blocks, pinned_blocks});
    if (result.max_codec_blocks_per_chunk == 0) {
        result.error = ChunkPlanError::BudgetTooSmall;
        return result;
    }
    result.chunk_count = chunk_detail::ceil_div(request.total_codec_blocks, result.max_codec_blocks_per_chunk);
    if (!chunk_detail::checked_multiply(result.max_codec_blocks_per_chunk, device_bytes_per_block,
                                        result.device_bytes_per_slot) ||
        !chunk_detail::checked_multiply(result.max_codec_blocks_per_chunk, pinned_bytes_per_block,
                                        result.pinned_bytes_per_slot) ||
        !chunk_detail::checked_multiply(result.device_bytes_per_slot, request.slots, result.total_device_bytes) ||
        !chunk_detail::checked_multiply(result.pinned_bytes_per_slot, request.slots, result.total_pinned_bytes)) {
        result.error = ChunkPlanError::ArithmeticOverflow;
    }
    return result;
}

}  // namespace pernix::detail

#endif  // PERNIX_DETAIL_CHUNK_PLAN_HPP
