#include <pernix/backend/avx512vbmi.hpp>
#include <pernix/detail/integer_representation.hpp>
#include <pernix/detail/scalar_codec.hpp>
#include "register_primitives.hpp"
#include "register_compose.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>
#include <span>
#include <type_traits>

namespace pernix::internal::avx512vbmi_stage {
namespace {
[[maybe_unused]] constexpr __mmask64 low_byte_mask(const unsigned count) noexcept {
    return count >= 64U ? ~__mmask64{0} : static_cast<__mmask64>((u64{1} << count) - 1U);
}

template <unsigned Bits>
consteval std::array<u8, 64> byte_gather_indices() {
    std::array<u8, 64> indices{};
    constexpr unsigned bytes_per_value = Bits / 8U;
    for (unsigned byte = 0; byte < 64U; ++byte) {
        const unsigned value = byte / bytes_per_value;
        const unsigned lane_byte = byte % bytes_per_value;
        indices[byte] = static_cast<u8>(value * 4U + lane_byte);
    }
    return indices;
}

struct PackPartPlan {
    std::array<u32, 16> indices{};
    std::array<u32, 16> shifts{};
    u16 lanes_mask{};
};

template <unsigned Bits, unsigned Chunk>
consteval std::array<u32, 16> pack_current_indices() {
    std::array<u32, 16> indices{};
    constexpr unsigned active = std::min(16U, 2U * Bits - Chunk);
    for (unsigned lane = 0; lane < active; ++lane) {
        const unsigned bit_start = (Chunk + lane) * 8U;
        indices[lane] = bit_start / Bits;
    }
    return indices;
}

template <unsigned Bits, unsigned Chunk>
consteval std::array<u32, 16> pack_current_shifts() {
    std::array<u32, 16> shifts{};
    constexpr unsigned active = std::min(16U, 2U * Bits - Chunk);
    for (unsigned lane = 0; lane < active; ++lane) {
        const unsigned bit_start = (Chunk + lane) * 8U;
        shifts[lane] = bit_start % Bits;
    }
    return shifts;
}

template <unsigned Bits, unsigned Chunk, unsigned Part>
consteval PackPartPlan pack_part_plan() {
    PackPartPlan plan{};
    constexpr unsigned active = std::min(16U, 2U * Bits - Chunk);
    for (unsigned lane = 0; lane < active; ++lane) {
        const unsigned bit_start = (Chunk + lane) * 8U;
        const unsigned value_index = bit_start / Bits;
        const unsigned bit_offset = bit_start % Bits;
        const unsigned relative_shift = Part * Bits - bit_offset;
        if (relative_shift < 8U && value_index + Part < 16U) {
            plan.indices[lane] = value_index + Part;
            plan.shifts[lane] = relative_shift;
            plan.lanes_mask |= static_cast<u16>(1U << lane);
        }
    }
    return plan;
}

template <unsigned Bits, unsigned Chunk, unsigned Part>
void add_pack_part(__m512i& packed_words, const __m512i clean_values) noexcept {
    constexpr unsigned max_sources = 1U + (Bits + 6U) / Bits;
    if constexpr (Part < max_sources) {
        constexpr auto plan = pack_part_plan<Bits, Chunk, Part>();
        const __m512i indices = _mm512_loadu_si512(plan.indices.data());
        const __m512i shifts = _mm512_loadu_si512(plan.shifts.data());
        const __m512i values = _mm512_maskz_permutexvar_epi32(static_cast<__mmask16>(plan.lanes_mask), indices,
                                                               clean_values);
        packed_words = _mm512_or_si512(packed_words, _mm512_sllv_epi32(values, shifts));
        add_pack_part<Bits, Chunk, Part + 1U>(packed_words, clean_values);
    }
}

template <unsigned Bits, unsigned Chunk>
void pack_chunk(const __m512i clean_values, u8* output, const unsigned output_bytes) noexcept {
    constexpr unsigned maximum_active = std::min(16U, 2U * Bits - Chunk);
    const unsigned active = output_bytes > Chunk ? std::min(maximum_active, output_bytes - Chunk) : 0U;
    constexpr auto indices = pack_current_indices<Bits, Chunk>();
    constexpr auto shifts = pack_current_shifts<Bits, Chunk>();
    const __m512i index_vector = _mm512_loadu_si512(indices.data());
    const __m512i shift_vector = _mm512_loadu_si512(shifts.data());
    const __m512i current = _mm512_permutexvar_epi32(index_vector, clean_values);
    __m512i packed_words = _mm512_srlv_epi32(current, shift_vector);
    add_pack_part<Bits, Chunk, 1U>(packed_words, clean_values);
    packed_words = _mm512_and_si512(packed_words, _mm512_set1_epi32(0xff));
    _mm512_mask_cvtepi32_storeu_epi8(output + Chunk, static_cast<__mmask16>(low_byte_mask(active)), packed_words);
}

template <unsigned Bits>
void pack_group_values(const __m512i values, u8* output, const unsigned output_bytes) noexcept {
    if constexpr (Bits == 32U) {
        _mm512_mask_storeu_epi8(output, low_byte_mask(output_bytes), values);
    } else if constexpr (Bits == 8U || Bits == 16U || Bits == 24U) {
        constexpr auto indices = byte_gather_indices<Bits>();
        const __m512i control = _mm512_loadu_si512(indices.data());
        const __m512i packed = _mm512_permutexvar_epi8(control, values);
        _mm512_mask_storeu_epi8(output, low_byte_mask(output_bytes), packed);
    } else {
        const __m512i value_mask = _mm512_set1_epi32(static_cast<i32>(detail::bit_mask<Bits>()));
        const __m512i clean_values = _mm512_and_si512(values, value_mask);
        if constexpr (2U * Bits > 0U) pack_chunk<Bits, 0U>(clean_values, output, output_bytes);
        if constexpr (2U * Bits > 16U) pack_chunk<Bits, 16U>(clean_values, output, output_bytes);
        if constexpr (2U * Bits > 32U) pack_chunk<Bits, 32U>(clean_values, output, output_bytes);
        if constexpr (2U * Bits > 48U) pack_chunk<Bits, 48U>(clean_values, output, output_bytes);
    }
}

template <unsigned Bits>
void pack_group(const void* input, u8* output) noexcept {
    pack_group_register<Bits>(_mm512_loadu_si512(input), output, 2U * Bits);
}

template <unsigned Bits, typename IntegerT>
void pack_impl(const std::span<const IntegerT> input, const std::span<u8> output) noexcept {
    const std::size_t value_count = input.size();

    std::size_t index = 0;
    for (; index + 16U <= value_count; index += 16U) {
        pack_group<Bits>(input.data() + index, output.data() + index / 16U * (2U * Bits));
    }

    const std::size_t tail_values = value_count - index;
    if (tail_values != 0U) {
        const std::size_t tail_bytes = (tail_values * Bits + 7U) / 8U;
        const std::size_t output_offset = index / 16U * (2U * Bits);
        detail::scalar::pack_values_unchecked<Bits>(input.subspan(index, tail_values),
                                                    output.subspan(output_offset, tail_bytes));
    }

    const std::size_t meaningful_bytes = (value_count * Bits + 7U) / 8U;
    std::fill(output.begin() + static_cast<std::ptrdiff_t>(meaningful_bytes), output.end(), u8{0});
}
}  // namespace

template <unsigned Bits>
void pack_group_register(const __m512i values, u8* output, const unsigned output_bytes) noexcept {
    composition::pack_vbmi_register<Bits>(values, output, output_bytes);
}

template <unsigned Bits, typename IntegerT>
void pack_unchecked(const std::span<const IntegerT> input, const std::span<u8> output) noexcept {
    static_assert(Bits >= 1U && Bits <= 32U);
    static_assert(std::is_same_v<IntegerT, detail::SignedQuantizedValue> || std::is_same_v<IntegerT, detail::RawPackedValue>);
    pack_impl<Bits>(input, output);
}

#define PERNIX_AVX512VBMI_INSTANTIATE_PACK(BITS) \
    template void pack_unchecked<BITS, detail::SignedQuantizedValue>(std::span<const detail::SignedQuantizedValue>, \
                                                                      std::span<u8>) noexcept; \
    template void pack_unchecked<BITS, detail::RawPackedValue>(std::span<const detail::RawPackedValue>, std::span<u8>) noexcept

PERNIX_AVX512VBMI_INSTANTIATE_PACK(1);
PERNIX_AVX512VBMI_INSTANTIATE_PACK(2);
PERNIX_AVX512VBMI_INSTANTIATE_PACK(3);
PERNIX_AVX512VBMI_INSTANTIATE_PACK(4);
PERNIX_AVX512VBMI_INSTANTIATE_PACK(5);
PERNIX_AVX512VBMI_INSTANTIATE_PACK(6);
PERNIX_AVX512VBMI_INSTANTIATE_PACK(7);
PERNIX_AVX512VBMI_INSTANTIATE_PACK(8);
PERNIX_AVX512VBMI_INSTANTIATE_PACK(9);
PERNIX_AVX512VBMI_INSTANTIATE_PACK(10);
PERNIX_AVX512VBMI_INSTANTIATE_PACK(11);
PERNIX_AVX512VBMI_INSTANTIATE_PACK(12);
PERNIX_AVX512VBMI_INSTANTIATE_PACK(13);
PERNIX_AVX512VBMI_INSTANTIATE_PACK(14);
PERNIX_AVX512VBMI_INSTANTIATE_PACK(15);
PERNIX_AVX512VBMI_INSTANTIATE_PACK(16);
PERNIX_AVX512VBMI_INSTANTIATE_PACK(17);
PERNIX_AVX512VBMI_INSTANTIATE_PACK(18);
PERNIX_AVX512VBMI_INSTANTIATE_PACK(19);
PERNIX_AVX512VBMI_INSTANTIATE_PACK(20);
PERNIX_AVX512VBMI_INSTANTIATE_PACK(21);
PERNIX_AVX512VBMI_INSTANTIATE_PACK(22);
PERNIX_AVX512VBMI_INSTANTIATE_PACK(23);
PERNIX_AVX512VBMI_INSTANTIATE_PACK(24);
PERNIX_AVX512VBMI_INSTANTIATE_PACK(25);
PERNIX_AVX512VBMI_INSTANTIATE_PACK(26);
PERNIX_AVX512VBMI_INSTANTIATE_PACK(27);
PERNIX_AVX512VBMI_INSTANTIATE_PACK(28);
PERNIX_AVX512VBMI_INSTANTIATE_PACK(29);
PERNIX_AVX512VBMI_INSTANTIATE_PACK(30);
PERNIX_AVX512VBMI_INSTANTIATE_PACK(31);
PERNIX_AVX512VBMI_INSTANTIATE_PACK(32);
#undef PERNIX_AVX512VBMI_INSTANTIATE_PACK

#define PERNIX_AVX512VBMI_INSTANTIATE_PACK_GROUP(BITS) \
    template void pack_group_register<BITS>(__m512i, u8*, unsigned) noexcept
PERNIX_AVX512VBMI_INSTANTIATE_PACK_GROUP(1);
PERNIX_AVX512VBMI_INSTANTIATE_PACK_GROUP(2);
PERNIX_AVX512VBMI_INSTANTIATE_PACK_GROUP(3);
PERNIX_AVX512VBMI_INSTANTIATE_PACK_GROUP(4);
PERNIX_AVX512VBMI_INSTANTIATE_PACK_GROUP(5);
PERNIX_AVX512VBMI_INSTANTIATE_PACK_GROUP(6);
PERNIX_AVX512VBMI_INSTANTIATE_PACK_GROUP(7);
PERNIX_AVX512VBMI_INSTANTIATE_PACK_GROUP(8);
PERNIX_AVX512VBMI_INSTANTIATE_PACK_GROUP(9);
PERNIX_AVX512VBMI_INSTANTIATE_PACK_GROUP(10);
PERNIX_AVX512VBMI_INSTANTIATE_PACK_GROUP(11);
PERNIX_AVX512VBMI_INSTANTIATE_PACK_GROUP(12);
PERNIX_AVX512VBMI_INSTANTIATE_PACK_GROUP(13);
PERNIX_AVX512VBMI_INSTANTIATE_PACK_GROUP(14);
PERNIX_AVX512VBMI_INSTANTIATE_PACK_GROUP(15);
PERNIX_AVX512VBMI_INSTANTIATE_PACK_GROUP(16);
PERNIX_AVX512VBMI_INSTANTIATE_PACK_GROUP(17);
PERNIX_AVX512VBMI_INSTANTIATE_PACK_GROUP(18);
PERNIX_AVX512VBMI_INSTANTIATE_PACK_GROUP(19);
PERNIX_AVX512VBMI_INSTANTIATE_PACK_GROUP(20);
PERNIX_AVX512VBMI_INSTANTIATE_PACK_GROUP(21);
PERNIX_AVX512VBMI_INSTANTIATE_PACK_GROUP(22);
PERNIX_AVX512VBMI_INSTANTIATE_PACK_GROUP(23);
PERNIX_AVX512VBMI_INSTANTIATE_PACK_GROUP(24);
PERNIX_AVX512VBMI_INSTANTIATE_PACK_GROUP(25);
PERNIX_AVX512VBMI_INSTANTIATE_PACK_GROUP(26);
PERNIX_AVX512VBMI_INSTANTIATE_PACK_GROUP(27);
PERNIX_AVX512VBMI_INSTANTIATE_PACK_GROUP(28);
PERNIX_AVX512VBMI_INSTANTIATE_PACK_GROUP(29);
PERNIX_AVX512VBMI_INSTANTIATE_PACK_GROUP(30);
PERNIX_AVX512VBMI_INSTANTIATE_PACK_GROUP(31);
PERNIX_AVX512VBMI_INSTANTIATE_PACK_GROUP(32);
#undef PERNIX_AVX512VBMI_INSTANTIATE_PACK_GROUP
}  // namespace pernix::internal::avx512vbmi_stage
