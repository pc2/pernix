#ifndef PERNIX_CPU_X86_64_AVX512VBMI_REGISTER_COMPOSE_HPP
#define PERNIX_CPU_X86_64_AVX512VBMI_REGISTER_COMPOSE_HPP

#include <pernix/detail/integer_representation.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <immintrin.h>
#include <span>

namespace pernix::internal::avx512vbmi_stage::composition {
inline constexpr __mmask64 low_byte_mask(const unsigned count) noexcept {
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
    for (unsigned lane = 0; lane < active; ++lane) indices[lane] = (Chunk + lane) * 8U / Bits;
    return indices;
}

template <unsigned Bits, unsigned Chunk>
consteval std::array<u32, 16> pack_current_shifts() {
    std::array<u32, 16> shifts{};
    constexpr unsigned active = std::min(16U, 2U * Bits - Chunk);
    for (unsigned lane = 0; lane < active; ++lane) shifts[lane] = ((Chunk + lane) * 8U) % Bits;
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
inline void add_pack_part(__m512i& packed_words, const __m512i clean_values) noexcept {
    constexpr unsigned max_sources = 1U + (Bits + 6U) / Bits;
    if constexpr (Part < max_sources) {
        constexpr auto plan = pack_part_plan<Bits, Chunk, Part>();
        const __m512i indices = _mm512_loadu_si512(plan.indices.data());
        const __m512i shifts = _mm512_loadu_si512(plan.shifts.data());
        const __m512i values = _mm512_maskz_permutexvar_epi32(static_cast<__mmask16>(plan.lanes_mask), indices, clean_values);
        packed_words = _mm512_or_si512(packed_words, _mm512_sllv_epi32(values, shifts));
        add_pack_part<Bits, Chunk, Part + 1U>(packed_words, clean_values);
    }
}

template <unsigned Bits, unsigned Chunk>
inline void pack_chunk(const __m512i clean_values, u8* output, const unsigned output_bytes) noexcept {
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
inline void pack_vbmi_register(const __m512i values, u8* output, const unsigned output_bytes) noexcept {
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
consteval std::array<u8, 64> unpack_window_indices() {
    std::array<u8, 64> indices{};
    for (unsigned value = 0; value < 16U; ++value) {
        const unsigned first_byte = value * Bits / 8U;
        for (unsigned byte = 0; byte < 4U; ++byte) indices[value * 4U + byte] = static_cast<u8>(first_byte + byte);
    }
    return indices;
}

template <unsigned Bits>
consteval std::array<u32, 16> unpack_bit_offsets() {
    std::array<u32, 16> shifts{};
    for (unsigned value = 0; value < 16U; ++value) shifts[value] = (value * Bits) % 8U;
    return shifts;
}

template <unsigned Bits>
consteval std::array<u8, 64> unpack_extra_byte_indices() {
    std::array<u8, 64> indices{};
    for (unsigned value = 0; value < 16U; ++value) {
        const unsigned extra_byte = value * Bits / 8U + 4U;
        for (unsigned byte = 0; byte < 4U; ++byte) indices[value * 4U + byte] = static_cast<u8>(extra_byte);
    }
    return indices;
}

template <unsigned Bits>
consteval std::array<u32, 16> unpack_extra_shifts() {
    std::array<u32, 16> shifts{};
    for (unsigned value = 0; value < 16U; ++value) shifts[value] = 32U - ((value * Bits) % 8U);
    return shifts;
}

consteval std::array<u8, 64> unpack_24_permutation_indices() {
    std::array<u8, 64> indices{};
    for (unsigned value = 0; value < 16U; ++value)
        for (unsigned byte = 0; byte < 3U; ++byte) indices[value * 4U + byte] = static_cast<u8>(value * 3U + byte);
    return indices;
}

template <unsigned Bits>
inline __m512i unpack_vbmi_register(const std::span<const u8> input, const std::size_t byte_offset) noexcept {
    constexpr unsigned packed_bytes = 2U * Bits;
    const u8* source = input.data() + byte_offset;
    if constexpr (Bits == 32U) {
        return _mm512_loadu_si512(source);
    } else {
        const __m512i packed = _mm512_maskz_loadu_epi8(low_byte_mask(packed_bytes), source);
        if constexpr (Bits == 8U) {
            return _mm512_cvtepu8_epi32(_mm512_castsi512_si128(packed));
        } else if constexpr (Bits == 16U) {
            return _mm512_cvtepu16_epi32(_mm512_castsi512_si256(packed));
        } else if constexpr (Bits == 24U) {
            constexpr auto indices = unpack_24_permutation_indices();
            const __m512i control = _mm512_loadu_si512(indices.data());
            const __m512i unpacked_bytes = _mm512_permutexvar_epi8(control, packed);
            constexpr __mmask64 keep_mask = static_cast<__mmask64>(0x7777777777777777ULL);
            return _mm512_maskz_mov_epi8(keep_mask, unpacked_bytes);
        } else {
            constexpr auto window_indices = unpack_window_indices<Bits>();
            constexpr auto bit_offsets = unpack_bit_offsets<Bits>();
            constexpr auto extra_indices = unpack_extra_byte_indices<Bits>();
            constexpr auto extra_shifts = unpack_extra_shifts<Bits>();
            const __m512i window_control = _mm512_loadu_si512(window_indices.data());
            const __m512i offset_vector = _mm512_loadu_si512(bit_offsets.data());
            const __m512i extra_control = _mm512_loadu_si512(extra_indices.data());
            const __m512i extra_shift_vector = _mm512_loadu_si512(extra_shifts.data());
            const __m512i window_bytes = _mm512_permutexvar_epi8(window_control, packed);
            const __m512i shifted_window = _mm512_srlv_epi32(window_bytes, offset_vector);
            const __m512i extra_bytes = _mm512_permutexvar_epi8(extra_control, packed);
            constexpr __mmask64 extra_byte_mask = static_cast<__mmask64>(0x1111111111111111ULL);
            const __m512i extra_low_bytes = _mm512_maskz_mov_epi8(extra_byte_mask, extra_bytes);
            const __m512i high_bits = _mm512_sllv_epi32(extra_low_bytes, extra_shift_vector);
            const __m512i value_mask = _mm512_set1_epi32(static_cast<i32>(detail::bit_mask<Bits>()));
            return _mm512_and_si512(_mm512_or_si512(shifted_window, high_bits), value_mask);
        }
    }
}
}  // namespace pernix::internal::avx512vbmi_stage::composition

#endif  // PERNIX_CPU_X86_64_AVX512VBMI_REGISTER_COMPOSE_HPP
