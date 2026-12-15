#include <arm_sve.h>

#include <cstddef>
#include <cstdint>
#include <iostream>

#if defined(__linux__)
#include <pernix/detail/cpu_features.hpp>
#include <sys/auxv.h>
#endif

int main() {
#if defined(__linux__)
    const unsigned long hwcap = ::getauxval(AT_HWCAP);
    const unsigned long hwcap2 = ::getauxval(AT_HWCAP2);
    const std::size_t vector_bytes = svcntb();
    if ((hwcap & HWCAP_SVE) == 0UL || (hwcap2 & HWCAP2_SVE2) == 0UL || vector_bytes < 16U ||
        vector_bytes > 256U || vector_bytes % 16U != 0U) {
        std::cerr << "SVE2 capability check failed\n";
        return 2;
    }

    alignas(64) std::uint32_t first[64]{};
    alignas(64) std::uint32_t second[64]{};
    alignas(64) std::uint32_t indices[64]{};
    alignas(64) std::uint32_t gathered[64]{};
    const std::size_t lanes = svcntw();
    for (std::size_t lane = 0; lane < lanes; ++lane) {
        first[lane] = static_cast<std::uint32_t>(1000U + lane);
        second[lane] = static_cast<std::uint32_t>(2000U + lane);
        indices[lane] = static_cast<std::uint32_t>((lane * 7U) % (2U * lanes));
    }
    const svbool_t pg32 = svwhilelt_b32_u64(0, static_cast<std::uint64_t>(lanes));
    const svuint32_t a = svld1_u32(pg32, first);
    const svuint32_t b = svld1_u32(pg32, second);
    const svuint32_t index = svld1_u32(pg32, indices);
    const svuint32_t table_result = svtbl2_u32(svcreate2_u32(a, b), index);
    svst1_u32(pg32, gathered, table_result);
    for (std::size_t lane = 0; lane < lanes; ++lane) {
        const std::size_t selected = indices[lane];
        const std::uint32_t expected = selected < lanes
                                           ? first[selected]
                                           : second[selected - lanes];
        if (gathered[lane] != expected) {
            std::cerr << "SVE2 TBL2 result mismatch at lane " << lane << '\n';
            return 3;
        }
    }

    alignas(64) std::uint16_t narrowed[128]{};
    alignas(64) std::uint16_t narrowed_bottom[128]{};
    alignas(64) std::uint8_t bytes[256]{};
    const svuint16_t bottom_half = svqxtnb_u32(index);
    const svuint16_t both_halves = svqxtnt_u32(bottom_half, index);
    svst1_u16(svptrue_b16(), narrowed_bottom, bottom_half);
    svst1_u16(svptrue_b16(), narrowed, both_halves);
    const svuint8_t bottom_bytes = svqxtnb_u16(both_halves);
    const svuint8_t all_bytes = svqxtnt_u16(bottom_bytes, both_halves);
    svst1_u8(svptrue_b8(), bytes, all_bytes);
    for (std::size_t lane = 0; lane < 2U * lanes; ++lane) {
        const std::uint16_t expected_bottom = lane % 2U == 0U ? static_cast<std::uint16_t>(indices[lane / 2U]) : 0U;
        const std::uint16_t expected_both = static_cast<std::uint16_t>(indices[lane / 2U]);
        if (narrowed_bottom[lane] != expected_bottom || narrowed[lane] != expected_both) {
            std::cerr << "SVE2 exact narrowing result mismatch at lane " << lane << " got=" << narrowed[lane]
                      << " bottom=" << narrowed_bottom[lane] << " expected-bottom=" << expected_bottom
                      << " expected-bottom-top=" << expected_both << " input=";
            for (std::size_t source_lane = 0; source_lane < lanes; ++source_lane)
                std::cerr << (source_lane == 0 ? "" : ",") << indices[source_lane];
            std::cerr << '\n';
            return 4;
        }
    }
    for (std::size_t lane = 0; lane < 4U * lanes; ++lane) {
        const std::uint8_t expected_all = static_cast<std::uint8_t>(indices[lane / 4U]);
        if (bytes[lane] != expected_all) {
            std::cerr << "SVE2 exact byte narrowing result mismatch at lane " << lane << '\n';
            return 5;
        }
    }

    std::cout << "SVE2_PROBE=passed\n";
    std::cout << "SVE2_PROBE_HWCAP=" << hwcap << '\n';
    std::cout << "SVE2_PROBE_HWCAP2=" << hwcap2 << '\n';
    std::cout << "SVE2_PROBE_VL_BYTES=" << vector_bytes << '\n';
    std::cout << "SVE2_PROBE_TBL2=verified\n";
    std::cout << "SVE2_PROBE_UQXTNB_T=verified-within-range-inputs\n";
    return 0;
#else
    std::cerr << "the SVE2 runtime probe requires Linux HWCAP reporting\n";
    return 2;
#endif
}
