#include <arm_sve.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>

#if defined(__linux__)
#include <sys/auxv.h>
#ifndef HWCAP_SVE
#define HWCAP_SVE (1UL << 22U)
#endif
#ifndef HWCAP2_SVE2
#define HWCAP2_SVE2 (1UL << 1U)
#endif
#endif

int main() {
    alignas(256) std::array<std::int32_t, 64> output{};
    output.fill(-1);
    const std::uint64_t bytes = svcntb();
    const std::uint64_t halfwords = svcnth();
    const std::uint64_t words = svcntw();
    const std::uint64_t doublewords = svcntd();
    const std::uint64_t active_count = std::min<std::uint64_t>(words, 5U);
    const svbool_t active = svwhilelt_b32_u64(std::uint64_t{0}, active_count);
    const svint32_t values = svadd_n_s32_x(active, svindex_s32(1, 1), 9);
    svst1_s32(active, output.data(), values);

    bool correct = bytes >= 16U && bytes <= 256U && bytes % 16U == 0U &&
                   halfwords == bytes / 2U && words == bytes / 4U && doublewords == bytes / 8U;
    for (std::uint64_t lane = 0; lane < words; ++lane) {
        const std::int32_t expected = lane < active_count ? static_cast<std::int32_t>(lane + 10U) : -1;
        correct = correct && output[static_cast<std::size_t>(lane)] == expected;
    }

#if defined(__linux__)
    const unsigned long hwcap = getauxval(AT_HWCAP);
    const unsigned long hwcap2 = getauxval(AT_HWCAP2);
    const bool sve = (hwcap & HWCAP_SVE) != 0;
    const bool sve2 = (hwcap2 & HWCAP2_SVE2) != 0;
#else
    const bool sve = true;
    const bool sve2 = false;
#endif
    std::printf("SVE bytes=%llu halfwords=%llu words=%llu doublewords=%llu hwcap=0x%lx hwcap2=0x%lx sve=%u sve2=%u tail=%llu\n",
                static_cast<unsigned long long>(bytes), static_cast<unsigned long long>(halfwords),
                static_cast<unsigned long long>(words), static_cast<unsigned long long>(doublewords),
#if defined(__linux__)
                hwcap, hwcap2,
#else
                0UL, 0UL,
#endif
                sve ? 1U : 0U, sve2 ? 1U : 0U, static_cast<unsigned long long>(active_count));
    return correct && sve ? 0 : 1;
}
