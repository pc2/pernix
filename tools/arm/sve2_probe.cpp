#include <arm_sve.h>

#include <cstdint>
#include <cstdio>

int main() {
    const svint32_t result = svqrdmlah_s32(svdup_s32(7), svdup_s32(1073741824), svdup_s32(1073741824));
    alignas(256) std::int32_t output[64]{};
    const svbool_t active = svwhilelt_b32(std::uint64_t{0}, std::uint64_t{64});
    svst1_s32(active, output, result);
    std::printf("SVE2 bytes=%llu value=%d\n", static_cast<unsigned long long>(svcntb()), output[0]);
    return output[0] == 536870919 ? 0 : 1;
}
