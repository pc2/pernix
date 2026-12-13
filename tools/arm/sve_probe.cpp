#include <arm_sve.h>

#include <cstdint>
#include <cstdio>

int main() {
    alignas(256) std::int32_t output[64]{};
    const std::uint64_t bytes = svcntb();
    const std::uint64_t lanes = svcntw();
    const svbool_t active = svwhilelt_b32(std::uint64_t{0}, std::uint64_t{64});
    const svint32_t values = svadd_n_s32_x(active, svindex_s32(1, 1), 9);
    svst1_s32(active, output, values);
    std::printf("SVE bytes=%llu words=%llu first=%d last=%d\n",
                static_cast<unsigned long long>(bytes), static_cast<unsigned long long>(lanes), output[0],
                output[lanes - 1U]);
    return bytes >= 16U && bytes <= 256U && output[0] == 10 && output[lanes - 1U] == static_cast<std::int32_t>(lanes + 9U)
               ? 0
               : 1;
}
