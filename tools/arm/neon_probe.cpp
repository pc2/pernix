#include <arm_neon.h>

#include <cstdint>
#include <cstdio>

__attribute__((noinline)) uint32x4_t neon_add(uint32x4_t left, uint32x4_t right) {
    return vaddq_u32(left, right);
}

int main() {
    volatile std::uint32_t operands[2]{7U, 3U};
    const uint32x4_t left = vdupq_n_u32(operands[0]);
    const uint32x4_t right = neon_add(left, vdupq_n_u32(operands[1]));
    alignas(16) std::uint32_t output[4]{};
    vst1q_u32(output, right);
    std::printf("NEON %u %u %u %u\n", output[0], output[1], output[2], output[3]);
    return output[0] == 10U && output[3] == 10U ? 0 : 1;
}
