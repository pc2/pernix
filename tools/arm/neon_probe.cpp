#include <arm_neon.h>

#include <cstdint>
#include <cstdio>

int main() {
    const uint32x4_t left = vdupq_n_u32(7U);
    const uint32x4_t right = vaddq_u32(left, vdupq_n_u32(3U));
    alignas(16) std::uint32_t output[4]{};
    vst1q_u32(output, right);
    std::printf("NEON %u %u %u %u\n", output[0], output[1], output[2], output[3]);
    return output[0] == 10U && output[3] == 10U ? 0 : 1;
}
