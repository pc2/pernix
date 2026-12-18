#ifndef PERNIX_CUDA_DEVICE_HPP
#define PERNIX_CUDA_DEVICE_HPP

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <type_traits>

namespace pernix::cuda {

enum class StatusCode : unsigned char {
    Success,
    InvalidArgument,
    UnsupportedBitWidth,
    UnsupportedBlockSize,
    BufferTooSmall,
    ScratchTooSmall,
    InvalidDevice,
    DeviceUnavailable,
    UnsupportedArchitecture,
    RuntimeFailure,
    AllocationFailure,
    PinnedAllocationFailure,
    OperationPending,
    UnsupportedMemoryDomain,
    MemoryBudgetExceeded,
};

struct Status {
    StatusCode code{StatusCode::Success};
    cudaError_t cuda_error{cudaSuccess};

    [[nodiscard]] constexpr bool ok() const noexcept { return code == StatusCode::Success; }
    [[nodiscard]] explicit constexpr operator bool() const noexcept { return ok(); }
    [[nodiscard]] const char* message() const noexcept;
};

enum class RoundingMode : unsigned char {
    NearestEven,
    Downward,
    Upward,
    TowardZero,
};

enum class PipelineStrategy : unsigned char {
    Staged,
    Fused,
};

// Non-owning device memory. The pointer must refer to a live, device-accessible
// allocation associated with the selected device for the queued operation's lifetime.
// Input, output, and workspace ranges must not overlap unless an operation says otherwise.
template <typename T>
class DeviceSpan {
public:
    using element_type = T;

    constexpr DeviceSpan() noexcept = default;
    constexpr DeviceSpan(T* pointer, std::size_t count) noexcept : pointer_(pointer), count_(count) {}

    [[nodiscard]] constexpr T* data() const noexcept { return pointer_; }
    [[nodiscard]] constexpr std::size_t size() const noexcept { return count_; }
    [[nodiscard]] constexpr bool empty() const noexcept { return count_ == 0; }

private:
    T* pointer_{};
    std::size_t count_{};
};

class Execution {
public:
    Execution() noexcept = default;

    [[nodiscard]] int device_ordinal() const noexcept { return device_ordinal_; }
    [[nodiscard]] cudaStream_t stream() const noexcept { return stream_; }
    [[nodiscard]] bool initialized() const noexcept { return initialized_; }

private:
    int device_ordinal_{};
    cudaStream_t stream_{};
    bool initialized_{};

    friend Status current_execution(Execution&, cudaStream_t) noexcept;
};

struct DeviceProperties {
    int ordinal{};
    int major{};
    int minor{};
    std::size_t total_memory_bytes{};
    char name[256]{};
};

[[nodiscard]] Status device_count(int& count) noexcept;
[[nodiscard]] Status device_properties(int ordinal, DeviceProperties& properties) noexcept;
[[nodiscard]] Status current_execution(Execution& execution, cudaStream_t stream = nullptr) noexcept;
[[nodiscard]] Status synchronize(const Execution& execution) noexcept;
[[nodiscard]] bool compiled() noexcept;
[[nodiscard]] int minimum_compute_capability() noexcept;

namespace detail {
[[nodiscard]] Status quantize_f32(const float*, std::size_t, float, std::int32_t*, unsigned, RoundingMode,
                                  const Execution&) noexcept;
[[nodiscard]] Status quantize_f64(const double*, std::size_t, double, std::int32_t*, unsigned, RoundingMode,
                                  const Execution&) noexcept;
[[nodiscard]] Status dequantize_i32_f32(const std::int32_t*, std::size_t, float, float*, RoundingMode,
                                       const Execution&) noexcept;
[[nodiscard]] Status dequantize_i32_f64(const std::int32_t*, std::size_t, double, double*, RoundingMode,
                                       const Execution&) noexcept;
[[nodiscard]] Status dequantize_u32_f32(const std::uint32_t*, std::size_t, float, float*, RoundingMode,
                                       const Execution&) noexcept;
[[nodiscard]] Status dequantize_u32_f64(const std::uint32_t*, std::size_t, double, double*, RoundingMode,
                                       const Execution&) noexcept;
[[nodiscard]] Status pack_i32(const std::int32_t*, std::size_t, std::uint8_t*, std::size_t, unsigned, unsigned,
                              const Execution&) noexcept;
[[nodiscard]] Status pack_u32(const std::uint32_t*, std::size_t, std::uint8_t*, std::size_t, unsigned, unsigned,
                              const Execution&) noexcept;
[[nodiscard]] Status unpack_u32(const std::uint8_t*, std::size_t, std::uint32_t*, std::size_t, unsigned, unsigned,
                                const Execution&) noexcept;
[[nodiscard]] Status dequantize_raw_f32(const std::uint32_t*, std::size_t, unsigned, bool, float, float*,
                                        RoundingMode, const Execution&) noexcept;
[[nodiscard]] Status dequantize_raw_f64(const std::uint32_t*, std::size_t, unsigned, bool, double, double*,
                                        RoundingMode, const Execution&) noexcept;
[[nodiscard]] Status compress_f32(const float*, std::size_t, float, std::uint8_t*, std::byte*, std::size_t,
                                  unsigned, unsigned, RoundingMode, const Execution&) noexcept;
[[nodiscard]] Status compress_f64(const double*, std::size_t, double, std::uint8_t*, std::byte*, std::size_t,
                                  unsigned, unsigned, RoundingMode, const Execution&) noexcept;
[[nodiscard]] Status decompress_f32(const std::uint8_t*, std::size_t, float, float*, std::uint32_t*,
                                    std::size_t, unsigned, unsigned, bool, RoundingMode,
                                    const Execution&) noexcept;
[[nodiscard]] Status decompress_f64(const std::uint8_t*, std::size_t, double, double*, std::uint32_t*,
                                    std::size_t, unsigned, unsigned, bool, RoundingMode,
                                    const Execution&) noexcept;
[[nodiscard]] Status compress_fused_f32(const float*, std::size_t, float, std::uint8_t*, std::size_t,
                                        unsigned, unsigned, RoundingMode, const Execution&) noexcept;
[[nodiscard]] Status compress_fused_f64(const double*, std::size_t, double, std::uint8_t*, std::size_t,
                                        unsigned, unsigned, RoundingMode, const Execution&) noexcept;
[[nodiscard]] Status decompress_fused_f32(const std::uint8_t*, std::size_t, float, float*, unsigned,
                                          unsigned, bool, RoundingMode, const Execution&) noexcept;
[[nodiscard]] Status decompress_fused_f64(const std::uint8_t*, std::size_t, double, double*, unsigned,
                                          unsigned, bool, RoundingMode, const Execution&) noexcept;
}  // namespace detail
}  // namespace pernix::cuda

#endif  // PERNIX_CUDA_DEVICE_HPP
