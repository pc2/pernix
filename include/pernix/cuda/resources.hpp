#ifndef PERNIX_CUDA_RESOURCES_HPP
#define PERNIX_CUDA_RESOURCES_HPP

#include <pernix/cuda/device.hpp>

#include <cstddef>
#include <limits>
#include <type_traits>
#include <utility>

namespace pernix::cuda {

// Non-owning host memory views. PinnedHostSpan is suitable for genuinely
// asynchronous CUDA copies; HostSpan copies use the synchronous helpers below.
template <typename T>
class HostSpan {
public:
    using element_type = T;
    constexpr HostSpan() noexcept = default;
    constexpr HostSpan(T* pointer, const std::size_t count) noexcept : pointer_(pointer), count_(count) {}
    template <typename U> requires(std::is_convertible_v<U*, T*>)
    constexpr HostSpan(const HostSpan<U>& other) noexcept : pointer_(other.data()), count_(other.size()) {}
    [[nodiscard]] constexpr T* data() const noexcept { return pointer_; }
    [[nodiscard]] constexpr std::size_t size() const noexcept { return count_; }
    [[nodiscard]] constexpr bool empty() const noexcept { return count_ == 0; }
private:
    T* pointer_{};
    std::size_t count_{};
};

template <typename T>
class PinnedHostSpan {
public:
    using element_type = T;
    constexpr PinnedHostSpan() noexcept = default;
    constexpr PinnedHostSpan(T* pointer, const std::size_t count) noexcept : pointer_(pointer), count_(count) {}
    template <typename U> requires(std::is_convertible_v<U*, T*>)
    constexpr PinnedHostSpan(const PinnedHostSpan<U>& other) noexcept : pointer_(other.data()), count_(other.size()) {}
    [[nodiscard]] constexpr T* data() const noexcept { return pointer_; }
    [[nodiscard]] constexpr std::size_t size() const noexcept { return count_; }
    [[nodiscard]] constexpr bool empty() const noexcept { return count_ == 0; }
private:
    T* pointer_{};
    std::size_t count_{};
};

namespace resource_detail {
inline Status enter_device(const int requested, int& previous, bool& changed) noexcept {
    if (requested < 0) return {StatusCode::InvalidDevice, cudaErrorInvalidDevice};
    const auto get_error = cudaGetDevice(&previous);
    if (get_error != cudaSuccess) return {StatusCode::DeviceUnavailable, get_error};
    changed = previous != requested;
    if (!changed) return {};
    const auto set_error = cudaSetDevice(requested);
    if (set_error != cudaSuccess) return {StatusCode::InvalidDevice, set_error};
    return {};
}

inline Status leave_device(const int previous, const bool changed, Status status) noexcept {
    if (!changed) return status;
    const auto error = cudaSetDevice(previous);
    if (status && error != cudaSuccess) return {StatusCode::RuntimeFailure, error};
    return status;
}

// Selects a resource's device for a multi-step operation and restores the
// caller's previous device on every return path.
class DeviceScope {
public:
    explicit DeviceScope(const int requested) noexcept : status_(enter_device(requested, previous_, changed_)),
                                                          active_(status_.ok()) {}
    ~DeviceScope() {
        if (active_) static_cast<void>(leave_device(previous_, changed_, {}));
    }
    DeviceScope(const DeviceScope&) = delete;
    DeviceScope& operator=(const DeviceScope&) = delete;
    [[nodiscard]] const Status& status() const noexcept { return status_; }
    [[nodiscard]] Status finish(Status status) noexcept {
        if (!active_) return status_;
        active_ = false;
        return leave_device(previous_, changed_, status);
    }
private:
    int previous_{-1};
    bool changed_{};
    Status status_{};
    bool active_{};
};

inline Status allocation_size(const std::size_t count, const std::size_t element_size,
                              std::size_t& bytes) noexcept {
    if (element_size != 0 && count > std::numeric_limits<std::size_t>::max() / element_size)
        return {StatusCode::InvalidArgument, cudaSuccess};
    bytes = count * element_size;
    return {};
}

inline Status validate_execution(const Execution& execution) noexcept {
    if (!execution.initialized() || execution.device_ordinal() < 0)
        return {StatusCode::InvalidDevice, cudaErrorInvalidDevice};
    int current = -1;
    const auto error = cudaGetDevice(&current);
    if (error != cudaSuccess) return {StatusCode::DeviceUnavailable, error};
    if (current != execution.device_ordinal()) return {StatusCode::InvalidDevice, cudaErrorInvalidDevice};
    return {};
}

inline Status validate_copy(const std::size_t available, const void* first, const void* second,
                            const std::size_t count, const std::size_t element_size,
                            std::size_t& bytes, const Execution& execution) noexcept {
    if (count > available) return {StatusCode::BufferTooSmall, cudaSuccess};
    const auto size_status = allocation_size(count, element_size, bytes);
    if (!size_status) return size_status;
    if (count != 0 && (first == nullptr || second == nullptr))
        return {StatusCode::InvalidArgument, cudaSuccess};
    if (count == 0) return {};
    return validate_execution(execution);
}

inline bool memory_ranges_overlap(const void* first, const std::size_t first_bytes,
                                 const void* second, const std::size_t second_bytes) noexcept {
    if (first_bytes == 0 || second_bytes == 0 || first == nullptr || second == nullptr) return false;
    const auto first_address = reinterpret_cast<std::uintptr_t>(first);
    const auto second_address = reinterpret_cast<std::uintptr_t>(second);
    if (first_bytes > std::numeric_limits<std::uintptr_t>::max() - first_address ||
        second_bytes > std::numeric_limits<std::uintptr_t>::max() - second_address) return true;
    return first_address < second_address + second_bytes && second_address < first_address + first_bytes;
}
}  // namespace resource_detail

// Move-only owner for ordinary CUDA device memory. Allocation and release are
// associated with the recorded device; the current device is restored when a
// resource operation temporarily selects that device. Existing contents are
// not preserved by reserve(). Callers must not use a view after reserve/reset.
template <typename T>
class DeviceBuffer {
    static_assert(!std::is_void_v<T>);
public:
    DeviceBuffer() noexcept = default;
    explicit DeviceBuffer(const int device_ordinal) noexcept : device_ordinal_(device_ordinal) {}
    ~DeviceBuffer() { static_cast<void>(reset()); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept { take(other); }
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            static_cast<void>(reset());
            take(other);
        }
        return *this;
    }

    [[nodiscard]] Status reserve(const int device_ordinal, const std::size_t count) noexcept {
        std::size_t bytes = 0;
        const auto size_status = resource_detail::allocation_size(count, sizeof(T), bytes);
        if (!size_status) return size_status;
        if (count <= capacity_ && (count == 0 || device_ordinal == device_ordinal_)) return {};
        if (pointer_ != nullptr && device_ordinal != device_ordinal_)
            return {StatusCode::InvalidDevice, cudaErrorInvalidDevice};
        if (device_ordinal < 0) return {StatusCode::InvalidDevice, cudaErrorInvalidDevice};
        int previous = -1;
        bool changed = false;
        auto status = resource_detail::enter_device(device_ordinal, previous, changed);
        if (!status) return status;
        T* replacement = nullptr;
        auto error = bytes == 0 ? cudaSuccess : cudaMalloc(reinterpret_cast<void**>(&replacement), bytes);
        if (error != cudaSuccess) {
            status = {StatusCode::AllocationFailure, error};
        } else if (pointer_ != nullptr) {
            error = cudaFree(pointer_);
            if (error != cudaSuccess) {
                static_cast<void>(cudaFree(replacement));
                status = {StatusCode::RuntimeFailure, error};
            } else {
                pointer_ = replacement;
                capacity_ = count;
                device_ordinal_ = device_ordinal;
            }
        } else {
            pointer_ = replacement;
            capacity_ = count;
            device_ordinal_ = device_ordinal;
        }
        return resource_detail::leave_device(previous, changed, status);
    }

    [[nodiscard]] Status reset() noexcept {
        if (pointer_ == nullptr) {
            capacity_ = 0;
            device_ordinal_ = -1;
            return {};
        }
        int previous = -1;
        bool changed = false;
        auto status = resource_detail::enter_device(device_ordinal_, previous, changed);
        if (!status) return status;
        const auto error = cudaFree(pointer_);
        if (error == cudaSuccess) {
            pointer_ = nullptr;
            capacity_ = 0;
            device_ordinal_ = -1;
        } else {
            status = {StatusCode::RuntimeFailure, error};
        }
        return resource_detail::leave_device(previous, changed, status);
    }

    [[nodiscard]] T* data() noexcept { return pointer_; }
    [[nodiscard]] const T* data() const noexcept { return pointer_; }
    [[nodiscard]] std::size_t size() const noexcept { return capacity_; }
    [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] int device_ordinal() const noexcept { return device_ordinal_; }
    [[nodiscard]] DeviceSpan<T> span() noexcept { return {pointer_, capacity_}; }
    [[nodiscard]] DeviceSpan<const T> span() const noexcept { return {pointer_, capacity_}; }

private:
    void take(DeviceBuffer& other) noexcept {
        pointer_ = std::exchange(other.pointer_, nullptr);
        capacity_ = std::exchange(other.capacity_, 0);
        device_ordinal_ = std::exchange(other.device_ordinal_, -1);
    }
    T* pointer_{};
    std::size_t capacity_{};
    int device_ordinal_{-1};
};

// Explicit page-locked host owner. Pinning is bounded by the caller's requested
// size and is never performed implicitly for user memory.
template <typename T>
class PinnedHostBuffer {
    static_assert(!std::is_void_v<T>);
public:
    PinnedHostBuffer() noexcept = default;
    ~PinnedHostBuffer() { static_cast<void>(reset()); }
    PinnedHostBuffer(const PinnedHostBuffer&) = delete;
    PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;
    PinnedHostBuffer(PinnedHostBuffer&& other) noexcept { take(other); }
    PinnedHostBuffer& operator=(PinnedHostBuffer&& other) noexcept {
        if (this != &other) {
            static_cast<void>(reset());
            take(other);
        }
        return *this;
    }

    [[nodiscard]] Status reserve(const std::size_t count) noexcept {
        std::size_t bytes = 0;
        const auto size_status = resource_detail::allocation_size(count, sizeof(T), bytes);
        if (!size_status) return size_status;
        if (count <= capacity_) return {};
        T* replacement = nullptr;
        const auto error = cudaHostAlloc(reinterpret_cast<void**>(&replacement), bytes, cudaHostAllocPortable);
        if (error != cudaSuccess) return {StatusCode::PinnedAllocationFailure, error};
        if (pointer_ != nullptr) {
            const auto free_error = cudaFreeHost(pointer_);
            if (free_error != cudaSuccess) {
                static_cast<void>(cudaFreeHost(replacement));
                return {StatusCode::RuntimeFailure, free_error};
            }
        }
        pointer_ = replacement;
        capacity_ = count;
        return {};
    }

    [[nodiscard]] Status reset() noexcept {
        if (pointer_ == nullptr) {
            capacity_ = 0;
            return {};
        }
        const auto error = cudaFreeHost(pointer_);
        if (error != cudaSuccess) return {StatusCode::RuntimeFailure, error};
        pointer_ = nullptr;
        capacity_ = 0;
        return {};
    }

    [[nodiscard]] T* data() noexcept { return pointer_; }
    [[nodiscard]] const T* data() const noexcept { return pointer_; }
    [[nodiscard]] std::size_t size() const noexcept { return capacity_; }
    [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] PinnedHostSpan<T> span() noexcept { return {pointer_, capacity_}; }
    [[nodiscard]] PinnedHostSpan<const T> span() const noexcept { return {pointer_, capacity_}; }

private:
    void take(PinnedHostBuffer& other) noexcept {
        pointer_ = std::exchange(other.pointer_, nullptr);
        capacity_ = std::exchange(other.capacity_, 0);
    }
    T* pointer_{};
    std::size_t capacity_{};
};

// Owns a nonblocking stream. close() reports asynchronous work errors; the
// destructor synchronizes this stream only before destroying it.
class OwnedStream {
public:
    OwnedStream() noexcept = default;
    ~OwnedStream() { static_cast<void>(close()); }
    OwnedStream(const OwnedStream&) = delete;
    OwnedStream& operator=(const OwnedStream&) = delete;
    OwnedStream(OwnedStream&& other) noexcept { take(other); }
    OwnedStream& operator=(OwnedStream&& other) noexcept {
        if (this != &other) {
            static_cast<void>(close());
            take(other);
        }
        return *this;
    }

    [[nodiscard]] Status create(const int device_ordinal) noexcept {
        if (stream_ != nullptr) return {StatusCode::InvalidArgument, cudaSuccess};
        int previous = -1;
        bool changed = false;
        auto status = resource_detail::enter_device(device_ordinal, previous, changed);
        if (!status) return status;
        const auto error = cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
        if (error != cudaSuccess) status = {StatusCode::RuntimeFailure, error};
        else device_ordinal_ = device_ordinal;
        return resource_detail::leave_device(previous, changed, status);
    }

    [[nodiscard]] Status synchronize() const noexcept {
        if (stream_ == nullptr) return {};
        int previous = -1;
        bool changed = false;
        auto status = resource_detail::enter_device(device_ordinal_, previous, changed);
        if (!status) return status;
        const auto error = cudaStreamSynchronize(stream_);
        if (error != cudaSuccess) status = {StatusCode::RuntimeFailure, error};
        return resource_detail::leave_device(previous, changed, status);
    }

    [[nodiscard]] Status close() noexcept {
        if (stream_ == nullptr) return {};
        auto status = synchronize();
        int previous = -1;
        bool changed = false;
        auto select_status = resource_detail::enter_device(device_ordinal_, previous, changed);
        if (!select_status) return status ? select_status : status;
        const auto error = cudaStreamDestroy(stream_);
        if (error != cudaSuccess && status) status = {StatusCode::RuntimeFailure, error};
        stream_ = nullptr;
        device_ordinal_ = -1;
        return resource_detail::leave_device(previous, changed, status);
    }

    [[nodiscard]] cudaStream_t get() const noexcept { return stream_; }
    [[nodiscard]] int device_ordinal() const noexcept { return device_ordinal_; }

private:
    void take(OwnedStream& other) noexcept {
        stream_ = std::exchange(other.stream_, nullptr);
        device_ordinal_ = std::exchange(other.device_ordinal_, -1);
    }
    cudaStream_t stream_{};
    int device_ordinal_{-1};
};

// Owning event intended for completion, not elapsed-time measurements. Its
// destructor releases the event handle; the owning stream and buffers must
// still outlive queued work.
class CompletionEvent {
public:
    CompletionEvent() noexcept = default;
    ~CompletionEvent() { static_cast<void>(reset()); }
    CompletionEvent(const CompletionEvent&) = delete;
    CompletionEvent& operator=(const CompletionEvent&) = delete;
    CompletionEvent(CompletionEvent&& other) noexcept { take(other); }
    CompletionEvent& operator=(CompletionEvent&& other) noexcept {
        if (this != &other) {
            static_cast<void>(reset());
            take(other);
        }
        return *this;
    }

    [[nodiscard]] Status create(const int device_ordinal) noexcept {
        if (event_ != nullptr) return {StatusCode::InvalidArgument, cudaSuccess};
        int previous = -1;
        bool changed = false;
        auto status = resource_detail::enter_device(device_ordinal, previous, changed);
        if (!status) return status;
        const auto error = cudaEventCreateWithFlags(&event_, cudaEventDisableTiming);
        if (error != cudaSuccess) status = {StatusCode::RuntimeFailure, error};
        else device_ordinal_ = device_ordinal;
        return resource_detail::leave_device(previous, changed, status);
    }

    [[nodiscard]] Status record(const cudaStream_t stream) noexcept {
        if (event_ == nullptr) return {StatusCode::InvalidArgument, cudaSuccess};
        int previous = -1;
        bool changed = false;
        auto status = resource_detail::enter_device(device_ordinal_, previous, changed);
        if (!status) return status;
        const auto error = cudaEventRecord(event_, stream);
        if (error != cudaSuccess) status = {StatusCode::RuntimeFailure, error};
        return resource_detail::leave_device(previous, changed, status);
    }

    [[nodiscard]] Status query() const noexcept {
        if (event_ == nullptr) return {StatusCode::InvalidArgument, cudaSuccess};
        int previous = -1;
        bool changed = false;
        auto status = resource_detail::enter_device(device_ordinal_, previous, changed);
        if (!status) return status;
        const auto error = cudaEventQuery(event_);
        if (error == cudaErrorNotReady) status = {StatusCode::OperationPending, error};
        else if (error != cudaSuccess) status = {StatusCode::RuntimeFailure, error};
        return resource_detail::leave_device(previous, changed, status);
    }

    [[nodiscard]] Status wait() const noexcept {
        if (event_ == nullptr) return {StatusCode::InvalidArgument, cudaSuccess};
        int previous = -1;
        bool changed = false;
        auto status = resource_detail::enter_device(device_ordinal_, previous, changed);
        if (!status) return status;
        const auto error = cudaEventSynchronize(event_);
        if (error != cudaSuccess) status = {StatusCode::RuntimeFailure, error};
        return resource_detail::leave_device(previous, changed, status);
    }

    [[nodiscard]] Status wait_on(const cudaStream_t stream) const noexcept {
        if (event_ == nullptr) return {StatusCode::InvalidArgument, cudaSuccess};
        int previous = -1;
        bool changed = false;
        auto status = resource_detail::enter_device(device_ordinal_, previous, changed);
        if (!status) return status;
        const auto error = cudaStreamWaitEvent(stream, event_, 0);
        if (error != cudaSuccess) status = {StatusCode::RuntimeFailure, error};
        return resource_detail::leave_device(previous, changed, status);
    }

    [[nodiscard]] Status reset() noexcept {
        if (event_ == nullptr) return {};
        int previous = -1;
        bool changed = false;
        auto status = resource_detail::enter_device(device_ordinal_, previous, changed);
        if (!status) return status;
        const auto error = cudaEventDestroy(event_);
        if (error == cudaSuccess) {
            event_ = nullptr;
            device_ordinal_ = -1;
        } else status = {StatusCode::RuntimeFailure, error};
        return resource_detail::leave_device(previous, changed, status);
    }

    [[nodiscard]] cudaEvent_t get() const noexcept { return event_; }
    [[nodiscard]] int device_ordinal() const noexcept { return device_ordinal_; }

private:
    void take(CompletionEvent& other) noexcept {
        event_ = std::exchange(other.event_, nullptr);
        device_ordinal_ = std::exchange(other.device_ordinal_, -1);
    }
    cudaEvent_t event_{};
    int device_ordinal_{-1};
};

template <typename T>
[[nodiscard]] Status copy_to_device_async(DeviceSpan<T> destination, PinnedHostSpan<const T> source,
                                          const Execution& execution) noexcept {
    std::size_t bytes = 0;
    auto status = resource_detail::validate_copy(destination.size(), source.data(), destination.data(), source.size(),
                                                  sizeof(T), bytes, execution);
    if (!status || bytes == 0) return status;
    const auto error = cudaMemcpyAsync(destination.data(), source.data(), bytes, cudaMemcpyHostToDevice, execution.stream());
    return error == cudaSuccess ? Status{} : Status{StatusCode::RuntimeFailure, error};
}

template <typename T>
[[nodiscard]] Status copy_to_host_async(PinnedHostSpan<T> destination, DeviceSpan<const T> source,
                                        const Execution& execution) noexcept {
    std::size_t bytes = 0;
    auto status = resource_detail::validate_copy(destination.size(), destination.data(), source.data(), source.size(),
                                                  sizeof(T), bytes, execution);
    if (!status || bytes == 0) return status;
    const auto error = cudaMemcpyAsync(destination.data(), source.data(), bytes, cudaMemcpyDeviceToHost, execution.stream());
    return error == cudaSuccess ? Status{} : Status{StatusCode::RuntimeFailure, error};
}

template <typename T>
[[nodiscard]] Status copy_device_to_device_async(DeviceSpan<T> destination, DeviceSpan<const T> source,
                                                 const Execution& execution) noexcept {
    std::size_t bytes = 0;
    auto status = resource_detail::validate_copy(destination.size(), destination.data(), source.data(), source.size(),
                                                  sizeof(T), bytes, execution);
    if (!status || bytes == 0) return status;
    if (destination.data() == source.data()) return {};
    if (resource_detail::memory_ranges_overlap(destination.data(), bytes, source.data(), bytes))
        return {StatusCode::InvalidArgument, cudaSuccess};
    const auto error = cudaMemcpyAsync(destination.data(), source.data(), bytes, cudaMemcpyDeviceToDevice, execution.stream());
    return error == cudaSuccess ? Status{} : Status{StatusCode::RuntimeFailure, error};
}

// Pageable host transfers are deliberately synchronous. Callers that need a
// nonblocking copy must supply PinnedHostSpan and retain it through completion.
template <typename T>
[[nodiscard]] Status copy_to_device(DeviceSpan<T> destination, HostSpan<const T> source,
                                    const Execution& execution) noexcept {
    std::size_t bytes = 0;
    auto status = resource_detail::validate_copy(destination.size(), source.data(), destination.data(), source.size(),
                                                  sizeof(T), bytes, execution);
    if (!status || bytes == 0) return status;
    auto error = cudaMemcpyAsync(destination.data(), source.data(), bytes, cudaMemcpyHostToDevice, execution.stream());
    if (error == cudaSuccess) error = cudaStreamSynchronize(execution.stream());
    return error == cudaSuccess ? Status{} : Status{StatusCode::RuntimeFailure, error};
}

template <typename T>
[[nodiscard]] Status copy_to_host(HostSpan<T> destination, DeviceSpan<const T> source,
                                  const Execution& execution) noexcept {
    std::size_t bytes = 0;
    auto status = resource_detail::validate_copy(destination.size(), destination.data(), source.data(), source.size(),
                                                  sizeof(T), bytes, execution);
    if (!status || bytes == 0) return status;
    auto error = cudaMemcpyAsync(destination.data(), source.data(), bytes, cudaMemcpyDeviceToHost, execution.stream());
    if (error == cudaSuccess) error = cudaStreamSynchronize(execution.stream());
    return error == cudaSuccess ? Status{} : Status{StatusCode::RuntimeFailure, error};
}

}  // namespace pernix::cuda

#endif  // PERNIX_CUDA_RESOURCES_HPP
