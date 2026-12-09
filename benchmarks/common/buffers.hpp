#ifndef PERNIX_BENCHMARKS_COMMON_BUFFERS_HPP
#define PERNIX_BENCHMARKS_COMMON_BUFFERS_HPP

#include <cstddef>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <utility>

namespace pernix::benchmarks {
template <typename T, std::size_t Alignment = 64>
class AlignedBuffer {
    static_assert(Alignment >= alignof(T));

public:
    explicit AlignedBuffer(const std::size_t size) : size_(size) {
        if (size_ > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::bad_array_new_length{};
        }
        if (size_ != 0) {
            data_ = static_cast<T*>(::operator new[](size_ * sizeof(T), std::align_val_t{Alignment}));
            std::uninitialized_value_construct_n(data_, size_);
        }
    }

    AlignedBuffer(const AlignedBuffer&)            = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    AlignedBuffer(AlignedBuffer&& other) noexcept : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0)) {}

    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            release();
            data_ = std::exchange(other.data_, nullptr);
            size_ = std::exchange(other.size_, 0);
        }
        return *this;
    }

    ~AlignedBuffer() { release(); }

    T* data() noexcept { return data_; }

    const T* data() const noexcept { return data_; }

    std::size_t size() const noexcept { return size_; }

    std::span<T> span() noexcept { return {data_, size_}; }

    std::span<const T> span() const noexcept { return {data_, size_}; }

private:
    void release() noexcept {
        if (data_ != nullptr) {
            std::destroy_n(data_, size_);
            ::operator delete[](data_, std::align_val_t{Alignment});
            data_ = nullptr;
            size_ = 0;
        }
    }

    T* data_          = nullptr;
    std::size_t size_ = 0;
};
}  // namespace pernix::benchmarks

#endif  // PERNIX_BENCHMARKS_COMMON_BUFFERS_HPP
