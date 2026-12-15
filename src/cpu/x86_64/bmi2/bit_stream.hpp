#ifndef PERNIX_CPU_X86_64_BMI2_BIT_STREAM_HPP
#define PERNIX_CPU_X86_64_BMI2_BIT_STREAM_HPP

#include <pernix/detail/scalar_codec.hpp>

#include <cstddef>
#include <span>

namespace pernix::internal::bmi2_stage {
class StreamWriter {
public:
    explicit StreamWriter(const std::span<u8> output) noexcept : output_(output) {}

    void push(const u64 value, const unsigned count) noexcept {
        const unsigned combined_bits = held_bits_ + count;
        word_ |= value << held_bits_;
        if (combined_bits >= 64U) {
            pernix::detail::scalar::store_little_endian_word(word_, output_, written_);
            written_ += sizeof(u64);
            held_bits_ = combined_bits - 64U;
            word_ = held_bits_ == 0 ? 0 : value >> (count - held_bits_);
        } else {
            held_bits_ = combined_bits;
        }
    }

    void finish() noexcept {
        const std::size_t tail_bytes = (held_bits_ + 7U) / 8U;
        for (std::size_t index = 0; index < tail_bytes; ++index) {
            output_[written_ + index] = static_cast<u8>(word_ >> (index * 8U));
        }
        written_ += tail_bytes;
        for (std::size_t index = written_; index < output_.size(); ++index) output_[index] = u8{0};
    }

private:
    std::span<u8> output_;
    std::size_t written_ = 0;
    u64 word_ = 0;
    unsigned held_bits_ = 0;
};

class StreamReader {
public:
    explicit StreamReader(const std::span<const u8> input) noexcept : input_(input) {}

    u64 read(const unsigned count) noexcept {
        const std::size_t byte_offset = bit_offset_ / 8U;
        const unsigned bit_shift = static_cast<unsigned>(bit_offset_ % 8U);
        u64 value = pernix::detail::scalar::load_little_endian_word(input_, byte_offset) >> bit_shift;
        if (bit_shift != 0U && count > 64U - bit_shift && byte_offset + sizeof(u64) < input_.size()) {
            value |= static_cast<u64>(input_[byte_offset + sizeof(u64)]) << (64U - bit_shift);
        }
        if (count < 64U) value &= (u64{1} << count) - 1U;
        bit_offset_ += count;
        return value;
    }

private:
    std::span<const u8> input_;
    std::size_t bit_offset_ = 0;
};
}  // namespace pernix::internal::bmi2_stage

#endif  // PERNIX_CPU_X86_64_BMI2_BIT_STREAM_HPP
