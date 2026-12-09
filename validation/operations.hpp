#ifndef PERNIX_VALIDATION_OPERATIONS_HPP
#define PERNIX_VALIDATION_OPERATIONS_HPP

#include <array>
#include <cstdint>
#include <string_view>

namespace pernix::validation {
enum class Operation : std::uint8_t {
    Compress,
    Decompress,
    Quantize,
    Dequantize,
    Pack,
    Unpack,
};

inline constexpr std::array<Operation, 6> kOperations{
    Operation::Compress, Operation::Decompress, Operation::Quantize, Operation::Dequantize, Operation::Pack, Operation::Unpack,
};

constexpr std::string_view operation_name(const Operation operation) noexcept {
    switch (operation) {
        case Operation::Compress:
            return "compress";
        case Operation::Decompress:
            return "decompress";
        case Operation::Quantize:
            return "quantize";
        case Operation::Dequantize:
            return "dequantize";
        case Operation::Pack:
            return "pack";
        case Operation::Unpack:
            return "unpack";
    }
    return "unknown";
}

constexpr bool uses_float_values(const Operation operation) noexcept {
    return operation == Operation::Compress || operation == Operation::Decompress || operation == Operation::Quantize ||
           operation == Operation::Dequantize;
}

enum class ValueType : std::uint8_t {
    Float32,
    Float64,
    Signed32,
    Raw32,
};

constexpr std::string_view value_type_name(const ValueType value_type) noexcept {
    switch (value_type) {
        case ValueType::Float32:
            return "f32";
        case ValueType::Float64:
            return "f64";
        case ValueType::Signed32:
            return "i32";
        case ValueType::Raw32:
            return "u32";
    }
    return "unknown";
}

enum class SignMode : std::uint8_t {
    NotApplicable,
    Signed,
    Unsigned,
};

constexpr std::string_view sign_mode_name(const SignMode sign_mode) noexcept {
    switch (sign_mode) {
        case SignMode::NotApplicable:
            return "none";
        case SignMode::Signed:
            return "signed";
        case SignMode::Unsigned:
            return "unsigned";
    }
    return "unknown";
}
}  // namespace pernix::validation

#endif  // PERNIX_VALIDATION_OPERATIONS_HPP
