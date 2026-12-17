#include "wave_cli.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace wave {
namespace cli {

std::size_t parse_size(const std::string& value, const std::string& option) {
    if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
        throw std::invalid_argument("invalid nonnegative integer for " + option + ": " + value);
    }
    unsigned long long number;
    try {
        number = std::stoull(value);
    } catch (const std::out_of_range&) {
        throw std::out_of_range("integer too large for " + option + ": " + value);
    }
    if (number > std::numeric_limits<std::size_t>::max()) {
        throw std::out_of_range("integer too large for " + option + ": " + value);
    }
    return static_cast<std::size_t>(number);
}

double parse_double(const std::string& value, const std::string& option) {
    std::size_t consumed = 0;
    double number = 0.0;
    try {
        number = std::stod(value, &consumed);
    } catch (const std::logic_error&) {
        throw std::invalid_argument("invalid floating-point value for " + option +
                                    ": " + value);
    }
    if (consumed != value.size()) {
        throw std::invalid_argument("invalid floating-point value for " + option +
                                    ": " + value);
    }
    return number;
}

int parse_positive_int(const std::string& value, const std::string& option) {
    const auto number = parse_size(value, option);
    if (number == 0 || number > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("expected positive integer for " + option + ": " + value);
    }
    return static_cast<int>(number);
}

double parse_positive_double(const std::string& value, const std::string& option) {
    const auto number = parse_double(value, option);
    if (!std::isfinite(number) || number <= 0.0) {
        throw std::invalid_argument("expected positive finite number for " + option + ": " + value);
    }
    return number;
}

std::array<int, 3> parse_dimensions(const std::string& value) {
    const auto x = value.find('x');
    const auto y = x == std::string::npos ? x : value.find('x', x + 1);
    if (y == std::string::npos) {
        throw std::invalid_argument("expected Px x Py x Pz for --dims: " + value);
    }
    return {parse_positive_int(value.substr(0, x), "--dims"),
            parse_positive_int(value.substr(x + 1, y - x - 1), "--dims"),
            parse_positive_int(value.substr(y + 1), "--dims")};
}

}  // namespace cli
}  // namespace wave
