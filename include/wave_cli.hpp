#ifndef WAVE_CLI_HPP
#define WAVE_CLI_HPP

#include <array>
#include <cstddef>
#include <string>

namespace wave {
namespace cli {

std::size_t parse_size(const std::string& value, const std::string& option);
double parse_double(const std::string& value, const std::string& option);
int parse_positive_int(const std::string& value, const std::string& option);
double parse_positive_double(const std::string& value, const std::string& option);
std::array<int, 3> parse_dimensions(const std::string& value);

}  // namespace cli
}  // namespace wave

#endif
