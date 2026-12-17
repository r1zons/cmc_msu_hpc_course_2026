#ifdef WAVE_OPTIMIZED
#include "wave_optimized.hpp"
namespace solver = wave_opt;
#else
#include "wave.hpp"
namespace solver = wave;
#endif

#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

std::string value(int argc, char** argv, const std::string& option) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (argv[i] == option) return argv[i + 1];
    }
    throw std::invalid_argument("missing test argument " + option);
}

}  // namespace

// Compiled in place of the CLI only in the temporary comparison sources.
int main(int argc, char** argv) {
    const wave::Config config{
        static_cast<std::size_t>(std::stoull(value(argc, argv, "--n"))),
        std::stod(value(argc, argv, "--lx")),
        std::stod(value(argc, argv, "--ly")),
        std::stod(value(argc, argv, "--lz")),
        std::stod(value(argc, argv, "--time")),
        static_cast<std::size_t>(std::stoull(value(argc, argv, "--steps"))),
        std::stoi(value(argc, argv, "--threads")),
    };
    const auto result = solver::solve(config);
    const char* path = std::getenv("WAVE_TEST_DUMP");
    if (!path) throw std::runtime_error("WAVE_TEST_DUMP is required");
    std::ofstream dump(path, std::ios::binary);
    dump.write(reinterpret_cast<const char*>(result.final_layer.data()),
               result.final_layer.size() * sizeof(double));
    dump.close();
    if (!dump) throw std::runtime_error("field dump failed");
    std::cout << std::setprecision(17)
              << "max_absolute_error=" << solver::max_absolute_error(result, config)
              << '\n';
}
