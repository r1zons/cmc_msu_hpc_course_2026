#ifndef WAVE_HPP
#define WAVE_HPP

#include "wave_timing.hpp"

#include <cstddef>
#include <iosfwd>
#include <string>
#include <vector>

namespace wave {

struct Config {
    std::size_t n = 0;
    double lx = 0.0;
    double ly = 0.0;
    double lz = 0.0;
    double final_time = 0.0;
    std::size_t steps = 0;
    int threads = 0;
};

struct Grid {
    std::size_t side = 0;
    std::size_t node_count = 0;
    double hx = 0.0;
    double hy = 0.0;
    double hz = 0.0;
};

struct Result {
    Grid grid;
    std::vector<double> final_layer;
    double elapsed_seconds = 0.0;
    int effective_threads = 0;
};

struct StepVerification {
    std::vector<double> errors;
    double elapsed_seconds = 0.0;
};

// Returns an empty string when the configuration is valid.
std::string validate_config(const Config& config);
Grid make_grid(const Config& config);
double exact_solution(double x, double y, double z, double time,
                      const Config& config);
std::vector<double> sine_axis(std::size_t count, double spacing, double length,
                              std::size_t offset = 0);
Result solve(const Config& config, StepVerification* verification = nullptr,
             Timing* times = nullptr);
double max_absolute_error(const Result& result, const Config& config);
double max_absolute_error(const Grid& grid, const double* layer,
                          const Config& config);
void verify_step(StepVerification& verification, const Config& config,
                 const Grid& grid, const double* layer, std::size_t step);
// Rejects nonfinite final or step errors after parallel work has finished.
void check_errors(double final_error, const StepVerification& verification);
void write_step_verification(std::ostream& out,
                             const StepVerification& verification);
std::size_t index(const Grid& grid, std::size_t i, std::size_t j,
                  std::size_t k);

}  // namespace wave

#endif
