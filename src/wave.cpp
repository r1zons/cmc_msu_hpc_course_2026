#include "wave.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace wave {
namespace {

constexpr double pi = 3.141592653589793238462643383279502884;

bool multiply_overflows(std::size_t a, std::size_t b) {
    return a != 0 && b > std::numeric_limits<std::size_t>::max() / a;
}

double absolute_error(double value, double exact) {
    const double error = std::abs(value - exact);
    return std::isfinite(error) ? error : std::numeric_limits<double>::infinity();
}

double wall_time() {
#ifdef _OPENMP
    return omp_get_wtime();
#else
    const auto now = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(now.time_since_epoch()).count();
#endif
}

double laplacian(const std::vector<double>& layer, const Grid& grid,
                 std::size_t i, std::size_t j, std::size_t k) {
    const std::size_t p = index(grid, i, j, k);
    const std::size_t stride_i = grid.side * grid.side;
    const std::size_t stride_j = grid.side;
    const double center = layer[p];
    return (layer[p - stride_i] - 2.0 * center + layer[p + stride_i]) /
               (grid.hx * grid.hx) +
           (layer[p - stride_j] - 2.0 * center + layer[p + stride_j]) /
               (grid.hy * grid.hy) +
           (layer[p - 1] - 2.0 * center + layer[p + 1]) /
               (grid.hz * grid.hz);
}

}  // namespace

std::string validate_config(const Config& config) {
    if (config.n < 2) {
        return "N must be at least 2";
    }
    if (config.steps < 1) {
        return "the number of time steps must be at least 1";
    }
    if (config.threads < 1) {
        return "the number of OpenMP threads must be at least 1";
    }
    if (!std::isfinite(config.lx) || config.lx <= 0.0 ||
        !std::isfinite(config.ly) || config.ly <= 0.0 ||
        !std::isfinite(config.lz) || config.lz <= 0.0) {
        return "all domain lengths must be positive and finite";
    }
    if (!std::isfinite(config.final_time) || config.final_time <= 0.0) {
        return "physical final time must be positive and finite";
    }

    if (config.n == std::numeric_limits<std::size_t>::max()) {
        return "N is too large";
    }
    const std::size_t side = config.n + 1;
    if (multiply_overflows(side, side) ||
        multiply_overflows(side * side, side)) {
        return "grid node count overflows size_t";
    }
    const std::size_t nodes = side * side * side;
    if (multiply_overflows(nodes, sizeof(double)) ||
        multiply_overflows(nodes * sizeof(double), 2)) {
        return "storage size for two layers overflows size_t";
    }

    const double hx = config.lx / static_cast<double>(config.n);
    const double hy = config.ly / static_cast<double>(config.n);
    const double hz = config.lz / static_cast<double>(config.n);
    const double tau = config.final_time / static_cast<double>(config.steps);
    if (hx == 0.0 || hy == 0.0 || hz == 0.0 || tau == 0.0) {
        return "grid spacing or time step underflows to zero";
    }
    const double cfl = tau * tau *
                       (1.0 / (hx * hx) + 1.0 / (hy * hy) +
                        1.0 / (hz * hz));
    if (!std::isfinite(cfl)) {
        return "CFL expression is not finite";
    }
    const double tolerance = 64.0 * std::numeric_limits<double>::epsilon();
    if (cfl > 1.0 + tolerance) {
        std::ostringstream message;
        message << "CFL stability condition violated: tau^2 * (1/hx^2 + "
                   "1/hy^2 + 1/hz^2) = "
                << std::setprecision(std::numeric_limits<double>::max_digits10)
                << cfl << " > 1";
        return message.str();
    }
    return {};
}

Grid make_grid(const Config& config) {
    const std::string error = validate_config(config);
    if (!error.empty()) {
        throw std::invalid_argument(error);
    }
    const std::size_t side = config.n + 1;
    return {side,
            side * side * side,
            config.lx / static_cast<double>(config.n),
            config.ly / static_cast<double>(config.n),
            config.lz / static_cast<double>(config.n)};
}

std::size_t index(const Grid& grid, std::size_t i, std::size_t j,
                  std::size_t k) {
    return (i * grid.side + j) * grid.side + k;
}

double exact_solution(double x, double y, double z, double time,
                      const Config& config) {
    const double frequency =
        pi * std::sqrt(1.0 / (config.lx * config.lx) +
                       1.0 / (config.ly * config.ly) +
                       1.0 / (config.lz * config.lz));
    return std::sin(pi * x / config.lx) * std::sin(pi * y / config.ly) *
           std::sin(pi * z / config.lz) * std::cos(frequency * time);
}

std::vector<double> sine_axis(std::size_t count, double spacing, double length,
                              std::size_t offset) {
    std::vector<double> values(count);
    for (std::size_t i = 0; i < count; ++i) {
        const double coordinate = static_cast<double>(offset + i) * spacing;
        values[i] = std::sin(pi * coordinate / length);
    }
    return values;
}

Result solve(const Config& config, StepVerification* verification, Timing* times) {
    if (verification) {
        *verification = {};
    }
    PhaseTimer release(times, cleanup, false);
    PhaseTimer setup_timer(times, setup);
    const Grid grid = make_grid(config);
    setup_timer.stop();
    PhaseTimer allocate(times, allocation);
    std::vector<double> previous(grid.node_count, 0.0);
    std::vector<double> current(grid.node_count, 0.0);
    allocate.stop();

    // Only interior nodes are initialized; all six faces stay exactly zero.
    PhaseTimer initialize(times, initialization);
#ifdef _OPENMP
#pragma omp parallel for collapse(3) schedule(static) num_threads(config.threads)
#endif
    for (std::size_t i = 1; i < config.n; ++i) {
        for (std::size_t j = 1; j < config.n; ++j) {
            for (std::size_t k = 1; k < config.n; ++k) {
                const double x = static_cast<double>(i) * grid.hx;
                const double y = static_cast<double>(j) * grid.hy;
                const double z = static_cast<double>(k) * grid.hz;
                previous[index(grid, i, j, k)] =
                    std::sin(pi * x / config.lx) *
                    std::sin(pi * y / config.ly) *
                    std::sin(pi * z / config.lz);
            }
        }
    }
    initialize.stop();

    int effective_threads = 1;
#ifdef _OPENMP
    PhaseTimer team(times, team_setup);
#pragma omp parallel num_threads(config.threads)
    {
#pragma omp single
        effective_threads = omp_get_num_threads();
    }
    team.stop();
#endif

    const double tau = config.final_time / static_cast<double>(config.steps);
    const double tau_squared = tau * tau;
    const double start = wall_time();

    PhaseTimer first(times, first_step);
#ifdef _OPENMP
#pragma omp parallel for collapse(3) schedule(static) num_threads(config.threads)
#endif
    for (std::size_t i = 1; i < config.n; ++i) {
        for (std::size_t j = 1; j < config.n; ++j) {
            for (std::size_t k = 1; k < config.n; ++k) {
                const std::size_t p = index(grid, i, j, k);
                current[p] = previous[p] +
                             0.5 * tau_squared *
                                 laplacian(previous, grid, i, j, k);
            }
        }
    }
    first.stop();
    if (verification) {
        verify_step(*verification, config, grid, current.data(), 1);
    }

    for (std::size_t time_step = 1; time_step < config.steps; ++time_step) {
        PhaseTimer later(times, later_steps);
#ifdef _OPENMP
#pragma omp parallel for collapse(3) schedule(static) num_threads(config.threads)
#endif
        for (std::size_t i = 1; i < config.n; ++i) {
            for (std::size_t j = 1; j < config.n; ++j) {
                for (std::size_t k = 1; k < config.n; ++k) {
                    const std::size_t p = index(grid, i, j, k);
                    previous[p] = 2.0 * current[p] - previous[p] +
                                  tau_squared *
                                      laplacian(current, grid, i, j, k);
                }
            }
        }
        later.stop();
        PhaseTimer rotate(times, rotate_layers);
        previous.swap(current);
        rotate.stop();
        if (verification) {
            verify_step(*verification, config, grid, current.data(),
                        time_step + 1);
        }
    }

    double elapsed = wall_time() - start;
    if (verification) {
        elapsed -= verification->elapsed_seconds;
        if (times) (*times)[wave::verification] += verification->elapsed_seconds;
    }
    release.start();
    return {grid, std::move(current), elapsed, effective_threads};
}

double max_absolute_error(const Result& result, const Config& config) {
    return max_absolute_error(result.grid, result.final_layer.data(), config);
}

double max_absolute_error(const Grid& grid, const double* layer,
                          const Config& config) {
    const auto sx = sine_axis(grid.side, grid.hx, config.lx);
    const auto sy = sine_axis(grid.side, grid.hy, config.ly);
    const auto sz = sine_axis(grid.side, grid.hz, config.lz);
    const double frequency =
        pi * std::sqrt(1.0 / (config.lx * config.lx) +
                       1.0 / (config.ly * config.ly) +
                       1.0 / (config.lz * config.lz));
    const double amplitude = std::cos(frequency * config.final_time);
    double maximum = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(max : maximum) schedule(static) \
    num_threads(config.threads)
#endif
    for (std::size_t i = 0; i <= config.n; ++i) {
        for (std::size_t j = 0; j <= config.n; ++j) {
            const double xy = sx[i] * sy[j];
            for (std::size_t k = 0; k <= config.n; ++k) {
                const double exact = xy * sz[k] * amplitude;
                const double error =
                    absolute_error(layer[index(grid, i, j, k)], exact);
                maximum = std::max(maximum, error);
            }
        }
    }
    return maximum;
}

void verify_step(StepVerification& verification, const Config& config,
                 const Grid& grid, const double* layer, std::size_t step) {
    const double start = wall_time();
    const double tau = config.final_time / static_cast<double>(config.steps);
    const double time = step == config.steps ? config.final_time : step * tau;
    double maximum = 0.0;
    for (std::size_t i = 0; i <= config.n; ++i) {
        for (std::size_t j = 0; j <= config.n; ++j) {
            for (std::size_t k = 0; k <= config.n; ++k) {
                const double exact = exact_solution(i * grid.hx, j * grid.hy,
                                                    k * grid.hz, time, config);
                const double error =
                    absolute_error(layer[index(grid, i, j, k)], exact);
                maximum = std::max(maximum, error);
            }
        }
    }
    verification.errors.push_back(maximum);
    verification.elapsed_seconds += wall_time() - start;
}

void check_errors(double final_error, const StepVerification& verification) {
    if (!std::isfinite(final_error)) {
        throw std::runtime_error("non-finite final result");
    }
    for (double step_error : verification.errors) {
        if (!std::isfinite(step_error)) {
            throw std::runtime_error("non-finite step verification error");
        }
    }
}

void write_step_verification(std::ostream& out,
                             const StepVerification& verification) {
    for (std::size_t i = 0; i < verification.errors.size(); ++i) {
        out << "step_" << i + 1 << "_max_absolute_error="
            << verification.errors[i] << '\n';
    }
    out << "step_verification_seconds=" << verification.elapsed_seconds << '\n';
}

}  // namespace wave
