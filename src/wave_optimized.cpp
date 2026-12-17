#include "wave_optimized.hpp"

#include <algorithm>
#include <cmath>
#include <new>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace wave_opt {
namespace {

constexpr std::size_t layer_alignment = 64;
constexpr double pi = 3.141592653589793238462643383279502884;

wave::Clock::time_point begin_loop(wave::Timing* times) {
    wave::Clock::time_point start{};
    if (times) {
#ifdef _OPENMP
#pragma omp master
#endif
        start = wave::Clock::now();
#ifdef _OPENMP
#pragma omp barrier
#endif
    }
    return start;
}

void end_loop(wave::Timing* times, wave::Phase phase, wave::Clock::time_point start) {
    // The worksharing loop or single region already waited for all writers.
    if (times) {
#ifdef _OPENMP
#pragma omp master
#endif
        (*times)[phase] += wave::seconds_since(start);
    }
}

}  // namespace

AlignedLayer::AlignedLayer(std::size_t size)
    : size_(size),
      data_(static_cast<double*>(::operator new[](
          size * sizeof(double), std::align_val_t{layer_alignment}))) {}

void AlignedLayer::AlignedDelete::operator()(double* pointer) const noexcept {
    ::operator delete[](pointer, std::align_val_t{layer_alignment});
}

Result solve(const wave::Config& config, wave::StepVerification* verification,
             wave::Timing* times) {
    if (verification) {
        *verification = {};
    }
    wave::PhaseTimer release(times, wave::cleanup, false);
    wave::PhaseTimer setup(times, wave::setup);
    const wave::Grid grid = wave::make_grid(config);
    setup.stop();
    wave::PhaseTimer allocation(times, wave::allocation);
    if (verification) {
        // Keep push_back from allocating inside the OpenMP region.
        verification->errors.reserve(config.steps);
    }
    AlignedLayer layer_a(grid.node_count);
    AlignedLayer layer_b(grid.node_count);
    allocation.stop();

    double* previous = layer_a.data();
    double* current = layer_b.data();

    const std::size_t side = grid.side;
    const std::size_t stride_i = side * side;
    const std::size_t stride_j = side;
    const double tau = config.final_time / static_cast<double>(config.steps);
    const double tau_squared = tau * tau;
    const double weight_i = tau_squared / (grid.hx * grid.hx);
    const double weight_j = tau_squared / (grid.hy * grid.hy);
    const double weight_k = tau_squared / (grid.hz * grid.hz);
    const double first_center =
        1.0 - (weight_i + weight_j + weight_k);
    const double next_center =
        2.0 - 2.0 * (weight_i + weight_j + weight_k);

    int effective_threads = 1;
#ifdef _OPENMP
    double start = 0.0;
#endif
    double elapsed = 0.0;
    wave::PhaseTimer team(times, wave::team_setup);

#ifdef _OPENMP
#pragma omp parallel num_threads(config.threads) \
    shared(previous, current, effective_threads, start, elapsed)
#endif
    {
#ifdef _OPENMP
#pragma omp master
#endif
        team.stop();
        auto phase = begin_loop(times);
        // Match the stencil's iteration range; fold in the two boundary slabs.
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (std::size_t i = 1; i < config.n; ++i) {
            const std::size_t slab_begin = (i == 1 ? 0 : i) * stride_i;
            const std::size_t slab_end =
                (i + 1 == config.n ? side : i + 1) * stride_i;
#ifdef _OPENMP
#pragma omp simd
#endif
            for (std::size_t p = slab_begin; p < slab_end; ++p) {
                previous[p] = 0.0;
                current[p] = 0.0;
            }
        }
        end_loop(times, wave::zero_layers, phase);

        // Initial u^0 setup is intentionally outside the measured solve time.
        phase = begin_loop(times);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (std::size_t i = 1; i < config.n; ++i) {
            const double sin_i =
                std::sin(pi * static_cast<double>(i) / config.n);
            for (std::size_t j = 1; j < config.n; ++j) {
                const double sin_ij =
                    sin_i * std::sin(pi * static_cast<double>(j) / config.n);
                const std::size_t row = (i * side + j) * side;
#ifdef _OPENMP
#pragma omp simd
#endif
                for (std::size_t k = 1; k < config.n; ++k) {
                    previous[row + k] =
                        sin_ij * std::sin(pi * static_cast<double>(k) / config.n);
                }
            }
        }
        end_loop(times, wave::initialization, phase);

#ifdef _OPENMP
#pragma omp master
        {
            effective_threads = omp_get_num_threads();
            start = omp_get_wtime();
        }
#pragma omp barrier
#else
        const auto start = wave::Clock::now();
#endif

        phase = begin_loop(times);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (std::size_t i = 1; i < config.n; ++i) {
            for (std::size_t j = 1; j < config.n; ++j) {
                const std::size_t row = (i * side + j) * side;
#ifdef _OPENMP
#pragma omp simd
#endif
                for (std::size_t k = 1; k < config.n; ++k) {
                    const std::size_t p = row + k;
                    current[p] =
                        first_center * previous[p] +
                        0.5 * weight_i *
                            (previous[p - stride_i] + previous[p + stride_i]) +
                        0.5 * weight_j *
                            (previous[p - stride_j] + previous[p + stride_j]) +
                        0.5 * weight_k *
                            (previous[p - 1] + previous[p + 1]);
                }
            }
        }
        end_loop(times, wave::first_step, phase);

        if (verification) {
#ifdef _OPENMP
#pragma omp single
#endif
            wave::verify_step(*verification, config, grid, current, 1);
        }
        for (std::size_t time_step = 1; time_step < config.steps;
             ++time_step) {
            phase = begin_loop(times);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (std::size_t i = 1; i < config.n; ++i) {
                for (std::size_t j = 1; j < config.n; ++j) {
                    const std::size_t row = (i * side + j) * side;
#ifdef _OPENMP
#pragma omp simd
#endif
                    for (std::size_t k = 1; k < config.n; ++k) {
                        const std::size_t p = row + k;
                        // The old layer is read only at the destination point.
                        previous[p] =
                            next_center * current[p] - previous[p] +
                            weight_i *
                                (current[p - stride_i] + current[p + stride_i]) +
                            weight_j *
                                (current[p - stride_j] + current[p + stride_j]) +
                            weight_k * (current[p - 1] + current[p + 1]);
                    }
                }
            }
            end_loop(times, wave::later_steps, phase);
            phase = begin_loop(times);
#ifdef _OPENMP
#pragma omp single
#endif
            std::swap(previous, current);
            end_loop(times, wave::rotate_layers, phase);
            if (verification) {
#ifdef _OPENMP
#pragma omp single
#endif
                wave::verify_step(*verification, config, grid, current,
                                  time_step + 1);
            }
        }

#ifdef _OPENMP
#pragma omp master
        elapsed = omp_get_wtime() - start;
#else
        elapsed = wave::seconds_since(start);
#endif
    }

    if (verification) {
        elapsed -= verification->elapsed_seconds;
        if (times) (*times)[wave::verification] += verification->elapsed_seconds;
    }
    release.start();
    if (current == layer_a.data()) {
        return {grid, std::move(layer_a), elapsed, effective_threads};
    }
    return {grid, std::move(layer_b), elapsed, effective_threads};
}

double max_absolute_error(const Result& result, const wave::Config& config) {
    return wave::max_absolute_error(result.grid, result.final_layer.data(), config);
}

}  // namespace wave_opt
