#include "wave.hpp"
#include "wave_build.hpp"
#include "wave_cuda.cuh"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

constexpr double pi = 3.141592653589793238462643383279502884;
using namespace wave_cuda;

struct GridPoint {
    std::size_t i, j, k;
};

__device__ GridPoint coordinates(std::size_t p, std::size_t side) {
    return {p / (side * side), p / side % side, p % side};
}

__device__ bool interior(GridPoint point, std::size_t n) {
    return point.i > 0 && point.i < n && point.j > 0 && point.j < n &&
           point.k > 0 && point.k < n;
}

__device__ double sine_mode(GridPoint point, double phase) {
    return sin(phase * point.i) * sin(phase * point.j) * sin(phase * point.k);
}

__global__ void initialize(double* previous, double* current,
                           std::size_t n, std::size_t count, double phase) {
    for (std::size_t p = blockIdx.x * blockDim.x + threadIdx.x; p < count;
         p += gridDim.x * blockDim.x) {
        const auto point = coordinates(p, n + 1);
        previous[p] = interior(point, n) ? sine_mode(point, phase) : 0.0;
        current[p] = 0.0;
    }
}

struct Weights {
    double x, y, z, center;
};

template <bool first>
__global__ void advance(const double* __restrict__ current,
                        double* __restrict__ previous, std::size_t n, Weights weights) {
    const std::size_t k = 1 + std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t j = 1 + std::size_t(blockIdx.y) * blockDim.y + threadIdx.y;
    const std::size_t i = 1 + blockIdx.z;
    if (k >= n || j >= n) return;
    const std::size_t side = n + 1;
    const std::size_t plane = side * side;
    const std::size_t p = i * plane + j * side + k;
    double value = weights.center * current[p];
    if (!first) value -= previous[p];
    previous[p] = value +
              weights.x * (current[p - plane] + current[p + plane]) +
              weights.y * (current[p - side] + current[p + side]) +
              weights.z * (current[p - 1] + current[p + 1]);
}

__global__ void error_blocks(const double* layer, double* maxima, std::size_t n,
                             std::size_t count, const double* sine, double amplitude) {
    double maximum = 0.0;
    for (std::size_t p = blockIdx.x * blockDim.x + threadIdx.x; p < count;
         p += gridDim.x * blockDim.x) {
        const auto point = coordinates(p, n + 1);
        const bool boundary = !interior(point, n);
        const double exact = boundary ? 0.0 :
            sine[point.i] * sine[point.j] * sine[point.k] * amplitude;
        maximum = fmax(maximum, error_at(layer[p], exact, boundary));
    }
    write_partial_max(maximum, maxima);
}

double check_error(const double* layer, double* maxima, std::size_t n,
                   std::size_t count, const double* sine, double amplitude,
                   wave::Timing* times, KernelTimer& kernels) {
    kernels.begin();
    error_blocks<<<reduction_blocks, block_width>>>(layer, maxima, n, count,
                                                     sine, amplitude);
    check(cudaGetLastError(), "launch error reduction");
    finish_max<<<1, warp_width>>>(maxima);
    check(cudaGetLastError(), "finish error reduction");
    kernels.end(wave::error_kernel);
    double error = 0.0;
    wave::PhaseTimer copy(times, wave::error_d2h);
    check(cudaMemcpy(&error, maxima, sizeof(error), cudaMemcpyDeviceToHost),
          "copy maximum error");
    return error;
}

void verify_reduction(double* maxima, const double* sine) {
    DeviceBuffer field(27);
    KernelTimer kernels(nullptr);
    check(cudaMemset(field.get(), 0, 27 * sizeof(double)), "zero reduction test grid");
    const auto probe = [&] {
        return check_error(field.get(), maxima, 2, 27, sine, 0, nullptr, kernels);
    };
    if (probe() != 0.0) throw std::runtime_error("zero reduction test failed");
    for (double value : {std::numeric_limits<double>::quiet_NaN(),
                         std::numeric_limits<double>::infinity(), 1.0}) {
        const int index = std::isfinite(value) ? 0 : 13;
        check(cudaMemcpy(field.get() + index, &value, sizeof(value), cudaMemcpyHostToDevice),
              "write invalid reduction test value");
        if (!std::isinf(probe())) throw std::runtime_error("invalid value was accepted");
        const double zero = 0.0;
        check(cudaMemcpy(field.get() + index, &zero, sizeof(zero), cudaMemcpyHostToDevice),
              "reset reduction test value");
    }
}

void verify_layer(const double* device_layer, const wave::Config& config,
                  const wave::Grid& grid, double weight_sum) {
    wave::Result reference = wave::solve(config);
    std::vector<double> layer(grid.node_count);
    check(cudaMemcpy(layer.data(), device_layer, layer.size() * sizeof(double),
                     cudaMemcpyDeviceToHost), "copy verification layer");
    const double theta = 2 * std::asin(std::sqrt(weight_sum) * std::sin(pi / (2 * config.n)));
    const double amplitude = std::cos(config.steps * theta);
    const double tolerance = 8 * std::numeric_limits<double>::epsilon() *
                             (config.steps + 1.0) * (config.steps + 1.0);
    for (std::size_t i = 0; i < grid.side; ++i) {
        for (std::size_t j = 0; j < grid.side; ++j) {
            for (std::size_t k = 0; k < grid.side; ++k) {
                const auto p = wave::index(grid, i, j, k);
                const bool boundary = i == 0 || j == 0 || k == 0 ||
                                      i == config.n || j == config.n || k == config.n;
                const double mode = amplitude * std::sin(pi * i / config.n) *
                                    std::sin(pi * j / config.n) * std::sin(pi * k / config.n);
                if (!std::isfinite(layer[p]) ||
                    (boundary ? layer[p] != 0.0 : std::abs(layer[p] - mode) > tolerance) ||
                    std::abs(layer[p] - reference.final_layer[p]) > tolerance) {
                    throw std::runtime_error("CUDA verification failed at index " + std::to_string(p));
                }
            }
        }
    }
}

void solve(const wave::Config& config, bool verify, bool verify_steps,
           wave::Timing* times) {
    wave::PhaseTimer release(times, wave::cleanup, false);
    wave::PhaseTimer setup(times, wave::setup);
    const auto grid = wave::make_grid(config);
    const auto total_start = std::chrono::steady_clock::now();
    cudaDeviceProp device{};
    check(cudaGetDeviceProperties(&device, 0), "get CUDA device 0");
    if (config.n - 1 > static_cast<std::size_t>(device.maxGridSize[2]) ||
        (config.n - 2) / 4 >= static_cast<std::size_t>(device.maxGridSize[1])) {
        throw std::invalid_argument("grid exceeds CUDA launch dimensions");
    }
    setup.stop();
    wave::PhaseTimer allocation(times, wave::allocation);
    DeviceBuffer layer_a(grid.node_count), layer_b(grid.node_count);
    DeviceBuffer maxima(partial_count), sine(grid.side);
    Event start, finish;
    Event verify_start(verify_steps), verify_end(verify_steps);
    KernelTimer kernels(times);
    KernelTimer untimed_kernels(nullptr);
    allocation.stop();
    double* previous = layer_a.get();
    double* current = layer_b.get();
    const double tau = config.final_time / config.steps;
    const double wx = (tau / grid.hx) * (tau / grid.hx);
    const double wy = (tau / grid.hy) * (tau / grid.hy);
    const double wz = (tau / grid.hz) * (tau / grid.hz);
    const double weight_sum = wx + wy + wz;
    const dim3 block(32, 4);
    const dim3 blocks((config.n - 2) / block.x + 1,
                      (config.n - 2) / block.y + 1, config.n - 1);
    const double phase = pi / config.n;
    const double frequency = pi * std::sqrt(1 / (config.lx * config.lx) +
        1 / (config.ly * config.ly) + 1 / (config.lz * config.lz));
    wave::StepVerification step_errors;
    const auto verify_step = [&](std::size_t step) {
        const double time = step == config.steps ? config.final_time : step * tau;
        verify_start.record();
        const double error = check_error(current, maxima.get(), config.n,
                                         grid.node_count, sine.get(),
                                         std::cos(frequency * time), nullptr,
                                         untimed_kernels);
        verify_end.record();
        step_errors.elapsed_seconds += verify_end.seconds_after(verify_start);
        if (!std::isfinite(error)) throw std::runtime_error("invalid CUDA time layer");
        step_errors.errors.push_back(error);
    };

    kernels.begin();
    initialize<<<reduction_blocks, block_width>>>(previous, current,
                                                       config.n, grid.node_count, phase);
    check(cudaGetLastError(), "launch initialization");
    kernels.end(wave::initialization);
    if (verify_steps) prepare_sine_axis(sine, config.n, phase);
    start.record();
    kernels.begin();
    advance<true><<<blocks, block>>>(previous, current, config.n,
                                    {wx / 2, wy / 2, wz / 2, 1 - weight_sum});
    check(cudaGetLastError(), "launch first step");
    kernels.end(wave::first_step);
    if (verify_steps) verify_step(1);
    for (std::size_t step = 1; step < config.steps; ++step) {
        kernels.begin();
        advance<false><<<blocks, block>>>(current, previous, config.n,
                                         {wx, wy, wz, 2 - 2 * weight_sum});
        check(cudaGetLastError(), "launch time step");
        kernels.end(wave::later_steps);
        wave::PhaseTimer rotate(times, wave::rotate_layers);
        std::swap(previous, current);
        rotate.stop();
        if (verify_steps) verify_step(step + 1);
    }
    finish.record();
    wave::PhaseTimer wait(times, wave::gpu_wait);
    const double elapsed = finish.seconds_after(start) - step_errors.elapsed_seconds;
    wait.stop();
    if (times) (*times)[wave::verification] += step_errors.elapsed_seconds;

    wave::PhaseTimer error_timer(times, wave::error_check);
    if (!verify_steps) prepare_sine_axis(sine, config.n, phase);
    const double amplitude = std::cos(frequency * config.final_time);
    const double error = check_error(current, maxima.get(), config.n, grid.node_count,
                                     sine.get(), amplitude, times, kernels);
    error_timer.stop();
    if (!std::isfinite(error)) throw std::runtime_error("non-finite CUDA result");
    const double end_to_end = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - total_start).count();
    if (verify) {
        wave::PhaseTimer verification(times, wave::verification);
        verify_layer(current, config, grid, weight_sum);
        verify_reduction(maxima.get(), sine.get());
    }

    std::cout << std::setprecision(17)
              << "solver_variant=cuda_v4\ngpu=" << device.name
              << "\ngpu_memory_bytes=" << device.totalGlobalMem
              << "\nn=" << config.n << "\nnode_count=" << grid.node_count
              << "\nlx=" << config.lx << "\nly=" << config.ly << "\nlz=" << config.lz
              << "\nphysical_final_time=" << config.final_time
              << "\ntime_steps=" << config.steps << "\ntau=" << tau
              << "\nsolve_wall_seconds=" << elapsed
              << "\nend_to_end_seconds=" << end_to_end
              << "\nmax_absolute_error=" << error << '\n';
    if (verify) std::cout << "verification=passed\n";
    if (verify_steps) wave::write_step_verification(std::cout, step_errors);
    wave::write_build_info(std::cout);
    release.start();
}

std::size_t positive_integer(const std::string& value) {
    std::size_t consumed = 0;
    if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
        throw std::invalid_argument("invalid integer: " + value);
    }
    const auto number = std::stoull(value, &consumed);
    if (number > std::numeric_limits<std::size_t>::max()) {
        throw std::invalid_argument("integer too large: " + value);
    }
    return static_cast<std::size_t>(number);
}

double real(const std::string& value) {
    std::size_t consumed = 0;
    const auto number = std::stod(value, &consumed);
    if (consumed != value.size()) throw std::invalid_argument("invalid number: " + value);
    return number;
}

}  // namespace

int main(int argc, char** argv) {
    const auto full_start = wave::Clock::now();
    try {
        if (argc == 2 && std::string(argv[1]) == "--help") {
            std::cout << "Usage: " << argv[0]
                      << " --n N --lx LX --ly LY --lz LZ --time T --steps K"
                         " [--verify] [--verify-steps] [--timings]\n";
            return 0;
        }
        std::map<std::string, std::string> options;
        bool verify = false;
        bool verify_steps = false;
        bool detailed = false;
        for (int arg = 1; arg < argc; ++arg) {
            const std::string key = argv[arg];
            if (key == "--verify" && !verify) {
                verify = true;
                continue;
            }
            if (key == "--verify-steps" && !verify_steps) {
                verify_steps = true;
                continue;
            }
            if (key == "--timings" && !detailed) {
                detailed = true;
                continue;
            }
            if (key != "--n" && key != "--lx" && key != "--ly" && key != "--lz" &&
                key != "--time" && key != "--steps") {
                throw std::invalid_argument("unknown or repeated option: " + key);
            }
            if (++arg == argc || !options.emplace(key, argv[arg]).second) {
                throw std::invalid_argument("missing value or repeated option: " + key);
            }
        }
        if (options.size() != 6) throw std::invalid_argument("all six problem options are required");
        wave::Timing times{};
        solve({positive_integer(options.at("--n")), real(options.at("--lx")),
               real(options.at("--ly")), real(options.at("--lz")), real(options.at("--time")),
               positive_integer(options.at("--steps")), 1}, verify, verify_steps,
              detailed ? &times : nullptr);
        std::cout << "full_run_seconds=" << wave::seconds_since(full_start) << '\n';
        if (detailed) wave::write_timing(std::cout, times);
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << "\nUse --help for usage.\n";
        return 1;
    }
}
