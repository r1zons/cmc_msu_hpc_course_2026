#include "wave.hpp"
#include "wave_build.hpp"
#include "wave_cli.hpp"
#ifdef WAVE_OPTIMIZED
#include "wave_optimized.hpp"
#endif

#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <new>
#include <set>
#include <stdexcept>
#include <string>

namespace {

#ifdef WAVE_OPTIMIZED
namespace solver = wave_opt;
#ifdef _OPENMP
constexpr char solver_description[] = "Solve variant 1 with the optimized OpenMP kernel.";
#else
constexpr char solver_description[] = "Solve variant 1 with the optimized serial kernel.";
constexpr char solver_identity[] = "solver_variant=optimized_serial\n";
#endif
#elif defined(_OPENMP)
namespace solver = wave;
constexpr char solver_description[] = "Solve variant 1 with the original OpenMP kernel.";
#else
namespace solver = wave;
constexpr char solver_description[] = "Solve variant 1 with the sequential reference.";
#endif

using wave::cli::parse_double;
using wave::cli::parse_positive_int;
using wave::cli::parse_size;

struct CpuOptions {
    wave::Config config;
    bool verify = false;
    bool detailed = false;
};

void print_usage(std::ostream& out, const char* program) {
    out << "Usage: " << program
        << " --n N --lx LX --ly LY --lz LZ --time T --steps K"
           " --threads THREADS [--verify] [--timings]\n\n"
        << solver_description << '\n'
        << "N is the number of intervals on each axis, so the grid has"
           " (N+1)^3 nodes. T is physical final time, not a runtime limit.\n";
}

CpuOptions parse_cpu_args(int argc, char** argv) {
    CpuOptions options;
    auto& config = options.config;
    std::set<std::string> seen;
    for (int arg = 1; arg < argc; ++arg) {
        const std::string key = argv[arg];
        if (key == "--help") {
            print_usage(std::cout, argv[0]);
            std::exit(0);
        }
        if (!seen.insert(key).second) {
            throw std::invalid_argument("duplicate option: " + key);
        }
        if (key == "--verify") { options.verify = true; continue; }
        if (key == "--timings") { options.detailed = true; continue; }
        if (++arg == argc || std::string(argv[arg]).compare(0, 2, "--") == 0) {
            throw std::invalid_argument("missing value for " + key);
        }
        const std::string value = argv[arg];
        if (key == "--n") config.n = parse_size(value, key);
        else if (key == "--lx") config.lx = parse_double(value, key);
        else if (key == "--ly") config.ly = parse_double(value, key);
        else if (key == "--lz") config.lz = parse_double(value, key);
        else if (key == "--time") config.final_time = parse_double(value, key);
        else if (key == "--steps") config.steps = parse_size(value, key);
        else if (key == "--threads") config.threads = parse_positive_int(value, key);
        else throw std::invalid_argument("unknown argument: " + key);
    }
    for (const char* key : {"--n", "--lx", "--ly", "--lz", "--time", "--steps", "--threads"}) {
        if (!seen.count(key)) {
            throw std::invalid_argument(std::string("missing required option: ") + key);
        }
    }
    return options;
}

void print_cpu_result(const wave::Config& config, const solver::Result& result,
                      double error) {
    const double tau = config.final_time / static_cast<double>(config.steps);
#if defined(WAVE_OPTIMIZED) && defined(_OPENMP)
    std::cout << "solver_variant=optimized_v2\n";
#elif defined(WAVE_OPTIMIZED)
    std::cout << solver_identity;
#endif
    std::cout << std::setprecision(17)
              << "n=" << config.n << '\n'
              << "node_count=" << result.grid.node_count << '\n'
              << "lx=" << config.lx << '\n'
              << "ly=" << config.ly << '\n'
              << "lz=" << config.lz << '\n'
              << "physical_final_time=" << config.final_time << '\n'
              << "time_steps=" << config.steps << '\n'
              << "tau=" << tau << '\n'
              << "openmp_threads=" << result.effective_threads << '\n'
              << "solve_wall_seconds=" << result.elapsed_seconds << '\n'
              << "max_absolute_error=" << error << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    const auto full_start = wave::Clock::now();
    if (argc == 2 && std::string(argv[1]) == "--build-info") {
#if defined(WAVE_OPTIMIZED) && !defined(_OPENMP)
        std::cout << solver_identity;
#endif
        wave::write_build_info(std::cout);
        return 0;
    }
    try {
        const CpuOptions options = parse_cpu_args(argc, argv);
        const auto& config = options.config;
#ifndef _OPENMP
        if (config.threads != 1) {
            throw std::invalid_argument("serial solver requires --threads 1");
        }
#endif
        wave::Timing timing{};
        auto* times = options.detailed ? &timing : nullptr;
        {
            wave::PhaseTimer release(times, wave::cleanup, false);
            wave::StepVerification verification;
            const auto result = solver::solve(config, options.verify ? &verification : nullptr, times);
            wave::PhaseTimer check_error(times, wave::error_check);
            const double error = solver::max_absolute_error(result, config);
            check_error.stop();
            wave::check_errors(error, verification);
            print_cpu_result(config, result, error);
            wave::write_build_info(std::cout);
            if (options.verify) {
                wave::write_step_verification(std::cout, verification);
            }
            release.start();
        }
        std::cout << "full_run_seconds=" << wave::seconds_since(full_start) << '\n';
        if (times) wave::write_timing(std::cout, timing);
    } catch (const std::bad_alloc&) {
        std::cerr << "error: insufficient memory for solver data\n";
        return 1;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << "\nUse --help for usage.\n";
        return 1;
    }
    return 0;
}
