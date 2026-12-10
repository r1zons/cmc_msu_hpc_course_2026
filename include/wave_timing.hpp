#ifndef WAVE_TIMING_HPP
#define WAVE_TIMING_HPP

#include <array>
#include <chrono>
#include <iomanip>
#include <ostream>
#include <sstream>

namespace wave {

enum Phase {
    setup, allocation, zero_layers, initialization, team_setup, solve_barrier,
    first_step, later_steps, rotate_layers, pack_faces, d2h, mpi_post, mpi_wait,
    h2d, unpack_faces, gpu_wait, error_kernel, error_d2h, error_mpi, error_check,
    verification, cleanup, mpi_init, phase_count
};

using Timing = std::array<double, phase_count>;
using Clock = std::chrono::steady_clock;

inline double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

class PhaseTimer {
public:
    PhaseTimer(Timing* times, Phase phase, bool running = true)
        : times_(times), phase_(phase) {
        if (running) start();
    }
    ~PhaseTimer() { stop(); }
    PhaseTimer(const PhaseTimer&) = delete;
    PhaseTimer& operator=(const PhaseTimer&) = delete;

    void start() { if (times_) start_ = Clock::now(); }
    void stop() {
        if (times_ && start_ != Clock::time_point{}) {
            (*times_)[phase_] += seconds_since(start_);
            start_ = {};
        }
    }

private:
    Timing* times_;
    Phase phase_;
    Clock::time_point start_{};
};

inline void write_timing(std::ostream& out, const Timing& times) {
    const char* const names[] = {
        "setup", "allocation", "zero_layers", "initialization", "team_setup",
        "solve_barrier", "first_step", "later_steps", "rotate_layers",
        "pack_faces", "d2h", "mpi_post", "mpi_wait", "h2d", "unpack_faces",
        "gpu_wait", "error_kernel", "error_d2h", "error_mpi", "error_check",
        "verification", "cleanup", "mpi_init"
    };
    static_assert(sizeof(names) / sizeof(*names) == phase_count, "phase names");
    for (std::size_t i = 0; i < times.size(); ++i) {
        out << names[i] << "_seconds=" << times[i] << '\n';
    }
}

inline void write_full_mpi_timing(std::ostream& out, int rank,
                                  Clock::time_point full_start,
                                  Clock::time_point finalize_start,
                                  const Timing* phase_maxima) {
    const auto end = Clock::now();
    const double full = std::chrono::duration<double>(end - full_start).count();
    const double finalize = std::chrono::duration<double>(end - finalize_start).count();
    std::ostringstream line;
    line << std::setprecision(17) << "timing_rank=" << rank
         << " full_run_seconds=" << full << " mpi_finalize_seconds=" << finalize << '\n';
    out << line.str();
    if (rank == 0) {
        out << std::setprecision(17) << "full_run_seconds=" << full
            << "\nmpi_finalize_seconds=" << finalize << '\n';
        if (phase_maxima) write_timing(out, *phase_maxima);
    }
}

}  // namespace wave

#endif
