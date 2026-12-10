#ifndef WAVE_CUDA_CUH
#define WAVE_CUDA_CUH

#include "wave_timing.hpp"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <stdexcept>
#include <string>

namespace wave_cuda {

constexpr int block_width = 256;
constexpr int reduction_blocks = 256;
constexpr int warp_width = 32;
constexpr int partial_count = reduction_blocks * block_width / warp_width;

inline void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(status));
    }
}

class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) {
        check(cudaMalloc(&data_, count * sizeof(double)), "allocate device buffer");
    }
    ~DeviceBuffer() { cudaFree(data_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    double* get() const { return data_; }

private:
    double* data_ = nullptr;
};

class Event {
public:
    explicit Event(bool enabled = true) {
        if (enabled) check(cudaEventCreate(&event_), "create CUDA event");
    }
    ~Event() { if (event_) cudaEventDestroy(event_); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;

    void record() const { if (event_) check(cudaEventRecord(event_), "record CUDA event"); }
    double seconds_after(const Event& start) const {
        check(cudaEventSynchronize(event_), "synchronize CUDA event");
        float ms = 0;
        check(cudaEventElapsedTime(&ms, start.event_, event_), "read CUDA events");
        return ms / 1000.0;
    }

private:
    cudaEvent_t event_ = nullptr;
};

class KernelTimer {
public:
    explicit KernelTimer(wave::Timing* times)
        : times_(times), start_(times != nullptr), end_(times != nullptr) {}

    void begin() { start_.record(); }
    void end(wave::Phase phase) {
        if (times_) {
            end_.record();
            (*times_)[phase] += end_.seconds_after(start_);
        }
    }

private:
    wave::Timing* times_;
    Event start_, end_;
};

// All three axes have the same global grid indices and phase on the GPU.
__global__ void fill_sine_axis(double* values, std::size_t n, double phase) {
    for (std::size_t i = threadIdx.x; i <= n; i += blockDim.x)
        values[i] = sin(phase * i);
}

inline void prepare_sine_axis(const DeviceBuffer& values, std::size_t n, double phase) {
    fill_sine_axis<<<1, block_width>>>(values.get(), n, phase);
    check(cudaGetLastError(), "prepare error sine table");
}

__device__ inline double error_at(double value, double expected, bool boundary) {
    return !isfinite(value) || !isfinite(expected) || (boundary && value != 0.0)
        ? CUDART_INF : fabs(value - expected);
}

__device__ inline double warp_max(double value) {
    for (int offset = warp_width / 2; offset > 0; offset /= 2) {
        value = fmax(value, __shfl_down_sync(0xffffffffu, value, offset));
    }
    return value;
}

__device__ inline void write_partial_max(double value, double* maxima) {
    value = warp_max(value);
    if (threadIdx.x % warp_width == 0) {
        maxima[(blockIdx.x * blockDim.x + threadIdx.x) / warp_width] = value;
    }
}

__global__ void finish_max(double* maxima) {
    double value = 0.0;
    for (int i = threadIdx.x; i < partial_count; i += warp_width) {
        value = fmax(value, maxima[i]);
    }
    value = warp_max(value);
    if (threadIdx.x == 0) maxima[0] = value;
}

}  // namespace wave_cuda

#endif
