#include <cuda_runtime.h>
#include <cstdio>

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) return 1;
    for (int device = 0; device < count; ++device) {
        std::size_t free = 0, total = 0;
        if (cudaSetDevice(device) != cudaSuccess ||
            cudaMemGetInfo(&free, &total) != cudaSuccess) return 1;
        std::printf("%d %zu %zu\n", device, free, total);
    }
}
