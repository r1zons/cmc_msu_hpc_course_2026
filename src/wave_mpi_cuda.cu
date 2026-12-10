#include "wave.hpp"
#include "wave_build.hpp"
#include "wave_cart.hpp"
#include "wave_cuda.cuh"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr double pi = 3.14159265358979323846;
using wave::Axes;
using wave::CartesianBlock;
using namespace wave_cuda;

enum class HaloTransfer { packed, pitched, pinned };

int positive(const std::string& value) {
    if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos)
        throw std::invalid_argument("expected positive integer: " + value);
    const int number = std::stoi(value);
    if (number < 1) throw std::invalid_argument("expected positive integer: " + value);
    return number;
}

double real(const std::string& value) {
    std::size_t end = 0;
    const double number = std::stod(value, &end);
    if (end != value.size() || !std::isfinite(number) || number <= 0)
        throw std::invalid_argument("expected positive finite number: " + value);
    return number;
}

struct Options {
    wave::Config config{128, 1, 1, 1, 0, 20, 1};
    Axes dims{};
    HaloTransfer halo_transfer = HaloTransfer::packed;
    bool verify = false;
    bool verify_reference = false;
    bool verify_steps = false;
    bool detailed = false;
};

Options parse(int argc, char** argv) {
    Options result;
    auto& config = result.config;
    double cfl = 0.5;
    bool supplied_cfl = false;
    for (int arg = 1; arg < argc; ++arg) {
        const std::string key = argv[arg];
        if (key == "--verify") { result.verify = true; continue; }
        if (key == "--verify-reference") {
            result.verify = result.verify_reference = true;
            continue;
        }
        if (key == "--verify-steps") { result.verify_steps = true; continue; }
        if (key == "--timings") { result.detailed = true; continue; }
        if (++arg == argc) throw std::invalid_argument("missing value for " + key);
        const std::string value = argv[arg];
        if (key == "--n") config.n = positive(value);
        else if (key == "--lx") config.lx = real(value);
        else if (key == "--ly") config.ly = real(value);
        else if (key == "--lz") config.lz = real(value);
        else if (key == "--time") config.final_time = real(value);
        else if (key == "--steps") config.steps = positive(value);
        else if (key == "--cfl") { cfl = real(value); supplied_cfl = true; }
        else if (key == "--halo-transfer") {
            if (value == "packed") result.halo_transfer = HaloTransfer::packed;
            else if (value == "pitched") result.halo_transfer = HaloTransfer::pitched;
            else if (value == "pinned") result.halo_transfer = HaloTransfer::pinned;
            else throw std::invalid_argument("expected packed, pitched or pinned for --halo-transfer");
        }
        else if (key == "--dims") {
            const auto first = value.find('x');
            const auto second = first == std::string::npos ? first : value.find('x', first + 1);
            if (second == std::string::npos) throw std::invalid_argument("expected IxJxK");
            result.dims = {positive(value.substr(0, first)), positive(value.substr(first + 1, second - first - 1)),
                           positive(value.substr(second + 1))};
        } else throw std::invalid_argument("unknown option: " + key);
    }
    if ((supplied_cfl && config.final_time != 0) || cfl > 1)
        throw std::invalid_argument("use either --time or --cfl in (0,1]");
    if (config.final_time == 0) {
        const double x = config.n / config.lx, y = config.n / config.ly, z = config.n / config.lz;
        config.final_time = config.steps * cfl / std::sqrt(x*x + y*y + z*z);
    }
    return result;
}

struct Placement {
    int local_rank, device;
    std::string pci;
};

Placement bind_device(MPI_Comm comm) {
    MPI_Comm local;
    MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &local);
    int rank = 0, ranks = 0, count = 0;
    MPI_Comm_rank(local, &rank);
    MPI_Comm_size(local, &ranks);
    check(cudaGetDeviceCount(&count), "count visible GPUs");
    if (count < 1 || (count != 1 && count < ranks))
        throw std::runtime_error("insufficient visible GPUs on node");
    const int device = count == 1 ? 0 : rank;
    check(cudaSetDevice(device), "bind CUDA device");
    std::array<char, 32> pci{};
    check(cudaDeviceGetPCIBusId(pci.data(), pci.size(), device), "read GPU PCI bus id");
    std::vector<std::array<char, 32>> assigned(ranks);
    MPI_Allgather(pci.data(), pci.size(), MPI_CHAR, assigned.data(), pci.size(), MPI_CHAR, local);
    MPI_Comm_free(&local);
    if (std::count(assigned.begin(), assigned.end(), pci) != 1)
        throw std::runtime_error("two ranks on this node selected the same GPU");
    return {rank, device, pci.data()};
}

struct Shape {
    int nx, ny, nz;
    int ox, oy, oz;
    int global_n;

    __host__ __device__ std::size_t at(int x, int y, int z) const {
        return (std::size_t(x) * (ny + 2) + y) * (nz + 2) + z;
    }
};

__device__ double mode(Shape shape, int x, int y, int z) {
    const double phase = pi / shape.global_n;
    return sin(phase * (shape.ox+x)) * sin(phase * (shape.oy+y)) * sin(phase * (shape.oz+z));
}

__device__ double marker(Shape shape, int x, int y, int z) {
    const double side = double(shape.global_n) + 1;
    return 1 + ((shape.ox+x)*side + shape.oy+y)*side + shape.oz+z;
}

__global__ void initialize(double* layer, Shape shape, bool verify_halo) {
    const int z = 1 + blockIdx.x * blockDim.x + threadIdx.x;
    const int y = 1 + blockIdx.y * blockDim.y + threadIdx.y;
    const int x = 1 + blockIdx.z;
    if (z <= shape.nz && y <= shape.ny)
        layer[shape.at(x,y,z)] = verify_halo ? marker(shape,x,y,z) : mode(shape,x,y,z);
}

__global__ void advance(const double* __restrict__ current, double* __restrict__ previous,
                        Shape shape,
                        double wx, double wy, double wz, double center, double old) {
    const int z = 1 + blockIdx.x * blockDim.x + threadIdx.x;
    const int y = 1 + blockIdx.y * blockDim.y + threadIdx.y;
    const int x = 1 + blockIdx.z;
    if (z > shape.nz || y > shape.ny) return;
    const auto p = shape.at(x,y,z), sx = shape.at(1,0,0), sy = shape.at(0,1,0);
    previous[p] = center*current[p] - old*previous[p] +
              wx*(current[p-sx]+current[p+sx]) + wy*(current[p-sy]+current[p+sy]) +
              wz*(current[p-1]+current[p+1]);
}

struct Face {
    std::size_t send, receive, stride_a, stride_b;
    int width, count;
};

__global__ void transfer_face(double* layer, double* buffer, Face face, bool packing) {
    const int item = blockIdx.x * blockDim.x + threadIdx.x;
    if (item >= face.count) return;
    const auto offset = (item / face.width) * face.stride_a + (item % face.width) * face.stride_b;
    if (packing) buffer[item] = layer[face.send + offset];
    else layer[face.receive + offset] = buffer[item];
}

class HostFaceBuffer {
public:
    HostFaceBuffer() = default;
    ~HostFaceBuffer() { if (pinned_) cudaFreeHost(pinned_); }
    HostFaceBuffer(const HostFaceBuffer&) = delete;
    HostFaceBuffer& operator=(const HostFaceBuffer&) = delete;

    void allocate(std::size_t count, bool pin) {
        if (pin && count) {
            check(cudaMallocHost(&pinned_, count * sizeof(double)),
                  "allocate pinned halo staging buffer");
        } else {
            pageable_.resize(count);
        }
    }

    double* data() {
        return pinned_ ? static_cast<double*>(pinned_) : pageable_.data();
    }

private:
    void* pinned_ = nullptr;
    std::vector<double> pageable_;
};

class Halos {
public:
    Halos(const CartesianBlock& block, HaloTransfer transfer)
        : block_(block), transfer_(transfer) {
        for (int face = 0; face < 6; ++face) {
            if (block.neighbors[face] == MPI_PROC_NULL) continue;
            const int axis = face / 2;
            const int first = axis == 0 ? 1 : 0;
            const int second = axis == 2 ? 1 : 2;
            const auto count = std::size_t(block.n[first]) * block.n[second];
            if (count > std::numeric_limits<int>::max() - block_width)
                throw std::length_error("MPI face exceeds supported element count");
            Axes start{1,1,1}, ghost{1,1,1}, strides{0,0,0};
            start[axis] = face % 2 ? block.n[axis] : 1;
            ghost[axis] = face % 2 ? block.n[axis] + 1 : 0;
            strides[first] = 1;
            const auto stride_a = block.at(strides[0], strides[1], strides[2]);
            strides[first] = 0;
            strides[second] = 1;
            faces_[face] = {block.at(start[0],start[1],start[2]), block.at(ghost[0],ghost[1],ghost[2]),
                            stride_a, block.at(strides[0],strides[1],strides[2]),
                            block.n[second], int(count)};
            // A pitched copy needs contiguous rows within each exchanged face.
            if (transfer_ == HaloTransfer::pitched && faces_[face].stride_b != 1) {
                transfer_ = HaloTransfer::packed;
            }
            offsets_[face] = size_;
            size_ += count;
        }
        send_.allocate(size_, transfer_ == HaloTransfer::pinned);
        recv_.allocate(size_, transfer_ == HaloTransfer::pinned);
    }

    void exchange(double* layer, double* device, wave::Timing* times,
                  KernelTimer* kernels) {
        if (size_ == 0) return;
        const bool pitched = transfer_ == HaloTransfer::pitched;
        if (!pitched) {
            if (kernels) kernels->begin();
            transfer_packed(layer, device, true);
            if (kernels) kernels->end(wave::pack_faces);
        }
        wave::PhaseTimer download(times, wave::d2h);
        if (pitched) {
            copy_pitched(layer, true);
        } else {
            check(cudaMemcpy(send_.data(), device, size_ * sizeof(double),
                             cudaMemcpyDeviceToHost), "download halos");
        }
        download.stop();
        std::array<MPI_Request, 12> requests;
        int count = 0;
        wave::PhaseTimer post(times, wave::mpi_post);
        for (int face = 0; face < 6; ++face)
            if (faces_[face].count)
                MPI_Irecv(recv_.data()+offsets_[face], faces_[face].count, MPI_DOUBLE,
                          block_.neighbors[face], face^1, block_.cart, &requests[count++]);
        for (int face = 0; face < 6; ++face)
            if (faces_[face].count)
                MPI_Isend(send_.data()+offsets_[face], faces_[face].count, MPI_DOUBLE,
                          block_.neighbors[face], face, block_.cart, &requests[count++]);
        post.stop();
        wave::PhaseTimer wait(times, wave::mpi_wait);
        MPI_Waitall(count, requests.data(), MPI_STATUSES_IGNORE);
        wait.stop();
        wave::PhaseTimer upload(times, wave::h2d);
        if (pitched) {
            copy_pitched(layer, false);
        } else {
            check(cudaMemcpy(device, recv_.data(), size_ * sizeof(double),
                             cudaMemcpyHostToDevice), "upload halos");
        }
        upload.stop();
        if (!pitched) {
            if (kernels) kernels->begin();
            transfer_packed(layer, device, false);
            if (kernels) kernels->end(wave::unpack_faces);
        }
    }

    std::size_t packed_size() const {
        return transfer_ == HaloTransfer::pitched ? 0 : size_;
    }

    const char* transfer_name() const {
        if (!size_) return "none";
        if (transfer_ == HaloTransfer::pitched) return "pitched";
        if (transfer_ == HaloTransfer::pinned) return "pinned";
        return "packed";
    }

private:
    void transfer_packed(double* layer, double* device, bool packing) {
        for (int face = 0; face < 6; ++face) {
            const auto info = faces_[face];
            if (info.count)
                transfer_face<<<(info.count+block_width-1)/block_width, block_width>>>(
                    layer, device + offsets_[face], info, packing);
        }
        check(cudaGetLastError(), packing ? "pack halos" : "unpack halos");
    }

    void copy_pitched(double* layer, bool download) {
        for (int face = 0; face < 6; ++face) {
            const auto& info = faces_[face];
            if (!info.count) continue;
            const auto width = info.width * sizeof(double);
            const auto pitch = info.stride_a * sizeof(double);
            const auto height = info.count / info.width;
            if (download) {
                check(cudaMemcpy2D(send_.data() + offsets_[face], width,
                                   layer + info.send, pitch, width, height,
                                   cudaMemcpyDeviceToHost), "download pitched halo");
            } else {
                check(cudaMemcpy2D(layer + info.receive, pitch,
                                   recv_.data() + offsets_[face], width, width, height,
                                   cudaMemcpyHostToDevice), "upload pitched halo");
            }
        }
    }

    const CartesianBlock& block_;
    HaloTransfer transfer_;
    std::array<Face, 6> faces_{};
    std::array<std::size_t, 6> offsets_{};
    std::size_t size_ = 0;
    HostFaceBuffer send_, recv_;
};

__global__ void errors(const double* layer, Shape shape, double amplitude, double* maxima,
                       std::size_t count, bool halo_test, const double* sine) {
    double error = 0;
    for (std::size_t p = blockIdx.x*blockDim.x+threadIdx.x; p < count; p += gridDim.x*blockDim.x) {
        const int z = p % (shape.nz+2);
        const int y = p / (shape.nz+2) % (shape.ny+2);
        const int x = p / shape.at(1,0,0);
        const int ghosts = int(x == 0 || x == shape.nx+1) +
                           int(y == 0 || y == shape.ny+1) + int(z == 0 || z == shape.nz+1);
        const int gx = shape.ox+x, gy = shape.oy+y, gz = shape.oz+z;
        const bool boundary = gx == 0 || gy == 0 || gz == 0 ||
                              gx == shape.global_n || gy == shape.global_n || gz == shape.global_n;
        if (ghosts && !boundary && (!halo_test || ghosts != 1)) continue;
        const double expected = boundary ? 0 : (halo_test ? marker(shape,x,y,z) :
            amplitude * (sine[gx] * sine[gy] * sine[gz]));
        error = fmax(error, error_at(layer[p], expected, boundary));
    }
    write_partial_max(error, maxima);
}

double global_max(double local, MPI_Comm comm) {
    double result = 0;
    MPI_Allreduce(&local, &result, 1, MPI_DOUBLE, MPI_MAX, comm);
    return result;
}

double check_layer(const double* layer, Shape shape, double amplitude, const DeviceBuffer& maxima,
                   std::size_t count, const double* sine, MPI_Comm comm,
                   wave::Timing* times = nullptr, KernelTimer* kernels = nullptr) {
    if (kernels) kernels->begin();
    errors<<<reduction_blocks, block_width>>>(layer, shape, amplitude, maxima.get(), count,
                                              sine == nullptr, sine);
    check(cudaGetLastError(), "launch error reduction");
    finish_max<<<1, warp_width>>>(maxima.get());
    check(cudaGetLastError(), "finish error reduction");
    if (kernels) kernels->end(wave::error_kernel);
    double local = 0;
    wave::PhaseTimer copy(times, wave::error_d2h);
    check(cudaMemcpy(&local, maxima.get(), sizeof(local), cudaMemcpyDeviceToHost), "download error maximum");
    copy.stop();
    wave::PhaseTimer reduce(times, wave::error_mpi);
    return global_max(local, comm);
}

double compare_reference(const double* layer, std::size_t count, Shape shape,
                         const wave::Config& config, MPI_Comm comm) {
    const auto reference = wave::solve(config);
    std::vector<double> field(count);
    check(cudaMemcpy(field.data(), layer, count * sizeof(double),
                     cudaMemcpyDeviceToHost), "download verification field");
    double error = 0.0;
    for (int x = 1; x <= shape.nx; ++x) {
        for (int y = 1; y <= shape.ny; ++y) {
            for (int z = 1; z <= shape.nz; ++z) {
                const auto p = wave::index(reference.grid, shape.ox + x,
                                           shape.oy + y, shape.oz + z);
                const double value = field[shape.at(x, y, z)];
                error = std::max(error, std::isfinite(value)
                    ? std::abs(value - reference.final_layer[p])
                    : std::numeric_limits<double>::infinity());
            }
        }
    }
    return global_max(error, comm);
}

void solve(const Options& options, wave::Timing* times) {
    wave::PhaseTimer release(times, wave::cleanup, false);
    wave::PhaseTimer setup(times, wave::setup);
    const auto& config = options.config;
    const auto grid = wave::make_grid(config);
    const CartesianBlock block(int(config.n-1), options.dims);
    const double total_start = MPI_Wtime();
    const auto gpu = bind_device(block.cart);
    std::array<char, MPI_MAX_PROCESSOR_NAME> host{};
    int length = 0;
    MPI_Get_processor_name(host.data(), &length);
    std::ostringstream placement;
    placement << "rank=" << block.rank << " block=" << block.coord[0] << ',' << block.coord[1] << ','
              << block.coord[2] << " host=" << host.data() << " local_rank=" << gpu.local_rank
              << " cuda_device=" << gpu.device << " gpu_pci=" << gpu.pci << '\n';
    std::cout << placement.str() << std::flush;

    const Shape shape{block.n[0],block.n[1],block.n[2],block.offset[0],block.offset[1],block.offset[2],int(config.n)};
    cudaDeviceProp property{};
    int device = 0;
    check(cudaGetDevice(&device), "get selected CUDA device");
    check(cudaGetDeviceProperties(&property, device), "read CUDA device limits");
    const dim3 tile(32,4);
    const dim3 tiles((shape.nz-1)/tile.x+1,(shape.ny-1)/tile.y+1,shape.nx);
    if (tiles.x > unsigned(property.maxGridSize[0]) || tiles.y > unsigned(property.maxGridSize[1]) ||
        tiles.z > unsigned(property.maxGridSize[2]))
        throw std::length_error("local block exceeds CUDA grid limits");
    const auto count = block.at(block.extent[0],0,0);
    setup.stop();
    wave::PhaseTimer allocation(times, wave::allocation);
    DeviceBuffer layer_a(count), layer_b(count), maxima(partial_count);
    DeviceBuffer sine(grid.side);
    Halos halos(block, options.halo_transfer);
    DeviceBuffer faces(std::max(std::size_t(1), halos.packed_size()));
    KernelTimer kernels(times);
    allocation.stop();
    double* previous = layer_a.get();
    double* current = layer_b.get();
    kernels.begin();
    for (auto layer : {previous,current})
        check(cudaMemset(layer, 0, count*sizeof(double)), "zero layer");
    kernels.end(wave::zero_layers);
    if (options.verify) {
        wave::PhaseTimer verify(times, wave::verification);
        initialize<<<tiles,tile>>>(current, shape, true);
        check(cudaGetLastError(), "initialize halo test");
        halos.exchange(current, faces.get(), nullptr, nullptr);
        if (check_layer(current, shape, 0, maxima, count, nullptr, block.cart) != 0)
            throw std::runtime_error("halo check failed");
    }
    kernels.begin();
    initialize<<<tiles,tile>>>(current, shape, false);
    check(cudaGetLastError(), "initialize displacement");
    kernels.end(wave::initialization);
    if (options.verify_steps) prepare_sine_axis(sine, config.n, pi / config.n);
    check(cudaDeviceSynchronize(), "complete initialization");
    const double dt = config.final_time / config.steps;
    const double wx = (dt/grid.hx)*(dt/grid.hx), wy = (dt/grid.hy)*(dt/grid.hy), wz = (dt/grid.hz)*(dt/grid.hz);
    const double ix = 1/config.lx, iy = 1/config.ly, iz = 1/config.lz;
    const double frequency = pi * std::sqrt(ix*ix + iy*iy + iz*iz);
    wave::StepVerification step_errors;
    wave::PhaseTimer barrier(times, wave::solve_barrier);
    MPI_Barrier(block.cart);
    barrier.stop();
    const double start = MPI_Wtime();
    for (std::size_t step = 0; step < config.steps; ++step) {
        halos.exchange(current, faces.get(), times, &kernels);
        const double factor = step == 0 ? 0.5 : 1;
        const double center = (step == 0 ? 1 : 2) - 2*factor*(wx+wy+wz);
        kernels.begin();
        advance<<<tiles,tile>>>(current, previous, shape,
                                factor*wx, factor*wy, factor*wz, center, step != 0);
        check(cudaGetLastError(), "advance wave layer");
        kernels.end(step == 0 ? wave::first_step : wave::later_steps);
        wave::PhaseTimer rotate(times, wave::rotate_layers);
        std::swap(previous,current);
        rotate.stop();
        if (options.verify_steps) {
            check(cudaDeviceSynchronize(), "complete time step before verification");
            const double verify_start = MPI_Wtime();
            const double time = step + 1 == config.steps ? config.final_time : (step + 1) * dt;
            const double error = check_layer(current, shape, std::cos(frequency * time),
                                             maxima, count, sine.get(), block.cart);
            if (!std::isfinite(error)) throw std::runtime_error("invalid MPI+CUDA time layer");
            step_errors.errors.push_back(error);
            step_errors.elapsed_seconds += MPI_Wtime() - verify_start;
        }
    }
    wave::PhaseTimer wait(times, wave::gpu_wait);
    check(cudaDeviceSynchronize(), "complete wave solve");
    wait.stop();
    const double elapsed = global_max(MPI_Wtime() - start - step_errors.elapsed_seconds,
                                      block.cart);
    if (times) (*times)[wave::verification] += step_errors.elapsed_seconds;
    if (options.verify_steps) {
        step_errors.elapsed_seconds = global_max(step_errors.elapsed_seconds, block.cart);
    }
    const double exact = std::cos(frequency * config.final_time);
    wave::PhaseTimer error_timer(times, wave::error_check);
    if (!options.verify_steps) prepare_sine_axis(sine, config.n, pi / config.n);
    const double error = check_layer(current, shape, exact, maxima, count, sine.get(),
                                     block.cart, times, &kernels);
    error_timer.stop();
    if (!std::isfinite(error)) throw std::runtime_error("nonfinite solution or nonzero physical boundary");
    const double total = global_max(MPI_Wtime()-total_start, block.cart);
    double discrete_error = 0;
    double reference_error = 0;
    if (options.verify) {
        wave::PhaseTimer verify(times, wave::verification);
        const double theta = 2*std::asin(std::sqrt(wx+wy+wz)*std::sin(pi/(2*config.n)));
        discrete_error = check_layer(current, shape, std::cos(config.steps*theta),
                                     maxima, count, sine.get(), block.cart);
        const double steps = config.steps + 1.0;
        const double tolerance = 8*std::numeric_limits<double>::epsilon()*steps*steps;
        if (!(discrete_error <= tolerance))
            throw std::runtime_error("discrete solution check failed");
        if (options.verify_reference) {
            reference_error = compare_reference(current, count, shape, config, block.cart);
            if (!(reference_error <= tolerance)) throw std::runtime_error("serial reference check failed");
        }
    }
    if (block.rank == 0) {
        std::cout << std::setprecision(17) << "solver_variant=mpi_cuda\nn=" << config.n
                  << "\nhalo_transfer=" << halos.transfer_name()
                  << "\nmpi_ranks=" << block.ranks << "\nprocess_grid=" << block.dims[0] << 'x'
                  << block.dims[1] << 'x' << block.dims[2] << "\ntime_steps=" << config.steps
                  << "\nphysical_final_time=" << config.final_time << "\ntau=" << dt
                  << "\nsolve_wall_seconds=" << elapsed << "\nend_to_end_seconds=" << total
                  << "\nmax_absolute_error=" << error << "\nboundary_check=passed\n";
        if (options.verify) std::cout << "halo_check=passed\ndiscrete_max_error=" << discrete_error << '\n';
        if (options.verify_reference) std::cout << "serial_max_difference=" << reference_error << '\n';
        if (options.verify_steps) wave::write_step_verification(std::cout, step_errors);
        wave::write_build_info(std::cout);
    }
    release.start();
}

}  // namespace

int main(int argc, char** argv) {
    const auto full_start = wave::Clock::now();
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) return 1;
    const double init_seconds = wave::seconds_since(full_start);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    bool ran = false, detailed = false;
    wave::Timing local{}, maxima{};
    local[wave::mpi_init] = init_seconds;
    try {
        if (argc == 2 && std::string(argv[1]) == "--help") {
            if (!rank) std::cout << "wave_solver_mpi_cuda [--n N] [--lx LX --ly LY --lz LZ] "
                                    "[--steps K] [--cfl F | --time T] [--dims IxJxK] "
                                    "[--halo-transfer packed|pitched|pinned] "
                                    "[--verify] [--verify-reference] [--verify-steps] [--timings]\n";
        } else {
            const auto options = parse(argc, argv);
            detailed = options.detailed;
            solve(options, detailed ? &local : nullptr);
            ran = true;
            if (detailed) MPI_Reduce(local.data(), maxima.data(), wave::phase_count,
                                     MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        }
    } catch (const std::exception& error) {
        std::cerr << "rank " << rank << ": " << error.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    const auto finalize_start = wave::Clock::now();
    if (MPI_Finalize() != MPI_SUCCESS) return 1;
    if (ran) wave::write_full_mpi_timing(std::cout, rank, full_start,
                                         finalize_start, detailed ? &maxima : nullptr);
}
