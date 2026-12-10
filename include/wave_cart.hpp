#ifndef WAVE_CART_HPP
#define WAVE_CART_HPP

#define OMPI_SKIP_MPICXX 1
#include <mpi.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>

namespace wave {

using Axes = std::array<int, 3>;

struct CartesianBlock {
    MPI_Comm cart = MPI_COMM_NULL;
    Axes dims, coord{}, n{}, offset{}, extent{};
    std::array<int, 6> neighbors{};
    int rank = 0, ranks = 0;

    CartesianBlock(int interior, Axes requested) : dims(requested) {
        MPI_Comm_size(MPI_COMM_WORLD, &ranks);
        if (dims[0] != 0 &&
            (ranks % dims[0] || (ranks / dims[0]) % dims[1] ||
             (ranks / dims[0] / dims[1]) != dims[2]))
            throw std::invalid_argument("--dims product must equal MPI rank count");
        MPI_Dims_create(ranks, 3, dims.data());
        for (int d : dims)
            if (d > interior) throw std::invalid_argument("process grid has empty blocks");
        const Axes periods{};
        MPI_Cart_create(MPI_COMM_WORLD, 3, dims.data(), periods.data(), 0, &cart);
        MPI_Comm_rank(cart, &rank);
        MPI_Cart_coords(cart, rank, 3, coord.data());
        for (int axis = 0; axis < 3; ++axis) {
            const int base = interior / dims[axis], extra = interior % dims[axis];
            n[axis] = base + (coord[axis] < extra);
            offset[axis] = coord[axis] * base + std::min(coord[axis], extra);
            extent[axis] = n[axis] + 2;
            MPI_Cart_shift(cart, axis, 1, &neighbors[2*axis], &neighbors[2*axis+1]);
        }
    }

    ~CartesianBlock() { MPI_Comm_free(&cart); }
    CartesianBlock(const CartesianBlock&) = delete;
    CartesianBlock& operator=(const CartesianBlock&) = delete;

    std::size_t at(int i, int j, int k) const {
        return (std::size_t(i) * extent[1] + j) * extent[2] + k;
    }
};

}  // namespace wave
#endif
