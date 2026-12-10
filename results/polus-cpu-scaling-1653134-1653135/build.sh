#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source environment.sh
unset CPPFLAGS LDFLAGS CXXFLAGS OPENMP_FLAGS
(cd source && sha256sum --quiet -c ../source.sha256)
{
    "$CXX" --version
    "$MPICXX" --showme
    ompi_info --version
    ompi_info --param pml ucx
    make -C source mpi-pure hybrid optimized BUILD_DIR="$PWD/bin" CXXFLAGS='-O3 -Wall -Wextra -Wpedantic'
    for solver in bin/wave_solver_mpi_pure bin/wave_solver_mpi bin/wave_solver_opt; do
        echo "binary=$solver"
        "$solver" --build-info
        ldd "$solver"
    done
} 2>&1 | tee build.log
(cd bin && sha256sum wave_solver_mpi_pure wave_solver_mpi wave_solver_opt) > binary.sha256
