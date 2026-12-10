#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source source/scripts/polus/config.sh
source "$POLUS_CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$POLUS_CONDA_ENV"
export CXX="$CONDA_PREFIX/bin/powerpc64le-conda-linux-gnu-c++"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
source source/scripts/polus/mpi_env.sh
export LC_ALL=C
unset CPPFLAGS LDFLAGS CXXFLAGS
{
    sha256sum --quiet -c <(cat source.sha256 | sed 's@  @  source/@')
    "$CXX" --version
    "$MPICXX" --showme
    ompi_info --version
    ompi_info --param pml ucx
    make -C source mpi-pure BUILD_DIR="$PWD/bin" CXXFLAGS='-O3 -Wall -Wextra -Wpedantic'
    bin/wave_solver_mpi_pure --build-info
    ldd bin/wave_solver_mpi_pure
} 2>&1 | tee build.log
(cd bin && sha256sum wave_solver_mpi_pure) > binary.sha256
