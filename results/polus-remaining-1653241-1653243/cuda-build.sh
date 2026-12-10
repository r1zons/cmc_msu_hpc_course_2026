#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
export LC_ALL=C
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
module load OpenMPI/4.0.2
export OMPI_CC=/opt/rh/devtoolset-7/root/usr/bin/gcc
export OMPI_CXX=/opt/rh/devtoolset-7/root/usr/bin/g++
export CXX="$OMPI_CXX"
unset CPPFLAGS LDFLAGS CXXFLAGS CUDA_FLAGS MPI_CUDA_CPPFLAGS MPI_CUDA_LIBS
nv=/usr/local/cuda-10.2/bin
mkdir -p sm35
{
    hostname
    date -u +%FT%TZ
    (cd source && sha256sum -c ../cuda-sources.sha256)
    "$nv/nvcc" --version
    mpicc --version
    "$CXX" --version
    ompi_info --version
    rc=0
    make -C source cuda mpi-cuda ARCH=sm_35 HOST_COMP=mpicc NVCC="$nv/nvcc" BUILD_DIR="$PWD/sm35" || rc=$?
    printf 'make_exit_status=%s\n' "$rc"
    [[ $rc == 0 ]]
    for binary in sm35/wave_solver_cuda sm35/wave_solver_mpi_cuda; do
        sha256sum "$binary"
        listing=$("$nv/cuobjdump" -lelf "$binary")
        printf '%s\n' "$listing"
        [[ $listing == *sm_35.cubin* ]]
    done
    printf 'cuda_check_exit_status=0\n'
} 2>&1 | tee cuda-build.log
