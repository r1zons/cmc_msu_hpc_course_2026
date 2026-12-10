#!/usr/bin/env bash
# Run from the Polus snapshot with builds/cpu and source/ already available.
set -eo pipefail
export LC_ALL=C
source environment.sh
export POLUS_CONDA_BASE=/polusfs/modules/anaconda/anaconda3-2023.03
source source/scripts/polus/mpi_env.sh
nvcc=/usr/local/cuda-10.2/bin/nvcc
cuobjdump=/usr/local/cuda-10.2/bin/cuobjdump
toolchain=/opt/rh/devtoolset-7/root/usr/bin/g++
export OMPI_CC="${toolchain%/*}/gcc"
export PATH="${toolchain%/*}:$PATH"
"$nvcc" --version
mpicc --version | head -1
for arch in sm_35 sm_60; do
    make -C source -j2 mpi-cuda cuda HOST_COMP=mpicc NVCC="$nvcc" ARCH="$arch" \
        CXX="$toolchain" BUILD_DIR="$PWD/builds/$arch"
    for solver in builds/"$arch"/wave_solver{_cuda,_mpi_cuda}; do
        sha256sum "$solver"
        "$cuobjdump" -lelf "$solver"
        "$cuobjdump" --dump-resource-usage "$solver" | grep -E 'Function|SHARED'
        if ldd "$solver" | grep -Ei 'cublas|cusparse|not found'; then exit 1; fi
    done
done
"$nvcc" -ccbin mpicc -O3 source/submission/gpu-memory.cu -o builds/gpu-memory
set -o noclobber
exec 3>series-submissions.tsv
printf 'mode\tjob_id\n' >&3
if [[ $# == 0 ]]; then
    set -- gpu1 gpu2 hybrid8 openmp mpi hybrid2 serial serial-grid mpi-grid hybrid-grid mpi-32 hybrid-8x4
fi
for mode in "$@"; do
    extra=(-m polus-c4-ib.bmc.hpc.cs.msu.ru -R 'span[hosts=1]' -n 20)
    if [[ $mode == mpi-32 || $mode == hybrid-8x4 ]]; then
        extra=(-m 'polus-c2-ib.bmc.hpc.cs.msu.ru polus-c3-ib.bmc.hpc.cs.msu.ru' -R 'span[ptile=16]' -n 32)
    fi
    if [[ $mode == gpu* ]]; then
        extra+=(-gpu "num=${mode#gpu}:mode=exclusive_process")
    fi
    response=$(SERIES=$mode bsub -q short -x -W 00:25 "${extra[@]}" \
        -J "wave_handoff_$mode" -o "$mode.%J.out" -e "$mode.%J.err" < source/submission/polus_series.lsf)
    printf '%s\n' "$response"
    [[ $response =~ Job\ \<([0-9]+)\> ]]
    printf '%s\t%s\n' "$mode" "${BASH_REMATCH[1]}" >&3
done
