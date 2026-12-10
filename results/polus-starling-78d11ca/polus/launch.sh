#!/bin/bash
set -eo pipefail
export LC_ALL=C
source environment.sh
export POLUS_CONDA_BASE=/polusfs/modules/anaconda/anaconda3-2023.03
source source/scripts/polus/mpi_env.sh
phase=$1
export WAVE_N="${2:-1000}" WAVE_K="${3:-2}"
c4=polus-c4-ib.bmc.hpc.cs.msu.ru
if [[ $phase == pilot-c2 || $phase == large ]]; then c4=polus-c2-ib.bmc.hpc.cs.msu.ru; fi
export WAVE_REUSE_OMP_SHA
if [[ $phase == build ]]; then
    (cd source; sha256sum -c ../solver-sources.sha256)
    "$CXX" --version
    mpicxx --showme
    make -C source -j2 all optimized serial mpi-pure hybrid BUILD_DIR="$PWD/builds/cpu"
    mkdir -p builds/sm_60
    export OMPI_CC=/opt/rh/devtoolset-7/root/usr/bin/gcc
    export PATH="/opt/rh/devtoolset-7/root/usr/bin:$PATH"
    nvcc=/usr/local/cuda-10.2/bin/nvcc
    "$nvcc" --version
    make -C source -j2 mpi-cuda cuda HOST_COMP=mpicc ARCH=sm_60 \
        CXX=/opt/rh/devtoolset-7/root/usr/bin/g++ NVCC="$nvcc" BUILD_DIR="$PWD/builds/sm_60"
    "$nvcc" -ccbin mpicc -O3 source/submission/gpu-memory.cu -o builds/gpu-memory
    sha256sum builds/cpu/wave_solver* builds/sm_60/wave_solver* > SHA256SUMS
    for name in wave_solver_serial wave_solver_opt wave_solver_mpi_pure wave_solver_mpi; do
        builds/cpu/"$name" --build-info > "builds/cpu/$name.info"
        ldd builds/cpu/"$name" > "builds/cpu/$name.ldd"
    done
    ! grep -Eq 'lib(gomp|mpi)' builds/cpu/wave_solver_serial.ldd
    ! grep -q libgomp builds/cpu/wave_solver_mpi_pure.ldd
    grep -q libgomp builds/cpu/wave_solver_mpi.ldd
    exit
fi
sha256sum -c SHA256SUMS
set -o noclobber
exec 3>"$phase.tsv"
printf 'phase\tmode\tjob\tlengths\tN\tK\n' >&3
submit() {
    local mode=$1 lengths=$2
    local extras=(-m "$c4" -R 'span[hosts=1]' -n 20)
    if [[ $mode == mpi-32 || $mode == hybrid-8x4 ]]; then
        extras=(-m 'polus-c2-ib.bmc.hpc.cs.msu.ru polus-c3-ib.bmc.hpc.cs.msu.ru' -R 'span[ptile=16]' -n 32)
    fi
    if [[ $mode == gpu* ]]; then extras+=(-gpu "num=${mode#gpu}:mode=exclusive_process"); fi
    local response
    response=$(SERIES=$mode WAVE_LENGTHS=$lengths bsub -q short -x -W 00:25 "${extras[@]}" \
        -J "wave_${phase}_$mode" -o "$mode.%J.out" -e "$mode.%J.err" < source/submission/polus_series.lsf)
    printf '%s\n' "$response"
    [[ $response =~ Job\ \<([0-9]+)\> ]]
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$phase" "$mode" "${BASH_REMATCH[1]}" "$lengths" "$WAVE_N" "$WAVE_K" >&3
}
if [[ $phase == pilot ]]; then
    export WAVE_PILOT=1
    submit gpu1 1
    submit serial 1
elif [[ $phase == pilot-c2 ]]; then
    export WAVE_PILOT=1
    submit gpu1 1
    submit hybrid8 1
elif [[ $phase == standard-retry ]]; then
    submit serial-grid 1,pi
elif [[ $phase == standard ]]; then
    for mode in serial-grid openmp-grid mpi-grid hybrid-grid mpi-32 hybrid-8x4; do submit "$mode" 1,pi; done
elif [[ $phase == large ]]; then
    for mode in gpu1 gpu2 mpi openmp hybrid8; do submit "$mode" 1,pi; done
    for length in 1 pi; do submit serial "$length"; done
else
    exit 2
fi
