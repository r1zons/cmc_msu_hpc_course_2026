#!/bin/bash
set -eo pipefail
export LC_ALL=C
source /usr/local/Modules/init/bash
module load mpi/mpich/4.3.0
set -u
set -o noclobber

[[ ! -e build && ! -e SHA256SUMS && ! -e build-environment.txt ]]
sha256sum -c sources.sha256
{
    hostname
    date --iso-8601=seconds
    module list
    g++ --version
    mpicxx --version
    mpicxx -show
    mpichversion
    srun --version
    srun --mpi=list
    scontrol show partition high
    scontrol show node pg5,pg6
} > build-environment.txt 2>&1
grep -qw pmi2 build-environment.txt
grep -Eq '^MPICH Version:[[:space:]]+4\.3\.0([[:space:]]|$)' build-environment.txt
make -j2 mpi-pure hybrid serial MPICXX=mpicxx CXX=g++ \
    CXXFLAGS='-O3 -march=x86-64 -Wall -Wextra -Wpedantic' | tee build-commands.log
binaries=(build/wave_solver_mpi_pure build/wave_solver_mpi build/wave_solver_serial)
for binary in "${binaries[@]}"; do
    "$binary" --build-info > "$binary.info"
    ldd "$binary" > "$binary.ldd"
    if grep -F 'not found' "$binary.ldd"; then
        exit 1
    fi
done
grep -q 'libmpi' build/wave_solver_mpi_pure.ldd
grep -q 'libmpi' build/wave_solver_mpi.ldd
grep -Eq 'lib(gomp|omp|iomp)[.]' build/wave_solver_mpi.ldd
if grep -E 'lib(gomp|omp|iomp)[.]' build/wave_solver_mpi_pure.ldd build/wave_solver_serial.ldd ||
   grep -q 'libmpi' build/wave_solver_serial.ldd; then
    exit 1
fi
sha256sum "${binaries[@]}" > SHA256SUMS
