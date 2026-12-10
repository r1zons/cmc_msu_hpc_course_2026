#!/bin/bash
set -eo pipefail
export LC_ALL=C PYTHONDONTWRITEBYTECODE=1
source /usr/local/Modules/init/bash
module load mpi/mpich/4.3.0
set -u
set -o noclobber

sha256sum -c experiment-sources.sha256
(cd ..; sha256sum -c sources.sha256; sha256sum -c SHA256SUMS)
mkdir build
ln -s ../../build build/O3
{
    date --iso-8601=seconds
    g++ --version
    mpicxx --version
    mpicxx -show
    mpichversion
    module list
} > build-environment.txt 2>&1
make -C .. -j2 mpi-pure hybrid MPICXX=mpicxx CXX=g++ BUILD_DIR="$PWD/build/O2" \
    CXXFLAGS='-O2 -march=x86-64 -Wall -Wextra -Wpedantic' | tee build-commands.log
binaries=(build/O{2,3}/wave_solver_mpi{,_pure})
for binary in "${binaries[@]}"; do
    tag=${binary#build/}
    "$binary" --build-info > "${tag/\//-}.info"
    ldd "$binary" > "${tag/\//-}.ldd"
    if grep -F 'not found' "${tag/\//-}.ldd"; then
        exit 1
    fi
done
diff -u <(sed 's/-O2/-Ox/' O2-wave_solver_mpi.info) <(sed 's/-O3/-Ox/' O3-wave_solver_mpi.info)
diff -u <(sed 's/-O2/-Ox/' O2-wave_solver_mpi_pure.info) <(sed 's/-O3/-Ox/' O3-wave_solver_mpi_pure.info)
grep -E 'lib(gomp|omp|iomp)[.]' O2-wave_solver_mpi.ldd
if grep -E 'lib(gomp|omp|iomp)[.]' O2-wave_solver_mpi_pure.ldd; then
    exit 1
fi
sha256sum "${binaries[@]}" > SHA256SUMS
