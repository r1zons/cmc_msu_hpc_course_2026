#!/usr/bin/env bash

# Shared Polus toolchain configuration. Source this file from build and job
# scripts so the cluster-specific values remain in one place.
POLUS_CONDA_BASE=/polusfs/modules/anaconda/anaconda3-2023.03
POLUS_CONDA_ENV=wave-cpp17

# Exact LSF host restriction for the final V1 benchmark. Compute-side hostname
# spellings are recorded for analysis but do not replace this -m value.
POLUS_FULL_V1_HOST=polus-c4-ib.bmc.hpc.cs.msu.ru

# Full V1 benchmark scheduler defaults. Confirm the short-queue RUNLIMIT with
# `bqueues -l short` before submission and adjust the walltime here if needed.
POLUS_FULL_V1_QUEUE=short
POLUS_FULL_V1_WALLTIME=00:10
# Campaign placement assumption from the verified 2 x 16-slot strategy.
# Confirm current host/queue capacity before preparing a Polus campaign.
POLUS_MPI_SLOTS_PER_NODE=16

polus_cpu_env() {
    local nounset=0 status=0
    [[ $- != *u* ]] || nounset=1
    set +u
    source "$POLUS_CONDA_BASE/etc/profile.d/conda.sh" &&
        conda activate "$POLUS_CONDA_ENV" || status=$?
    if ((nounset)); then set -u; fi
    ((status == 0)) || return "$status"
    [[ -n ${CONDA_PREFIX:-} && -d $CONDA_PREFIX/lib ]] || {
        echo 'Missing library directory for the Polus CPU environment' >&2
        return 1
    }

    # Use the Makefile defaults. Explicit make arguments can still override them.
    unset CPPFLAGS LDFLAGS CXXFLAGS OPENMP_FLAGS
    export CXX="$CONDA_PREFIX/bin/powerpc64le-conda-linux-gnu-c++"
    case ":${LD_LIBRARY_PATH:-}:" in
        *":$CONDA_PREFIX/lib:"*) ;;
        *) export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
    esac
}

polus_mpi_ucx() {
    export OMPI_MCA_pml=ucx UCX_TLS=rc,self UCX_NET_DEVICES=mlx5_0:1
}
