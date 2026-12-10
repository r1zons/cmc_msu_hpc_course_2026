#!/bin/bash
set -euo pipefail
export LC_ALL=C OMP_NUM_THREADS=1 STARLING_RANKS_PER_NODE=1
cd "${SLURM_SUBMIT_DIR:?}"
set -o noclobber
[[ $(scontrol show hostnames "$SLURM_JOB_NODELIST") == pg5 ]]
binary=build/wave_solver_serial
actual=$(sha256sum "$binary")
grep -Fx -- "$actual" SHA256SUMS >&2
for n in 128 256 512; do
    for length in 1 3.1415926535897931; do
        final_time=$(python3 -c 'from math import sqrt; import sys; x = int(sys.argv[1]) / float(sys.argv[2]); print(20 * (0.5 / sqrt(x*x + x*x + x*x)))' "$n" "$length")
        for rep in 1 2 3; do
            prefix="logs/serial-n$n-l$length-rep$rep.${SLURM_JOB_ID}"
            printf '%s\n' "$actual" > "$prefix.binary"
            env -u SLURM_CPUS_PER_TASK -u SLURM_TRES_PER_TASK -u SLURM_THREADS_PER_CORE -u SLURM_HINT \
                srun --mpi=none --ntasks=1 --cpu-bind=verbose,none --kill-on-bad-exit=1 \
                python3 rank.py "$prefix" "$binary" --n "$n" --lx "$length" --ly "$length" --lz "$length" \
                --steps 20 --threads 1 --time "$final_time" > "$prefix.stdout"
        done
    done
done
