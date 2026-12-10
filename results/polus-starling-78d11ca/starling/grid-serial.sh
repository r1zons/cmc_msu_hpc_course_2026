#!/bin/bash
set -euo pipefail
export LC_ALL=C OMP_NUM_THREADS=1 STARLING_RANKS_PER_NODE=1
cd "${SLURM_SUBMIT_DIR:?}"
set -o noclobber
[[ $(scontrol show hostnames "$SLURM_JOB_NODELIST") == pg5 ]]
binary=build/wave_solver_serial
actual=$(sha256sum "$binary")
grep -Fx -- "$actual" SHA256SUMS >&2
while IFS=, read -r id ranks threads dims nodes n length steps cfl rep detailed; do
    [[ $id != measurement_id ]] || continue
    prefix="logs/$id.$SLURM_JOB_ID"
    printf '%s\n' "$actual" > "$prefix.binary"
    t=$(python3 -c 'from math import sqrt; import sys; n,l,k=map(float,sys.argv[1:]); print(k*0.5*l/(sqrt(3)*n))' "$n" "$length" "$steps")
    extra=()
    if [[ $detailed == 1 ]]; then extra+=(--timings); fi
    env -u SLURM_CPUS_PER_TASK -u SLURM_TRES_PER_TASK -u SLURM_THREADS_PER_CORE -u SLURM_HINT \
        srun --mpi=none --ntasks=1 --cpu-bind=verbose,none --kill-on-bad-exit=1 \
        --input=none python3 rank.py "$prefix" "$binary" --n "$n" --lx "$length" --ly "$length" --lz "$length" \
        --steps "$steps" --threads 1 --time "$t" "${extra[@]}" > "$prefix.stdout"
    printf 'exit_status=0\n' > "$prefix.status"
done < "$1"
