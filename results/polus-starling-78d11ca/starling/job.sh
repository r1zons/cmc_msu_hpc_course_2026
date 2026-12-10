#!/bin/bash
set -euo pipefail
export LC_ALL=C
cd "${SLURM_SUBMIT_DIR:?}"
source /usr/local/Modules/init/bash
module load mpi/mpich/4.3.0

if [[ ${1:-} == pilot ]]; then
    shift
    nodes=$1
    ranks=$2
    threads=$3
    dims=$4
    n=$5
    length=1
    steps=$6
    cfl=0.5
    set -- --verify
    prefix="logs/pilot.${SLURM_JOB_ID}"
    srun --mpi=none -N "$nodes" -n "$nodes" --ntasks-per-node=1 -l bash -c '
        hostname -s; lscpu; ls /sys/class/infiniband; ip -br link
        ls -d /sys/devices/system/node/node[0-9]*' >"$prefix.hardware"
else
    [[ ${1:?} =~ ^r[0-9]+-t[0-9]+(-large|-96|-retry)?$ ]]
    row=$(sed -n "$((SLURM_ARRAY_TASK_ID+2))p" "layouts/$1.csv")
    IFS=, read -r id ranks threads dims nodes n length steps cfl repetition detailed <<< "$row"
    [[ -n $id && $steps -gt 0 && $cfl == 0.5 ]]
    set --
    if [[ $detailed == 1 ]]; then set -- --timings; fi
    prefix="logs/$id.${SLURM_JOB_ID}"
fi
[[ $nodes == "$SLURM_JOB_NUM_NODES" && $ranks == "$SLURM_NTASKS" && $threads == "$SLURM_CPUS_PER_TASK" ]]
expected_hosts=$'pg5'
[[ $nodes == 1 ]] || expected_hosts=$'pg5\npg6'
[[ $(scontrol show hostnames "$SLURM_JOB_NODELIST") == "$expected_hosts" ]]

binary=build/wave_solver_mpi_pure
if [[ $threads != 1 ]]; then
    binary=build/wave_solver_mpi
fi
actual=$(sha256sum "$binary")
grep -Fx -- "$actual" SHA256SUMS >&2

export OMP_NUM_THREADS="$threads" OMP_DYNAMIC=FALSE OMP_PLACES=cores
export OMP_PROC_BIND=close OMP_DISPLAY_AFFINITY=TRUE
export STARLING_RANKS_PER_NODE=$(((ranks+nodes-1)/nodes))
printf 'job=%s nodes=%s nodelist=%s cpus_per_node=%s\n' "$SLURM_JOB_ID" "$nodes" "$SLURM_JOB_NODELIST" "$SLURM_JOB_CPUS_PER_NODE" >&2
set -o noclobber
printf '%s\n' "$actual" >"$prefix.binary"
status=0
env -u SLURM_CPUS_PER_TASK -u SLURM_TRES_PER_TASK -u SLURM_THREADS_PER_CORE -u SLURM_HINT \
    srun --mpi=pmi2 --ntasks="$ranks" \
    --ntasks-per-node="$STARLING_RANKS_PER_NODE" \
    --distribution=block:block --cpu-bind=verbose,none --kill-on-bad-exit=1 \
    python3 rank.py "$prefix" "$binary" --n "$n" --lx "$length" \
    --ly "$length" --lz "$length" --steps "$steps" --cfl "$cfl" --threads "$threads" \
    --dims "$dims" "$@" >"$prefix.stdout" || status=$?
if [[ $status == 0 ]]; then
    python3 rank.py --check "$prefix" "$ranks" "$threads" "$nodes" || status=$?
fi
printf 'exit_status=%s\n' "$status" >"$prefix.status"
exit "$status"
