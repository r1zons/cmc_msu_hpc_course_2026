export LC_ALL=C
source source/scripts/polus/config.sh && polus_cpu_env || return 1
unset GOMP_CPU_AFFINITY OMP_THREAD_LIMIT
export OMP_DYNAMIC=FALSE OMP_PROC_BIND=close OMP_DISPLAY_AFFINITY=TRUE
