#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
submit() {
    local pool=$1
    shift
    local suffix=-ib.bmc.hpc.cs.msu.ru
    local slots=20 hosts="polus-c4$suffix"
    if [[ $pool == pair ]]; then
        slots=40
        hosts+=" polus-c3$suffix"
    fi
    bsub -q short -x -n "$slots" -R 'span[ptile=20]' -m "$hosts" -W 00:07 \
      -J "wave-cpu-$pool" -oo "$PWD/lsf.%J.out" -eo "$PWD/lsf.%J.err" \
      bash "$PWD/series.lsf" "$pool" "$@"
}
case ${1:-both} in
    single|pair) submit "$@" ;;
    both) submit single; submit pair ;;
    *) exit 2 ;;
esac
