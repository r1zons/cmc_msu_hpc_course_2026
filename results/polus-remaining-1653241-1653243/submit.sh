#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
suffix=-ib.bmc.hpc.cs.msu.ru
submit() {
    local group=$1
    shift
    local slots=20 per=20 hosts="polus-c4$suffix"
    if [[ $group == pair ]]; then
        slots=32; per=16; hosts+=" polus-c3$suffix"
    fi
    bsub -q short -x -n "$slots" -R "span[ptile=$per]" -m "$hosts" -W 00:05 \
        -J "wave-remaining-$group" -oo "$PWD/lsf.%J.out" -eo "$PWD/lsf.%J.err" \
        bash "$PWD/remaining.lsf" "$group" "$@"
}
case ${1:-both} in
    pair|phases) submit "$@" ;;
    both) submit pair; submit phases ;;
    *) exit 2 ;;
esac
