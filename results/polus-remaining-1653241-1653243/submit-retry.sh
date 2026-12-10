#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bsub -q short -x -n 20 -R 'span[ptile=20]' -m polus-c4-ib.bmc.hpc.cs.msu.ru \
    -W 00:04 -J wave-phase-one -oo "$PWD/lsf.%J.out" -eo "$PWD/lsf.%J.err" \
    bash "$PWD/remaining-retry.lsf" phases 1
