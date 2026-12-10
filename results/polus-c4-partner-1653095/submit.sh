#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
suffix=-ib.bmc.hpc.cs.msu.ru
bsub -J c4-mpi-partner -q short -x -n 48 -R 'span[ptile=16]' \
    -m "polus-c4$suffix polus-c2$suffix polus-c3$suffix" -W 00:12 \
    -oo "$PWD/lsf.%J.out" -eo "$PWD/lsf.%J.err" bash "$PWD/pilot.lsf"
