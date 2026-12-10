#!/bin/bash
set -eo pipefail
export LC_ALL=C PYTHONDONTWRITEBYTECODE=1
cd "${SLURM_SUBMIT_DIR:?}"
source /usr/local/Modules/init/bash
module load mpi/mpich/4.3.0
exec python3 experiments.py run "$1"
