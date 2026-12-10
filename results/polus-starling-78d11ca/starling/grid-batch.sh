#!/bin/bash
set -euo pipefail
export LC_ALL=C WAVE_CHECK_WORKERS=1 PYTHONDONTWRITEBYTECODE=1
cd "${SLURM_SUBMIT_DIR:?}"
layout=$1
while IFS= read -r index; do
    SLURM_ARRAY_TASK_ID=$index bash job.sh "$layout" </dev/null
done < "tasks/$layout"
