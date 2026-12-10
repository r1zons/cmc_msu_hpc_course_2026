#!/bin/bash
set -euo pipefail
workflow=$(cd "$(dirname "$0")" && pwd)
campaign=$(cd "$1" && pwd)
mkdir "$campaign/experiments"
cp "$workflow"/{rank.py,collect.py,experiments.py,experiment-build.sh,experiment-job.sh} "$campaign/experiments/"
cp "$workflow/orchestrate.sh" "$campaign/"
cd "$campaign/experiments"
mkdir logs
shasum -a 256 ./*.py ./*.sh > experiment-sources.sha256
