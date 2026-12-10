#!/bin/bash
set -euo pipefail

project=$(cd "$(dirname "$0")/.." && pwd)
mkdir "$1"
stage=$(cd "$1" && pwd)
cd "$project"

cp Makefile "$stage/"
mkdir "$stage/src" "$stage/include" "$stage/logs"
cp src/{main,wave,wave_mpi}.cpp "$stage/src/"
cp include/wave{,_build,_cart,_timing}.hpp "$stage/include/"
cp starling-workflow/{README.md,*.py,job.sh,preflight.sh,freeze.sh,serial.sh,*.csv} "$stage/"
cp -R starling-workflow/layouts "$stage/"
cp results/starling-fixed-complete/measurements.csv "$stage/historical-starling.csv"
git rev-parse HEAD > "$stage/base-revision.txt"
git status --short -- Makefile src include starling-workflow > "$stage/worktree-status.txt"

cd "$stage"
find Makefile src include layouts -type f -print | sort > source-files.txt
printf '%s\n' *.py *.sh *.csv >> source-files.txt
while IFS= read -r path; do shasum -a 256 "$path"; done < source-files.txt > sources.sha256
