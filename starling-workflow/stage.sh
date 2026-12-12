#!/bin/bash
set -euo pipefail

project=$(cd "$(dirname "$0")/.." && pwd)
mkdir "$1"
stage=$(cd "$1" && pwd)
cd "$project"

cp Makefile "$stage/"
mkdir "$stage/src" "$stage/include" "$stage/logs"
cp src/{main,wave,wave_cli,wave_mpi}.cpp "$stage/src/"
cp include/wave{,_build,_cart,_cli,_timing}.hpp "$stage/include/"
cp starling-workflow/{README.md,*.py,job.sh,preflight.sh,freeze.sh,serial.sh,*.csv} "$stage/"
cp -R starling-workflow/layouts "$stage/"
cp results/starling-fixed-complete/measurements.csv "$stage/historical-starling.csv"
if [[ -e .git ]]; then
    git rev-parse HEAD > "$stage/base-revision.txt"
    git status --short -- Makefile src include starling-workflow > "$stage/worktree-status.txt"
else
    # A source archive has checksums but no Git history.
    echo unavailable > "$stage/base-revision.txt"
    echo 'source archive without Git metadata' > "$stage/worktree-status.txt"
fi

cd "$stage"
find Makefile src include layouts -type f -print | sort > source-files.txt
printf '%s\n' *.py *.sh *.csv >> source-files.txt
if command -v sha256sum >/dev/null 2>&1; then
    checksum=(sha256sum)
else
    checksum=(shasum -a 256)
fi
while IFS= read -r path; do "${checksum[@]}" "$path"; done < source-files.txt > sources.sha256
