#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
remote_name=${POLUS_RESULTS_NAME:-wave-remaining.irncLg}
[[ $remote_name =~ ^wave-remaining\.[A-Za-z0-9]+$ ]]
(( $# > 0 ))
for id in "$@"; do [[ $id =~ ^[0-9]+$ ]]; done
transfer=$(mktemp -d)
trap 'rm -rf "$transfer"' EXIT
ssh -C -B utun4 -o BatchMode=yes -o ConnectTimeout=20 -o ConnectionAttempts=2 \
    -o ServerAliveInterval=20 -o ServerAliveCountMax=3 \
    -l edu-cmc-skmodel26-623-05 polus.hpc.cs.msu.ru bash -s -- "$remote_name" "$@" \
    > "$transfer/bundle.b64" <<'REMOTE'
set -eu
export LC_ALL=C
cd "$HOME/$1"
shift
bundle=(cuda-build.log)
for id in "$@"; do
    state=$(bjobs -a -noheader -o stat "$id" | tr -d '[:space:]')
    case "$state" in DONE|EXIT) ;; *) echo "job $id: $state" >&2; exit 2 ;; esac
    archive="polus.$id.tar.gz"
    if [[ ! -f $archive ]]; then
        bjobs -a -l "$id" > "accounting.$id.txt"
        bhist -l "$id" > "history.$id.txt"
        files=(binary.sha256 build.log "job.$id" "lsf.$id.out" "lsf.$id.err"
               "accounting.$id.txt" "history.$id.txt")
        find "${files[@]}" -type f -print0 | sort -z | xargs -0 sha256sum > "evidence.$id.sha256"
        tar -czf "$archive.part" "${files[@]}" "evidence.$id.sha256"
        mv "$archive.part" "$archive"
    fi
    bundle+=("$archive")
done
sha256sum "${bundle[@]}" > bundle.sha256
bundle_tmp=$(mktemp)
trap 'rm -f "$bundle_tmp"' EXIT
tar -cf "$bundle_tmp" "${bundle[@]}" bundle.sha256
python3 - "$bundle_tmp" <<'PY'
import base64
import sys
import time

with open(sys.argv[1], "rb") as stream:
    for chunk in iter(lambda: stream.read(429), b""):
        print(base64.b64encode(chunk).decode(), flush=True)
        time.sleep(0.045)
PY
REMOTE
base64 -D -i "$transfer/bundle.b64" -o "$transfer/bundle.tar"
tar -xf "$transfer/bundle.tar" -C "$transfer"
(cd "$transfer" && shasum -s -a 256 -c bundle.sha256)
cp "$transfer/cuda-build.log" .
for id in "$@"; do
    cp "$transfer/polus.$id.tar.gz" .
    tar -xzf "polus.$id.tar.gz"
    shasum -s -a 256 -c "evidence.$id.sha256"
done
