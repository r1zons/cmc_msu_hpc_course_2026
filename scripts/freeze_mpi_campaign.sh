#!/usr/bin/env bash
# Freeze already-built executables and provenance into an empty campaign bin/.
set -euo pipefail
[[ $# == 1 ]] || { echo 'usage: freeze_mpi_campaign.sh CAMPAIGN_DIR' >&2; exit 2; }
campaign=$(cd "$1" && pwd -P)
repo=$(cd "$(dirname "$0")/.." && pwd -P)
[[ -d $campaign/bin && -z $(ls -A "$campaign/bin") ]] || {
  echo 'campaign bin/ must exist and be empty; refusing to overwrite frozen files' >&2; exit 2;
}
build=${WAVE_MPI_BIN_DIR:-$repo/build}
binaries=(wave_solver_mpi_pure wave_solver_mpi wave_solver_opt)
for binary in "${binaries[@]}"; do
  [[ -x "$build/$binary" ]] || { echo "missing executable: $build/$binary" >&2; exit 2; }
done
for binary in "${binaries[@]}"; do
  cp "$build/$binary" "$campaign/bin/$binary"
done
(cd "$campaign/bin"; sha256sum "${binaries[@]}") > "$campaign/bin/SHA256SUMS"
{
  printf 'timestamp_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf 'hostname=%s\n' "$(hostname -f 2>/dev/null || hostname)"
  for binary in "${binaries[@]}"; do
    printf '\n[%s]\n' "$binary"
    if info=$("$campaign/bin/$binary" --build-info 2>/dev/null) &&
       [[ $info == build_compiler=* && $info == *$'\nbuild_flags='* ]]; then
      printf '%s\n' "$info"
    else
      printf 'build_compiler=unavailable\nbuild_flags=unavailable\n'
    fi
  done
  printf '\nmpi_wrapper_on_freeze_host=%s\n' "${MPICXX:-mpicxx}"
  printf 'mpi_wrapper_flags_on_freeze_host=%s\n' "$("${MPICXX:-mpicxx}" --showme 2>&1 || true)"
  mpi_info=$("${MPIEXEC:-mpirun}" --version 2>&1 || true)
  printf 'mpi_version=%s\n' "${mpi_info%%$'\n'*}"
  cat "$campaign/bin/SHA256SUMS"
} > "$campaign/bin/build-and-runtime.txt"
"${PYTHON:-python3}" - "$campaign/metadata.json" "$campaign/bin/build-and-runtime.txt" <<'PY'
import json,sys
p=sys.argv[1]
with open(p) as f: d=json.load(f)
d['binary_freeze']={'path':'bin/','sha256_file':'bin/SHA256SUMS','runtime_build_metadata':'bin/build-and-runtime.txt','frozen':True,
                    'solvers':{'mpi':'wave_solver_mpi_pure','hybrid':'wave_solver_mpi'}}
with open(p+'.tmp','w') as f: json.dump(d,f,indent=2,sort_keys=True); f.write('\n')
import os; os.replace(p+'.tmp',p)
PY
echo "Frozen binaries in $campaign/bin"
