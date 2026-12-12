#!/bin/sh
set -eu

solver=${1:-./build/wave_solver}
threads=${2:-2}

expect_failure() {
    description=$1
    shift
    if "$solver" "$@" >/dev/null 2>&1; then
        echo "$description unexpectedly succeeded" >&2
        exit 1
    fi
}

require_nonnegative_finite() {
    key=$1
    value=$(printf '%s\n' "$output" | awk -F= -v key="$key" '$1 == key { print $2 }')
    if ! awk -v value="$value" 'BEGIN {
        number = "^[+]?[0-9]+([.][0-9]*)?([eE][+-]?[0-9]+)?$"
        exit !(value ~ number && value + 0 >= 0)
    }'; then
        echo "$key is missing or is not a finite nonnegative number: $value" >&2
        exit 1
    fi
}

output=$("$solver" --n 4 --lx 1 --ly 1.5 --lz 2 --time 0.05 --steps 2 --threads "$threads")
require_nonnegative_finite solve_wall_seconds
require_nonnegative_finite max_absolute_error

output=$("$solver" --n 4 --lx 1 --ly 1.5 --lz 2 --time 0.05 --steps 2 --threads "$threads" --verify --timings)
require_nonnegative_finite solve_wall_seconds
require_nonnegative_finite step_verification_seconds
require_nonnegative_finite step_1_max_absolute_error
require_nonnegative_finite step_2_max_absolute_error
require_nonnegative_finite full_run_seconds
require_nonnegative_finite error_check_seconds
require_nonnegative_finite cleanup_seconds
printf '%s\n' "$output" | grep -q '^build_compiler=.'
printf '%s\n' "$output" | grep -q '^build_flags=.*-std=c++17'
printf '%s\n' "$output" | awk -F= '
    $1 == "max_absolute_error" { final = $2 }
    $1 == "step_2_max_absolute_error" { checked = $2 }
    END { exit !(final == checked) }
'

expect_failure "unstable CLI configuration" \
    --n 4 --lx 1 --ly 1 --lz 1 --time 1 --steps 1 --threads 1
expect_failure "missing required CLI option" \
    --n 4 --lx 1 --ly 1 --lz 1 --time 0.01 --steps 2
expect_failure "unknown CLI option" --unknown 1
expect_failure "duplicate CLI option" \
    --n 4 --n 5 --lx 1 --ly 1 --lz 1 --time 0.01 --steps 2 --threads 1
expect_failure "duplicate timing flag" \
    --n 4 --lx 1 --ly 1 --lz 1 --time 0.01 --steps 2 --threads 1 --timings --timings
expect_failure "missing value before another option" \
    --n 4 --lx 1 --ly 1 --lz 1 --time --steps 2 --threads 1
for bad_n in ' 4' +4 -4 4x 18446744073709551616; do
    expect_failure "invalid integer ($bad_n)" \
        --n "$bad_n" --lx 1 --ly 1 --lz 1 --time 0.01 --steps 2 --threads 1
done
expect_failure "NaN domain length" \
    --n 4 --lx nan --ly 1 --lz 1 --time 0.01 --steps 2 --threads 1
expect_failure "infinite physical time" \
    --n 4 --lx 1 --ly 1 --lz 1 --time inf --steps 2 --threads 1
# The analytical check overflows while evaluating pi times a large coordinate.
expect_failure "non-finite numerical error" \
    --n 4 --lx 1e308 --ly 1.3 --lz 2 --time 0.05 --steps 2 --threads "$threads" --verify
if [ "$threads" = 1 ]; then
    expect_failure "serial CLI with multiple threads" \
        --n 4 --lx 1 --ly 1 --lz 1 --time 0.01 --steps 2 --threads 2
fi

"$solver" --help >/dev/null
echo "All CLI tests passed."
