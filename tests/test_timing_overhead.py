#!/usr/bin/env python3
"""Check timing fields and measure the cost of --timings on the same input."""

import math
import shlex
import statistics
import subprocess
import sys


def run(command, detailed):
    args = command + (["--timings"] if detailed else [])
    print("$", " ".join(shlex.quote(arg) for arg in args), flush=True)
    output = subprocess.check_output(args, text=True)
    print(output, end="", flush=True)
    lines = output.splitlines()
    fields = dict(line.split("=", 1) for line in lines if "=" in line)
    rank_rows = [dict(item.split("=", 1) for item in line.split())
                 for line in lines if line.startswith("timing_rank=")]
    if "mpi_ranks" in fields:
        assert sorted(int(row["timing_rank"]) for row in rank_rows) == list(
            range(int(fields["mpi_ranks"])))
    full = max((float(row["full_run_seconds"]) for row in rank_rows),
               default=float(fields["full_run_seconds"]))
    solve = float(fields["solve_wall_seconds"])
    assert 0 < solve <= full and math.isfinite(full)
    assert detailed == ("first_step_seconds" in fields)
    for field in ("first_step_seconds", "later_steps_seconds", "initialization_seconds",
                  "allocation_seconds", "error_check_seconds", "cleanup_seconds"):
        if detailed:
            assert 0 <= float(fields[field]) <= full, (field, fields[field], full)
    if detailed and rank_rows:
        assert 0 < float(fields["mpi_init_seconds"]) <= full
        assert all(0 <= float(row["mpi_finalize_seconds"]) <= full for row in rank_rows)
    if detailed and fields.get("solver_variant") == "mpi_cuda" and len(rank_rows) > 1:
        for field in ("pack_faces_seconds", "unpack_faces_seconds", "d2h_seconds",
                      "h2d_seconds", "mpi_post_seconds", "mpi_wait_seconds"):
            assert 0 < float(fields[field]) <= full, (field, fields[field], full)
    error = float(fields["max_absolute_error"])
    assert math.isfinite(error) and error >= 0
    return solve, full, error


def main():
    repeats = int(sys.argv[1])
    command = sys.argv[2:]
    if repeats < 1 or not command:
        sys.exit("usage: test_timing_overhead.py REPEATS COMMAND [ARGS...]")
    results = {False: [], True: []}
    for repeat in range(repeats):
        for detailed in (False, True) if repeat % 2 == 0 else (True, False):
            results[detailed].append(run(command, detailed))
    errors = [sample[2] for series in results.values() for sample in series]
    assert max(errors) - min(errors) <= 1e-14, errors
    for column, key in enumerate(("solve", "full_run")):
        reference = statistics.median(sample[column] for sample in results[False])
        detailed = statistics.median(sample[column] for sample in results[True])
        print(f"timing_overhead_{key}_baseline_median={reference:.17g}\n"
              f"timing_overhead_{key}_detailed_median={detailed:.17g}\n"
              f"timing_overhead_{key}_ratio={detailed/reference:.17g}")


if __name__ == "__main__":
    main()
