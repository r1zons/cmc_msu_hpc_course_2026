#!/usr/bin/env python3
"""Check the optimized serial executable and the OpenMP controls."""

import math
import subprocess
import sys


def fields(command):
    output = subprocess.check_output(command, text=True)
    return dict(line.split("=", 1) for line in output.splitlines() if "=" in line)


def check(serial, reference, openmp):
    build = fields([serial, "--build-info"])
    assert build["solver_variant"] == "optimized_serial"
    flags = build["build_flags"].split()
    assert {"-std=c++17", "-DWAVE_OPTIMIZED"} <= set(flags)
    assert not any(flag.startswith("-fopenmp") for flag in flags)

    cases = 0
    for n in (8, 9):
        for length in (1.0, math.pi):
            for steps in (1, 5):
                tau = 0.5 * length / (math.sqrt(3) * n)
                problem = ["--n", str(n), "--steps", str(steps), "--time", repr(steps * tau)]
                for axis in "xyz":
                    problem += ["--l" + axis, repr(length)]
                theta = 2 * math.asin(0.5 * math.sin(math.pi / (2 * n)))
                amplitude = math.sin(math.pi * (n // 2) / n) ** 3
                # Each step propagates rounding error through the second-order recurrence.
                tolerance = 32 * sys.float_info.epsilon * (steps + 1) ** 2
                checked = []
                for executable, threads, variant in ((serial, 1, "optimized_serial"),
                                                      (reference, 1, None),
                                                      (openmp, 1, "optimized_v2"),
                                                      (openmp, 4, "optimized_v2")):
                    output = fields([executable, *problem, "--threads", str(threads),
                                     "--verify", "--timings"])
                    assert output.get("solver_variant") == variant
                    assert int(output["openmp_threads"]) == threads
                    for phase in ("solve_wall", "full_run", "first_step", "later_steps", "verification"):
                        value = float(output[phase + "_seconds"])
                        assert math.isfinite(value) and value >= 0.0, (n, length, steps, phase, value)
                    errors = [float(output[f"step_{k}_max_absolute_error"]) for k in range(1, steps + 1)]
                    for k, error in enumerate(errors, 1):
                        exact_phase = math.pi * math.sqrt(3) * k * tau / length
                        expected = amplitude * abs(math.cos(k * theta) - math.cos(exact_phase))
                        assert abs(error - expected) <= tolerance, (n, length, k, error, expected)
                    assert abs(float(output["max_absolute_error"]) - errors[-1]) <= tolerance
                    checked.append(errors)
                assert all(abs(a - b) <= tolerance for errors in checked[1:]
                           for a, b in zip(checked[0], errors))
                cases += 1
    print(f"Optimized serial CLI passed {cases} cases against the discrete mode and three CPU controls.")


if __name__ == "__main__":
    check(*sys.argv[1:])
