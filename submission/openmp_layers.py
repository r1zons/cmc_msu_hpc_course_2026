"""Paired OpenMP measurements in an exclusive C4 allocation."""
import csv
import hashlib
import math
import os
from pathlib import Path
import socket
from statistics import median, mean, stdev
import subprocess
import sys
from time import perf_counter, sleep


def processors():
    sockets = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        package, core = (int((path / name).read_text())
                         for name in ("physical_package_id", "core_id"))
        sockets.setdefault(package, {}).setdefault(core, []).append(cpu)
    packages = [list(cores.values()) for cores in sockets.values()]
    assert sorted(map(len, packages)) == [10, 10], packages
    return packages


def mask(text):
    cpus = []
    for part in text.split(","):
        start, _, stop = part.partition("-")
        cpus.extend(range(int(start), int(stop or start) + 1))
    return tuple(cpus)


def measure_affinity(pid, expected):
    task = Path(f"/proc/{pid}/task")
    deadline = perf_counter() + 2.0
    observed = []
    while perf_counter() < deadline:
        try:
            observed = sorted(mask(line.split()[-1])
                              for status in task.glob("*/status")
                              for line in status.read_text().splitlines()
                              if line.startswith("Cpus_allowed_list:"))
        except FileNotFoundError:
            continue
        if observed == expected:
            break
        sleep(0.02)
    return observed


def benchmark():
    assert socket.gethostname().split(".")[0] == "polus-c4-ib"
    job = os.environ["LSB_JOBID"]
    out = Path(f"openmp-layers.{job}")
    out.mkdir()
    left, right = processors()
    placements = {"1": left[:1], "10-local": left, "10-split": left[:5] + right[:5],
                  "20": left + right}
    october = (Path.home() / "proj/results/polus/optimization_ab/2026-10-23_14-51-36"
               / "bin/wave_solver_optimized")
    binaries = {"october": october, **{
        name: Path.cwd() / f"build-{name}/wave_solver_opt"
        for name in ("october-o3", "before", "error", "final")}}
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in binaries.items()}
    assert hashes["october"] == "e81d4b7caff79f107be6a656ea7b38ee6324a29a2d1198f66d6503a7858d445b"
    with (out / "runs.csv").open("x", buffering=1, newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow("job,placement,threads,rep,variant,solve_s,full_s,error,peak_kib,sha256,affinity".split(","))
        for name, cores in placements.items():
            spec = ",".join("{" + ",".join(map(str, core)) + "}" for core in cores)
            expected = sorted(map(tuple, cores))
            env = dict(os.environ, OMP_NUM_THREADS=str(len(cores)), OMP_PLACES=spec,
                       OMP_PROC_BIND="close", OMP_DYNAMIC="FALSE",
                       OMP_DISPLAY_AFFINITY="TRUE", OMP_AFFINITY_FORMAT="%A")
            for rep in range(5):
                versions = list(binaries)
                for variant in versions[rep % len(versions):] + versions[:rep % len(versions)]:
                    stem = out / f"{name}.{rep + 1}.{variant}"
                    cmd = [str(binaries[variant]), "--n", "512", "--lx", "1",
                           "--ly", "1", "--lz", "1", "--steps", "20",
                           "--time", "0.011276372445109879", "--threads", str(len(cores))]
                    stdout, stderr = Path(f"{stem}.stdout"), Path(f"{stem}.stderr")
                    with stdout.open("x") as out_stream, stderr.open("x") as err_stream:
                        start = perf_counter()
                        with subprocess.Popen(cmd, stdout=out_stream, stderr=err_stream, env=env) as process:
                            observed = measure_affinity(process.pid, expected)
                            _, status, usage = os.wait4(process.pid, 0)
                            full = perf_counter() - start
                            process.returncode = os.waitstatus_to_exitcode(status)
                            if process.returncode:
                                raise subprocess.CalledProcessError(process.returncode, cmd)
                    fields = dict(line.split("=", 1) for line in stdout.read_text().splitlines())
                    Path(f"{stem}.affinity").write_text(repr(observed) + "\n")
                    assert observed == expected, (spec, observed)
                    assert fields["solver_variant"] == "optimized_v2"
                    assert int(fields["n"]) == 512 and int(fields["time_steps"]) == 20
                    assert int(fields["openmp_threads"]) == len(cores)
                    assert math.isclose(float(fields["physical_final_time"]), 0.011276372445109879)
                    solve = fields["solve_wall_seconds"]
                    error = fields["max_absolute_error"]
                    assert 0 < float(solve) <= float(full) and abs(float(error) - 4.42690129e-9) < 1e-13
                    writer.writerow([job, name, len(cores), rep + 1, variant, solve, full, error,
                                     usage.ru_maxrss, hashes[variant], spec])
    summarize(out / "runs.csv")


def summarize(path):
    groups = {}
    with Path(path).open() as stream:
        for row in csv.DictReader(stream):
            groups.setdefault((row["placement"], row["variant"]), []).append(row)
    for (placement, variant), rows in groups.items():
        assert len(rows) == 5
        solve, full = ([float(row[key]) for row in rows] for key in ("solve_s", "full_s"))
        print(placement, variant, f"solve={median(solve):.6f} cv={100*stdev(solve)/mean(solve):.3f}%",
              f"full={median(full):.3f} cv={100*stdev(full)/mean(full):.3f}%",
              f"rss_kib={median(int(row['peak_kib']) for row in rows)}", flush=True)


if __name__ == "__main__":
    summarize(sys.argv[1]) if len(sys.argv) > 1 else benchmark()
