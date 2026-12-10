"""One independently restartable LSF group. Keep normal and diagnostic records."""
import csv
import hashlib
import itertools
import math
import re
from openmp_layers import processors
import os
from pathlib import Path
import subprocess
import sys


def plan(group):
    if group == "openmp-grid":
        return [(n, 20, 1, p) for n, p in itertools.product((128,256,512), (1,4,8,10,16,20))]
    if group == "serial-grid":
        return [(n, 20, 1, 1) for n in (128, 256, 512)]
    if group in ("mpi-grid", "hybrid-grid"):
        threads = 1 if group == "mpi-grid" else 4
        ranks = (1, 4, 8, 16) if threads == 1 else (1, 2, 4)
        return [(n, 20, rank, threads) for n, rank in itertools.product((128, 256, 512), ranks)]
    if group in ("mpi-32", "hybrid-8x4"):
        ranks, threads = (32, 1) if group == "mpi-32" else (8, 4)
        return [(n, 20, ranks, threads) for n in (128, 256, 512)]
    return [(int(os.environ["WAVE_N"]), int(os.environ["WAVE_K"]), *{"serial": (1, 1), "openmp": (1, 20), "mpi": (20, 1),
                        "hybrid8": (20, 8), "hybrid2": (20, 2),
                        "gpu1": (1, 0), "gpu2": (2, 0)}[group])]


def run(group, bind, out, binaries, table):
    nodes = len(os.environ["LSB_MCPU_HOSTS"].split()) // 2
    hosts = ",".join(os.environ["LSB_MCPU_HOSTS"].split()[::2])
    pilot = os.environ.get("WAVE_PILOT") == "1"
    for n, steps, ranks, threads in plan(group):
        cpu = not group.startswith("gpu")
        mpi = group not in ("serial", "serial-grid", "openmp", "openmp-grid")
        solver = binaries / ("sm_60/wave_solver_mpi_cuda" if not cpu else
                             "cpu/wave_solver_opt" if group.startswith("openmp") else
                             "cpu/wave_solver_serial" if not mpi else
                             "cpu/wave_solver_mpi_pure" if threads == 1 else "cpu/wave_solver_mpi")
        sha = hashlib.sha256(solver.read_bytes()).hexdigest()
        print(f"binary={solver} sha256={sha}", flush=True)
        for label, length in (("1", 1.0), ("pi", math.pi)):
            if label not in os.environ.get("WAVE_LENGTHS", "1,pi").split(","):
                continue
            if (group, n, label, threads) in {("openmp-grid", 512, "1", q) for q in (1,10,20)}:
                if sha == os.environ.get("WAVE_REUSE_OMP_SHA"):
                    continue
            t = steps * 0.5 * length / (math.sqrt(3) * n)
            repeats = ((1, True),) if pilot else ((1, False), (2, False), (3, False), (4, True))
            for replicate, detailed in repeats:
                stem = out / f"{n}-{label}-{ranks}x{threads}-{replicate}"
                cmd = [str(solver)]
                if mpi:
                    mapping = (f"ppr:{ranks}:node" if not cpu else "ppr:1:core"
                               if ranks == 20 else f"ppr:{ranks//nodes}:node:PE={threads}")
                    prefix = ["mpirun", "--hostfile", os.environ["MPI_HOSTFILE"], "-np", str(ranks),
                              "--map-by", mapping, "--bind-to", "core", "--report-bindings"]
                    if cpu and ranks == 20:
                        prefix += [sys.executable, str(bind), str(threads)]
                    cmd = prefix + cmd
                cmd += ["--n", str(n), "--steps", str(steps), "--time", repr(t)]
                for axis in "xyz":
                    cmd += [f"--l{axis}", repr(length)]
                cmd += ["--threads", str(threads)] if cpu else ["--halo-transfer", "pinned",
                                                              "--dims", f"{ranks}x1x1"]
                if detailed:
                    cmd += ["--timings"]
                env = dict(os.environ, OMP_NUM_THREADS=str(threads or 1), OMP_DYNAMIC="FALSE",
                           OMP_PROC_BIND="close", OMP_PLACES="threads" if group in ("hybrid8", "hybrid2") else "cores",
                           OMP_DISPLAY_AFFINITY="TRUE")
                places = env["OMP_PLACES"]
                if group.startswith("openmp"):
                    left, right = processors()
                    cores = (left + right)[:threads]
                    places = ",".join("{" + ",".join(map(str, core)) + "}" for core in cores)
                    env["OMP_PLACES"] = places
                elif not mpi:
                    cpu_id = min(os.sched_getaffinity(0))
                    cmd = ["taskset", "-c", str(cpu_id), *cmd]
                    places = f"cpu={cpu_id}"
                env["OMP_AFFINITY_FORMAT"] = "wave-worker %P %n %A"
                print("cmd:", " ".join(cmd), flush=True)
                with open(f"{stem}.stdout", "x") as stdout, open(f"{stem}.stderr", "x") as stderr:
                    subprocess.run(cmd, check=True, stdout=stdout, stderr=stderr, env=env)
                lines = Path(f"{stem}.stdout").read_text().splitlines()
                fields = dict(line.split("=", 1) for line in lines if "=" in line and not line.startswith("timing_rank="))
                assert int(fields["n"]) == n and int(fields["time_steps"]) == steps
                assert math.isclose(float(fields["physical_final_time"]), t, rel_tol=1e-14)
                if cpu:
                    assert int(fields["openmp_threads"]) == threads
                if mpi:
                    assert int(fields["mpi_ranks"]) == ranks and fields["boundary_check"] == "passed"
                    rank_times = [dict(x.split("=", 1) for x in line.split()) for line in lines
                                  if line.startswith("timing_rank=")]
                    assert sorted(int(row["timing_rank"]) for row in rank_times) == list(range(ranks))
                    full = max(float(row["full_run_seconds"]) for row in rank_times)
                else:
                    full = float(fields["full_run_seconds"])
                if not cpu:
                    placement = [dict(x.split("=", 1) for x in line.split()) for line in lines if line.startswith("rank=")]
                    assert len({row["gpu_pci"] for row in placement}) == len(placement) == ranks
                    assert fields["halo_transfer"] == "pinned" or ranks == 1
                if mpi and cpu:
                    observed_hosts = fields["hosts"].split(",")
                    assert set(observed_hosts) == set(hosts.split(","))
                    assert all(observed_hosts.count(host) == ranks//nodes for host in set(observed_hosts))
                    assert "-fopenmp" in fields["build_flags"].split() if threads > 1 else "-fopenmp" not in fields["build_flags"].split()
                if group.startswith("openmp") and threads > 1:
                    text = Path(f"{stem}.stderr").read_text()
                    reported = set(re.findall(r"^wave-worker \d+ \d+ ([0-9,-]+)$", text, re.M))
                    observed = {tuple(int(cpu) for part in mask.split(",") for cpu in
                                      range(int(part.split("-")[0]), int(part.split("-")[-1])+1))
                                for mask in reported}
                    assert observed == set(map(tuple, cores)), (places, reported)
                solve = float(fields["solve_wall_seconds"])
                error = float(fields["max_absolute_error"])
                theta = 2 * math.asin(0.5 * math.sin(math.pi / (2 * n)))
                expected = abs(math.cos(steps * theta) - math.cos(math.pi * steps / (2 * n)))
                assert math.isfinite(full) and 0 < solve <= full and abs(error - expected) < 1e-12
                table.writerow([os.environ["LSB_JOBID"], group, n, length, steps, t, ranks, threads,
                                replicate, int(detailed), solve, full, error, solver.name, sha,
                                t/steps, hosts, fields.get("process_grid", "1x1x1"), places,
                                (ranks if group in ("hybrid8","hybrid2") else ranks*threads) if cpu else 0,
                                ",".join(r["gpu_pci"] for r in placement) if not cpu else ""])


if __name__ == "__main__":
    group, root = sys.argv[1:]
    root = Path(root).resolve()
    out = root / f"{group}.{os.environ['LSB_JOBID']}"
    out.mkdir()
    with (out / "measurements.csv").open("x", buffering=1, newline="") as stream:
        table = csv.writer(stream)
        table.writerow("job,mode,n,length,steps,final_time,ranks,threads,rep,detailed,solve_s,full_s,error,binary,sha256,tau,hosts,dims,placement,physical_cores,gpu_pci".split(","))
        run(group, Path(__file__).with_name("check-rank.py"), out, root / "builds", table)
