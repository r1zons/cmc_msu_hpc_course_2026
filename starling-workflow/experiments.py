"""Paired compiler-flag measurements and two-node scaling on Starling."""
import csv
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

from collect import accounting, read, require, verify_hardware, verify_mpi, write_table

LAYOUTS = {
    # Ranks, threads per rank, nodes, decomposition.
    "one-pure": (1, 1, 1, "1x1x1"),
    "one-hybrid": (4, 4, 1, "2x2x1"),
    "pure-16": (16, 1, 2, "4x2x2"),
    "pure-32": (32, 1, 2, "4x4x2"),
    "pure-48": (48, 1, 2, "4x4x3"),
    "pure-64": (64, 1, 2, "4x4x4"),
    "hybrid-16": (4, 4, 2, "2x2x1"),
    "hybrid-32": (8, 4, 2, "2x2x2"),
    "hybrid-48": (12, 4, 2, "3x2x2"),
    "hybrid-64": (16, 4, 2, "4x2x2"),
    "hybrid-64-wide": (4, 16, 2, "2x2x1"),
    "one-smt64": (1, 64, 1, "1x1x1"),
}
GRIDS = (128, 512)
REPETITIONS = 5
NESTED_SLURM_ENV = ("SLURM_CPUS_PER_TASK", "SLURM_TRES_PER_TASK",
                    "SLURM_THREADS_PER_CORE", "SLURM_HINT")


def cases():
    for rep in range(1, REPETITIONS + 1):
        for n in GRIDS if rep % 2 else reversed(GRIDS):
            for opt in ("O2", "O3") if (rep + n // 128) % 2 else ("O3", "O2"):
                yield rep, n, opt


def prefix_for(name, job, rep, n, opt):
    return Path(f"logs/{name}.{job}.n{n}.rep{rep}.{opt}")


def run(name):
    ranks, threads, nodes, dims = LAYOUTS[name]
    job = os.environ["SLURM_JOB_ID"]
    expected_hosts = ["pg5", "pg6"][:nodes]
    nodes_list = subprocess.check_output(
        ["scontrol", "show", "hostnames", os.environ["SLURM_JOB_NODELIST"]], text=True)
    require(nodes_list.splitlines() == expected_hosts, f"wrong hosts for {name}: {nodes_list}")
    require((nodes, ranks, threads) == tuple(int(os.environ[key]) for key in
            ("SLURM_JOB_NUM_NODES", "SLURM_NTASKS", "SLURM_CPUS_PER_TASK")),
            f"unexpected allocation for {name}")
    per_node = ranks // nodes
    env = {key: value for key, value in os.environ.items() if key not in NESTED_SLURM_ENV}
    env.update(OMP_NUM_THREADS=str(threads), OMP_DYNAMIC="FALSE", OMP_DISPLAY_AFFINITY="TRUE",
               OMP_PLACES="threads" if threads == 64 else "cores",
               OMP_PROC_BIND="spread" if threads == 64 else "close",
               STARLING_RANKS_PER_NODE=str(per_node), STARLING_SMT64=str(int(threads == 64)))
    hardware = Path(f"logs/{name}.{job}.hardware")
    with hardware.open("x") as stream:
        subprocess.run(["srun", "--mpi=none", "-N", str(nodes), "-n", str(nodes),
                        "--ntasks-per-node=1", "-l", "bash", "-c", "hostname -s; lscpu"],
                       check=True, stdout=stream, env=env)
    verify_hardware(hardware, expected_hosts)
    launch = ["srun", "--mpi=pmi2", f"--ntasks={ranks}", f"--ntasks-per-node={per_node}",
              "--distribution=block:block", "--cpu-bind=verbose,none", "--kill-on-bad-exit=1"]
    frozen = Path("SHA256SUMS").read_text().splitlines()
    for rep, n, opt in cases():
        prefix = prefix_for(name, job, rep, n, opt)
        binary = f"build/{opt}/wave_solver_mpi" + ("_pure" if threads == 1 else "")
        checksum = subprocess.check_output(["sha256sum", binary], text=True)
        require(checksum.strip() in frozen, f"unexpected binary hash: {checksum}")
        with open(f"{prefix}.binary", "x") as stream:
            stream.write(checksum)
        cmd = launch + [sys.executable, "rank.py", str(prefix), binary, "--n", str(n),
                        "--lx", "1", "--ly", "1", "--lz", "1", "--steps", "20", "--cfl", "0.5",
                        "--threads", str(threads), "--dims", dims]
        with open(f"{prefix}.stdout", "x") as out, open(f"{prefix}.stderr", "x") as err:
            err.write(checksum)
            err.flush()
            result = subprocess.run(cmd, stdout=out, stderr=err, env=env)
        with open(f"{prefix}.status", "x") as stream:
            stream.write(f"exit_status={result.returncode}\n")
        result.check_returncode()


def check_smt(prefix, ranks, threads, nodes):
    require((ranks, threads, nodes) == (1, 64, 1), "SMT64 needs one 64-thread rank on pg5")
    binding = json.loads(Path(f"{prefix}.rank0.json").read_text())
    require((binding["host"], binding["local_rank"]) == ("pg5", 0), "incorrect SMT rank placement")
    cores = [tuple(core) for core in binding["cores"]]
    require(len(cores) == len(set(cores)) == 48 and len(binding["siblings"]) == 48,
            "wrong SMT physical-core count")
    for package in (0, 1):
        siblings = [len(cpus) for core, cpus in zip(cores, binding["siblings"]) if core[0] == package]
        require(sorted(siblings) == [1] * 16 + [2] * 8, f"wrong SMT count on socket {package}")
    cpus = [cpu for siblings in binding["siblings"] for cpu in siblings]
    require(len(set(cpus)) == 64 and cpus == binding["cpus"], "incorrect SMT CPU mask")
    affinities = re.findall(r"^level 1 thread \S+ affinity (\d+)$",
                            Path(f"{prefix}.stderr").read_text(), re.MULTILINE)
    require(set(map(int, affinities)) == set(cpus), "OpenMP threads did not cover the expected SMT CPU mask")
    return ["pg5"]


def submit():
    # Keep a partial ledger if submission stops. Continue only after checking Slurm.
    with open("experiment-submissions.csv", "x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("layout", "job_id"))
        for name, (ranks, threads, nodes, _) in LAYOUTS.items():
            hosts = "pg5" if nodes == 1 else "pg5,pg6"
            cmd = ["sbatch", "--parsable", "--partition=high", "--exclusive", "--mem=12G",
                   "--time=00:10:00", f"--nodes={nodes}", f"--nodelist={hosts}",
                   f"--ntasks={ranks}", f"--ntasks-per-node={ranks // nodes}", f"--cpus-per-task={threads}",
                   "--hint=multithread" if threads == 64 else "--hint=nomultithread",
                   "--distribution=block:block", f"--job-name=wave-{name}",
                   "--output=logs/experiment.%j.out", "--error=logs/experiment.%j.err",
                   "experiment-job.sh", name]
            result = subprocess.check_output(cmd, text=True).strip().split(";")[0]
            require(result.isdigit(), f"uncertain submission for {name}: {result}")
            writer.writerow((name, result))
            stream.flush()
            print(name, result, flush=True)


def summarize(rows, n, name):
    ranks, threads, nodes, dims = LAYOUTS[name]
    result = dict(layout=name, n=n, length=1, steps=20, cfl=0.5, ranks=ranks, threads=threads,
                  logical_cpus=ranks * threads, physical_cores=48 if threads == 64 else ranks * threads,
                  nodes=nodes, dims=dims, repeats=REPETITIONS)
    by_opt = {opt: [row for row in rows if row["optimization"] == opt] for opt in ("O2", "O3")}
    require(all(len(group) == REPETITIONS for group in by_opt.values()), f"missing repeats for {name} N={n}")
    for kind, field in (("solve", "solve_wall_seconds"), ("full", "full_run_seconds")):
        o2, o3 = ([float(row[field]) for row in group] for group in by_opt.values())
        for opt, times in (("O2", o2), ("O3", o3)):
            result.update({f"{kind}_{opt}_median_s": statistics.median(times),
                           f"{kind}_{opt}_min_s": min(times), f"{kind}_{opt}_max_s": max(times)})
        result[f"{kind}_change_pct"] = (statistics.median(o3) / statistics.median(o2) - 1) * 100
        result[f"{kind}_paired_O3_wins"] = sum(b < a for a, b in zip(o2, o3))
    return result


def collect(output):
    output.mkdir()
    submissions = read("experiment-submissions.csv")
    require(len(submissions) == len({row["layout"] for row in submissions})
            == len({row["job_id"] for row in submissions}), "duplicate experiment submissions")
    account = accounting([row["job_id"] for row in submissions], output / "accounting.psv")
    results, summaries, issues = [], [], {}
    for submit_row in submissions:
        name, job = submit_row["layout"], submit_row["job_id"]
        ranks, threads, nodes, dims = LAYOUTS[name]
        series = {n: [] for n in GRIDS}
        for rep, n, opt in cases():
            row = dict(layout=name, ranks=str(ranks), threads=str(threads), nodes=str(nodes), dims=dims,
                       n=str(n), length="1", steps="20", cfl="0.5", repetition=str(rep),
                       optimization=opt, logical_cpus=ranks*threads)
            prefix = prefix_for(name, job, rep, n, opt)
            kwargs = {"binding_check": check_smt, "physical_cores": 48} if threads == 64 else {}
            try:
                data = verify_mpi(row, account[job], prefix, Path(f"{prefix}.stderr"),
                                  build_dir=f"build/{opt}", **kwargs)
                flags = data["build_flags"].split()
                require([flag for flag in flags if flag.startswith("-O")] == [f"-{opt}"],
                        "unexpected active optimization flags")
            except (OSError, KeyError, ValueError) as error:
                issues[str(prefix)] = str(error)
                continue
            series[n].append(data)
            results.append(data)
        for n, rows in series.items():
            if len(rows) == 2 * REPETITIONS:
                summaries.append(summarize(rows, n, name))
    write_table(output / "measurements.csv", results)
    write_table(output / "medians.csv", summaries)
    (output / "issues.json").write_text(json.dumps(issues, indent=2) + "\n")
    expected = len(LAYOUTS) * len(GRIDS) * 2 * REPETITIONS
    print(f"valid={len(results)} expected={expected}", flush=True)
    require(len(results) == expected, "experiments incomplete")


if __name__ == "__main__":
    action, *args = sys.argv[1:]
    if action == "run":
        run(*args)
    elif action == "submit":
        submit()
    elif action == "collect":
        collect(Path(*args))
    else:
        raise SystemExit("experiments.py run LAYOUT | submit | collect OUTPUT_DIR")
