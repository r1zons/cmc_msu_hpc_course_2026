"""Allocate the physical cores per rank, validate diagnostics, and time the series."""
from collections import Counter
import csv
from datetime import datetime, timezone
import json
from math import isclose, isfinite
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

C4, C3 = "polus-c4-ib", "polus-c3-ib"
T = 0.011276372445109879
TAU = T / 20
ERROR = 4.4269017340781147e-9
SINGLE = ("1x1", "4x1", "8x1", "16x1", "20x1", "omp20")
PAIR = ("2x16", "2x20", "4x8", "4x10", "8x4", "8x5", "16x2", "10x4",
        "32x1", "20x2", "40x1")
DIMS = {1:"1x1x1", 2:"2x1x1", 4:"2x2x1", 8:"2x2x2", 10:"2x5x1", 16:"4x2x2",
        20:"2x5x2", 32:"4x4x2", 40:"4x5x2"}
FIELDS = ("job_id", "sequence", "stage", "round", "config", "nodes", "ranks", "threads", "cores",
          "dims", "hosts", "binary", "sha256", "started_utc", "finished_utc", "exit_status",
          "n", "length", "steps", "final_time", "tau", "solve_seconds", "full_seconds", "max_error",
          "valid", "reason", "stdout", "stderr")


def local_cores(local_ranks, threads):
    if local_ranks == 1:
        half = threads // 2
        return [{0: range(threads - half), 1: range(half)}] if half else [{0: range(1)}]
    if local_ranks == 5:
        assert threads == 4
        return [{0: range(4)}, {0: range(4, 8)}, {1: range(4)}, {1: range(4, 8)},
                {0: range(8, 10), 1: range(8, 10)}]
    assert local_ranks % 2 == 0
    return [{socket: range(i*threads, (i+1)*threads)}
            for socket in (0, 1) for i in range(local_ranks // 2)]


def short(host):
    return host.split(".")[0]


def stamp():
    return datetime.now(timezone.utc).isoformat()


def placements(output, errors, ranks, threads, hosts, out):
    bindings = sorted((json.loads(line[5:]) for line in output.splitlines()
                       if line.startswith("BIND ")), key=lambda row: row["rank"])
    assert [b["rank"] for b in bindings] == list(range(ranks)), bindings
    assert [b["host"] for b in bindings] == [h for h in hosts for _ in range(ranks//len(hosts))]
    affinity = set(re.findall(r"^WAVE_AFF (\d+) (\d+) ([0-9,-]+)$", errors, re.M))
    actual, expected = [], set()
    for b in bindings:
        for thread, (socket, core, cpus) in enumerate(b["cores"]):
            expected.add((str(b["rank"]), str(thread), str(cpus[0])))
            actual.append(dict(host=b["host"], rank=b["rank"], thread=thread, socket=socket,
                               core=core, cpus=[cpus[0]] if threads > 1 else cpus))
    assert len({(b["host"],b["socket"],b["core"]) for b in actual}) == ranks * threads
    assert len(actual) == ranks * threads
    if threads > 1:
        assert expected == affinity, (sorted(expected - affinity), sorted(affinity - expected))
    with out.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=("host", "rank", "thread", "socket", "core", "cpus"))
        writer.writeheader()
        writer.writerows(actual)


def main():
    job = os.environ["LSB_JOBID"]
    out = Path(f"job.{job}").resolve()
    pool, *only = sys.argv[1:]
    hosts = [C4] if pool == "single" else [C4, C3]
    env_hosts = os.environ["LSB_MCPU_HOSTS"].split()
    granted = {short(host): host for host in env_hosts[::2]}
    assert set(granted) == set(hosts) and env_hosts[1::2] == ["20"]*len(hosts), env_hosts
    assert int(os.environ["LSB_DJOB_NUMPROC"]) == 20 * len(hosts)
    hashes = dict(reversed(line.split()) for line in Path("binary.sha256").read_text().splitlines())
    configs = SINGLE if pool == "single" else PAIR
    if only:
        assert set(only) <= set(configs)
        configs = tuple(only)
    elif pool == "pair" and hashes["wave_solver_mpi_pure"] == Path(
            "pilot/binary.sha256").read_text().split()[0]:
        configs = tuple(c for c in configs if c != "32x1")
        print("Reusing the five 32x1 C4+C3 timed runs from job 1653095.", flush=True)

    paths = {}
    hostfile = out / "hosts"
    hostfile.write_text("".join(f"{granted[h]} slots=20 max_slots=20\n" for h in hosts))
    for config in configs:
        standalone = config == "omp20"
        ranks, threads = (1, 20) if standalone else tuple(map(int,config.split("x")))
        assert ranks % len(hosts) == 0
        local_ranks = ranks // len(hosts)
        placement = local_cores(local_ranks, threads)
        assert len(placement) == local_ranks
        slots = [(s,c) for rank in placement for s,indices in rank.items() for c in indices]
        assert len(set(slots)) == len(slots) == local_ranks * threads and max(c for _,c in slots) < 10
        patterns = ",".join("+".join(str(len(rank.get(s, ()))) for s in (0,1)) for rank in placement)
        rankfile = out / (config+".rankfile")
        def rank_line(r):
            segments = []
            for s, indices in placement[r%local_ranks].items():
                segments.append(f"{s}:{indices[0]}" + (f"-{indices[-1]}" if len(indices)>1 else ""))
            return f"rank {r}={granted[hosts[r//local_ranks]]} slot=" + ",".join(segments) + "\n"
        rankfile.write_text("".join(rank_line(r) for r in range(ranks)))
        paths[config] = (standalone, ranks, threads, patterns, rankfile)

    def launch(config, stage, round_id):
        standalone, ranks, threads, patterns, rankfile = paths[config]
        binary = ("wave_solver_opt" if standalone else
                  "wave_solver_mpi_pure" if threads == 1 else "wave_solver_mpi")
        solver = (Path("bin")/binary).resolve()
        name = f"{stage}-{round_id}-{config}"
        stdout, stderr = (out/(name+suffix) for suffix in (".stdout", ".stderr"))
        n = 16 if stage == "placement" else 512
        steps = 2 if stage in ("placement", "transport") else 20
        final_time = T if steps == 20 else steps*TAU
        command = []
        if not standalone:
            command = [os.environ["MPIEXEC"], "-np", str(ranks), "--nooversubscribe",
                       "--hostfile", str(hostfile), "--rankfile", str(rankfile), "--bind-to", "core",
                       "--mca", "pml", "ucx", "-x", "UCX_TLS", "-x", "UCX_NET_DEVICES"]
            if stage == "transport":
                command += ["--mca", "pml_base_verbose", "30", "-x", "UCX_LOG_LEVEL=info"]
        command += [sys.executable, str(Path("rank.py").resolve()), ",".join(hosts),
                    str(ranks), str(threads), patterns, stage, str(solver),
                    "--n", str(n), "--steps", str(steps), "--time", repr(final_time),
                    "--lx", "1", "--ly", "1", "--lz", "1", "--threads", str(threads)]
        dims = "" if standalone else DIMS[ranks]
        if dims:
            command += ["--dims", dims]
        if stage in ("placement", "transport"):
            command += ["--verify"]
        (out/(name+".command")).write_text(shlex.join(command)+"\n")
        launch.sequence += 1
        row = dict(job_id=job, sequence=launch.sequence, stage=stage, round=round_id, config=config,
                   nodes=len(hosts), ranks=ranks, threads=threads, cores=ranks*threads, dims=dims,
                   hosts=",".join(granted[h] for h in hosts), binary=binary, sha256=hashes[binary],
                   started_utc=stamp(), n=n, length=1, steps=steps, final_time=final_time,
                   stdout=stdout.name, stderr=stderr.name, valid=0)
        try:
            with stdout.open("x") as a, stderr.open("x") as b:
                row["exit_status"] = subprocess.run(command, stdout=a, stderr=b).returncode
            row["finished_utc"] = stamp()
            assert row["exit_status"] == 0, "solver launch failed"
            text, errors = stdout.read_text(), stderr.read_text()
            fields = dict(line.split("=", 1) for line in text.splitlines()
                          if re.match(r"^\w+=[^ ]", line))
            assert int(fields["n"]) == n and int(fields["node_count"]) == (n+1)**3
            assert int(fields["time_steps"]) == steps and int(fields["openmp_threads"]) == threads
            assert all(float(fields["l"+axis]) == 1 for axis in "xyz")
            assert isclose(float(fields["physical_final_time"]), final_time, rel_tol=1e-15)
            row["tau"] = float(fields["tau"])
            assert isclose(row["tau"], TAU, rel_tol=1e-15)
            if standalone:
                full = float(fields["full_run_seconds"])
            else:
                assert int(fields["mpi_ranks"]) == ranks and fields["process_grid"] == dims
                assert fields["boundary_check"] == "passed"
                assert [short(h) for h in fields["hosts"].split(",")] == [
                    h for h in hosts for _ in range(ranks // len(hosts))]
                times = [(int(r), float(t)) for r,t in re.findall(
                    r"^timing_rank=(\d+) full_run_seconds=(\S+)", text, re.M)]
                assert sorted(r for r,_ in times) == list(range(ranks))
                full = max(t for _,t in times)
                if stage in ("placement", "transport"):
                    assert fields["halo_check"] == "passed"
            solve, error = (float(fields[k]) for k in ("solve_wall_seconds", "max_absolute_error"))
            row.update(solve_seconds=solve, full_seconds=full, max_error=error)
            assert all(map(isfinite, (solve, full, error))) and 0 < solve < full
            if stage == "placement":
                placements(text, errors, ranks, threads, hosts, out/(config+".binding.csv"))
            elif stage == "transport":
                assert set(re.findall(r"^FABRIC (\S+) (\S+)", text, re.M)) == {
                    (h, "InfiniBand") for h in hosts}
                chosen = Counter(re.findall(
                    r"^\[(polus-c\d-ib)[^:]+:\d+\] select: component ucx selected$", errors, re.M))
                assert chosen == {h:ranks//len(hosts) for h in hosts}, chosen
            else:
                assert isclose(error, ERROR, abs_tol=1e-12, rel_tol=0), error
            row["valid"] = 1
        except (AssertionError, KeyError, ValueError, OSError) as exc:
            row["reason"] = str(exc) or f"{type(exc).__name__}: diagnostic or result mismatch"
        finally:
            with (out/"raw.csv").open("a") as stream:
                csv.DictWriter(stream, fieldnames=FIELDS).writerow(row)
            print(stamp(), name, row["valid"], row.get("reason", ""), flush=True)
        return bool(row["valid"])

    launch.sequence = 0
    with (out/"raw.csv").open("x") as stream:
        csv.DictWriter(stream, fieldnames=FIELDS).writeheader()
    eligible = [c for c in configs if launch(c, "placement", 0)]
    if pool == "pair":
        for pure in (False, True):
            group = [c for c in eligible if (paths[c][2] == 1) == pure]
            if group and not launch(group[0], "transport", 0):
                eligible = [c for c in eligible if c not in group]
    active = [c for c in eligible if launch(c, "warmup", 0)]
    counts = Counter()
    for index in range(8):
        if not active:
            break
        offset = index % len(active)
        for config in active[offset:] + active[:offset]:
            if counts[config] < 5 and launch(config, "timed", index+1):
                counts[config] += 1
        if all(counts[c] == 5 for c in active):
            break
    return 0 if all(counts[c] == 5 for c in configs) else 2


if __name__ == "__main__":
    sys.exit(main())
