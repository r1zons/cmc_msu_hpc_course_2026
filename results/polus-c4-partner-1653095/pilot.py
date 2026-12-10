"""Run placement and transport checks, then launch both pairs sequentially."""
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

BASE = Path.cwd()
JOB = os.environ["LSB_JOBID"]
OUT = BASE / ("job." + JOB)
C4 = "polus-c4-ib"
PAIRS = {"A": "polus-c2-ib", "B": "polus-c3-ib"}
T = 0.011276372445109879
TAU = 0.000563818622255494
REFERENCE = 4.4269017340781147e-9
RANKS = 32


def short(host):
    return host.split(".")[0]


def stamp():
    return datetime.now(timezone.utc).isoformat()


allocation = os.environ["LSB_MCPU_HOSTS"].split()
nodes = {short(host): host for host in allocation[::2]}
assert len(allocation) == 6 and set(nodes) == {C4, *PAIRS.values()}, allocation
assert allocation[1::2] == ["16"] * 3 and os.environ["LSB_DJOB_NUMPROC"] == "48"

for pair, partner in PAIRS.items():
    hosts = [nodes[C4], nodes[partner]]
    (OUT / (pair + ".hosts")).write_text(
        "".join(host + " slots=16 max_slots=16\n" for host in hosts))
    (OUT / (pair + ".rankfile")).write_text("".join(
        "rank {}={} slot={}:{}\n".format(rank, hosts[rank // 16], rank // 8 % 2, rank % 8)
        for rank in range(RANKS)))

FIELDS = ("job_id", "sequence", "stage", "round", "pair", "hosts", "started_utc",
          "finished_utc", "exit_status", "solve_seconds", "full_seconds", "max_error",
          "valid", "reason", "stdout", "stderr")


def run(pair, stage, round_id=0):
    partner = PAIRS[pair]
    stage_name = "{}-{}-{}".format(stage, round_id, pair)
    stdout_file = OUT / (stage_name + ".stdout")
    stderr_file = OUT / (stage_name + ".stderr")
    command = [os.environ["MPIEXEC"], "-np", str(RANKS), "--nooversubscribe",
               "--hostfile", str(OUT / (pair + ".hosts")),
               "--rankfile", str(OUT / (pair + ".rankfile")), "--bind-to", "core",
               "--mca", "pml", "ucx", "-x", "UCX_TLS", "-x", "UCX_NET_DEVICES"]
    n, steps, final_time = 512, 20, repr(T)
    if stage == "placement":
        n, steps, final_time = 16, 2, repr(2 * TAU)
    if stage == "transport":
        steps, final_time = 2, repr(2 * TAU)
        command += ["--mca", "pml_base_verbose", "30", "-x", "UCX_LOG_LEVEL=info"]
    command += [sys.executable, str(BASE / "rank.py"), partner, stage,
                str(BASE / "bin/wave_solver_mpi_pure"),
                "--n", str(n), "--steps", str(steps), "--time", final_time,
                "--lx", "1", "--ly", "1", "--lz", "1", "--threads", "1",
                "--dims", "4x4x2"]
    if stage in ("placement", "transport"):
        command += ["--verify"]
    (OUT / (stage_name + ".command")).write_text(
        " ".join(shlex.quote(part) for part in command) + "\n")

    row = dict(job_id=JOB, sequence=run.sequence, stage=stage, round=round_id, pair=pair,
               hosts=nodes[C4] + "," + nodes[partner], started_utc=stamp(),
               stdout=stdout_file.name, stderr=stderr_file.name, valid=0)
    run.sequence += 1
    try:
        with stdout_file.open("w") as out, stderr_file.open("w") as err:
            row["exit_status"] = subprocess.run(command, stdout=out, stderr=err).returncode
        row["finished_utc"] = stamp()
        assert row["exit_status"] == 0, "mpirun failed"
        output = stdout_file.read_text()
        entries = dict(line.split("=", 1) for line in output.splitlines()
                       if re.match(r"^\w+=[^ ]", line))
        expected = {"n": str(n), "node_count": str((n + 1)**3), "time_steps": str(steps),
                    "lx": "1", "ly": "1", "lz": "1", "process_grid": "4x4x2",
                    "mpi_ranks": str(RANKS), "openmp_threads": "1", "boundary_check": "passed"}
        assert all(entries[key] == value for key, value in expected.items()), expected
        assert isclose(float(entries["physical_final_time"]), float(final_time), rel_tol=1e-15)
        assert isclose(float(entries["tau"]), TAU, rel_tol=1e-15)
        assert [short(host) for host in entries["hosts"].split(",")] == [C4]*16 + [partner]*16
        rank_times = [(int(r), float(t)) for r, t in re.findall(
            r"^timing_rank=(\d+) full_run_seconds=(\S+)", output, re.M)]
        assert sorted(r for r, _ in rank_times) == list(range(RANKS)), rank_times
        solve = float(entries["solve_wall_seconds"])
        full = max(t for _, t in rank_times)
        error = float(entries["max_absolute_error"])
        row.update(solve_seconds=solve, full_seconds=full, max_error=error)
        assert all(isfinite(x) for x in (solve, full, error)) and 0 < solve < full
        if stage in ("placement", "transport"):
            assert entries["halo_check"] == "passed"
        else:
            assert isclose(error, REFERENCE, abs_tol=1e-12, rel_tol=0), error
        if stage == "placement":
            binding = sorted((json.loads(line[5:]) for line in output.splitlines()
                              if line.startswith("BIND ")), key=lambda record: record["rank"])
            assert [record["rank"] for record in binding] == list(range(RANKS))
            assert len({(b["host"], b["socket"], b["core"]) for b in binding}) == RANKS
            counts = Counter((b["host"], b["socket"]) for b in binding)
            assert len(counts) == 4 and set(counts.values()) == {8}, counts
            sockets = [[b["socket"] for b in binding[i:i+8]] for i in range(0, RANKS, 8)]
            assert all(len(set(group)) == 1 for group in sockets), sockets
            with (OUT / (pair + ".binding.csv")).open("w") as file:
                writer = csv.DictWriter(file, fieldnames=("host", "rank", "socket", "core", "cpus"))
                writer.writeheader()
                writer.writerows(binding)
        if stage == "transport":
            fabric = re.findall(r"^FABRIC (\S+) (\S+)", output, re.M)
            assert sorted(fabric) == sorted([(C4, "InfiniBand"), (partner, "InfiniBand")]), fabric
        row["valid"] = 1
    except Exception as exc:
        row["reason"] = str(exc) or "{}: output validation failed".format(type(exc).__name__)
        raise
    finally:
        with (OUT / "raw.csv").open("a") as file:
            csv.DictWriter(file, fieldnames=FIELDS).writerow(row)
        print(stamp(), stage_name, "status", row.get("exit_status"), "valid", row["valid"],
              row.get("reason", ""), flush=True)


run.sequence = 1
with (OUT / "raw.csv").open("x") as file:
    csv.DictWriter(file, fieldnames=FIELDS).writeheader()
for phase in ("placement", "transport", "warmup"):
    for pair in PAIRS:
        run(pair, phase)
for round_id, order in enumerate(("AB", "BA", "AB", "BA", "AB"), 1):
    for pair in order:
        run(pair, "timed", round_id)
