"""Validate the current Starling campaign and rebuild its timing tables."""

import csv
import json
import math
import re
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

from rank import check_bindings

ACCOUNT_FIELDS = "JobID,JobIDRaw,State%32,ExitCode,NodeList,NNodes,AllocCPUS,Start,End"
PILOTS = {"2x10": (2, 10, 1, 128, 20), "3x10": (3, 10, 2, 128, 20),
          "2x1": (2, 1, 2, 8, 5)}
TIMING = re.compile(r"timing_rank=(\d+) full_run_seconds=(\S+) mpi_finalize_seconds=(\S+)")
CONFIGURATION = ("ranks", "threads", "dims", "nodes", "n", "length", "steps", "cfl")


def read(path, sep=","):
    with open(path, newline="") as stream:
        return list(csv.DictReader(stream, delimiter=sep))


def accounting(ids, destination=None):
    if not ids:
        return {}
    raw = subprocess.check_output(
        ["sacct", "-X", "-P", "-j", ",".join(sorted(set(ids))), "-o", ACCOUNT_FIELDS], text=True)
    if destination:
        with destination.open("x") as stream:
            stream.write(raw)
    rows = list(csv.DictReader(raw.splitlines(), delimiter="|"))
    account = {row["JobID"]: row for row in rows}
    require(len(account) == len(rows), "duplicate JobID in Slurm accounting")
    return account


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def layout(name):
    return read(Path(f"layouts/{name}.csv"))


def entries(submissions):
    for array in submissions:
        if array["status"] != "submitted":
            continue
        rows = layout(array["layout"])
        indices = array["task_ids"]
        indices = range(18) if indices == "0-17" else map(int, indices.split(","))
        for index in indices:
            yield f'{array["array_job_id"]}_{index}', rows[index]


def status(entry, nodes, cores):
    require((entry["State"], entry["ExitCode"]) == ("COMPLETED", "0:0"),
            f'{entry["JobID"]} {entry["State"]} {entry["ExitCode"]}')
    expected = "pg5" if nodes == 1 else "pg[5-6]"
    require(entry["NodeList"] == expected and int(entry["NNodes"]) == nodes
            and int(entry["AllocCPUS"]) >= cores, f"incorrect Slurm allocation: {entry}")


def solver_output(path):
    solver, timings = {}, {}
    for line in path.read_text().splitlines():
        if line.startswith("timing_rank="):
            match = TIMING.fullmatch(line)
            require(match is not None, f"malformed rank timing: {line}")
            rank, full, finalize = match.groups()
            require(int(rank) not in timings, f"duplicate rank timing: {line}")
            timings[int(rank)] = (float(full), float(finalize))
        else:
            key, value = line.split("=", 1)
            require(key not in solver, f"duplicate solver field: {key}")
            solver[key] = value
    return solver, timings


def file_with_suffix(prefix, suffix):
    return Path(f"{prefix}.{suffix}")


def verify_binary(prefix, binary, stderr):
    digest, path = file_with_suffix(prefix, "binary").read_text().strip().split()
    frozen = {path: sha for sha, path in (line.split() for line in Path("SHA256SUMS").read_text().splitlines())}
    require(path == binary and re.fullmatch(r"[a-f0-9]{64}", digest) and digest == frozen[binary],
            f"{prefix}: invalid binary name or hash")
    require(f"{digest}  {binary}" in stderr.read_text().splitlines(),
            f"{prefix}: hash absent from Slurm job log")
    return digest


def problem(row, solver):
    n, steps, threads = (int(row[key]) for key in ("n", "steps", "threads"))
    length, cfl = float(row["length"]), float(row["cfl"])
    for actual, expected in (("n", n), ("node_count", (n + 1)**3),
                             ("time_steps", steps), ("openmp_threads", threads)):
        require(solver[actual] == str(expected), f"incorrect solver field: {actual}")
    require(all(float(solver[f"l{axis}"]) == length for axis in "xyz"), "wrong domain lengths")
    final_time = steps * cfl * length / (math.sqrt(3) * n)
    require(math.isclose(float(solver["physical_final_time"]), final_time, rel_tol=1e-13)
            and math.isclose(float(solver["tau"]), final_time / steps, rel_tol=1e-13),
            "incorrect physical final time or tau")
    elapsed, error = (float(solver[key]) for key in ("solve_wall_seconds", "max_absolute_error"))
    expected = analytic_error(n, cfl, steps)
    require(math.isfinite(elapsed) and elapsed > 0, "invalid solve time")
    require(math.isfinite(error) and error >= 0 and abs(error - expected) <= 1e-12,
            f"incorrect analytical error: {error}, expected {expected}")
    return elapsed


def analytic_error(n, cfl, steps):
    theta = 2 * math.asin(cfl * math.sin(math.pi / (2 * n)))
    return abs(math.cos(steps * theta) - math.cos(steps * cfl * math.pi / n))


def verify_mpi(row, entry, prefix, stderr, pilot=False, *,
               build_dir="build", binding_check=check_bindings, physical_cores=None):
    ranks, threads, nodes = (int(row[key]) for key in ("ranks", "threads", "nodes"))
    status(entry, nodes, ranks * threads)
    require(file_with_suffix(prefix, "status").read_text().strip() == "exit_status=0",
            "launcher or placement check failed")
    binary = f"{build_dir}/wave_solver_mpi" + ("_pure" if threads == 1 else "")
    digest = verify_binary(prefix, binary, stderr)
    solver, timings = solver_output(file_with_suffix(prefix, "stdout"))
    elapsed = problem(row, solver)
    hosts = binding_check(prefix, ranks, threads, nodes)
    require(solver["hosts"].split(",") == hosts and solver["mpi_ranks"] == str(ranks)
            and solver["process_grid"] == row["dims"], "incorrect MPI placement or decomposition")
    require(solver["boundary_check"] == "passed", "boundary check failed")
    require(re.search(r"MPICH Version:\s+4\.3\.0\b", solver["mpi_library"]), "unexpected MPI library")
    require(("-fopenmp" in solver["build_flags"].split()) == (threads > 1),
            "solver build flags do not match selected mode")
    require(set(timings) == set(range(ranks)), "missing or unexpected per-rank timing")
    require(all(math.isfinite(full) and full > 0 and 0 <= finalize <= full
                for full, finalize in timings.values()), "invalid per-rank timing values")
    full_run = max(full for full, _ in timings.values())
    require(full_run >= elapsed, "full run shorter than solve time")
    require(timings[0] == (float(solver["full_run_seconds"]), float(solver["mpi_finalize_seconds"])),
            "inconsistent rank-zero timing")
    if pilot:
        steps = int(row["steps"])
        tolerance = 8 * sys.float_info.epsilon * (steps + 1)**2
        require(solver["halo_check"] == "passed" and 0 <= float(solver["discrete_max_error"]) <= tolerance,
                "pilot halo, discrete-mode or per-step check failed")
        for step in range(1, steps + 1):
            expected = analytic_error(int(row["n"]), float(row["cfl"]), step)
            error = float(solver[f"step_{step}_max_absolute_error"])
            require(error >= 0 and abs(error - expected) <= tolerance, f"invalid error at step {step}")
        verify_hardware(file_with_suffix(prefix, "hardware"), hosts)
    return {
        **row, "job_id": entry["JobIDRaw"], "array_task": entry["JobID"],
        "hosts": ",".join(dict.fromkeys(hosts)), "physical_cores": physical_cores or ranks * threads,
        "state": entry["State"], "exit_code": entry["ExitCode"],
        "start": entry["Start"], "end": entry["End"], "binary": binary, "binary_sha256": digest,
        "full_run_seconds": full_run,
        **{key: solver[key] for key in ("solve_wall_seconds", "max_absolute_error",
                                       "physical_final_time", "boundary_check", "build_compiler",
                                       "build_flags", "mpi_library")},
    }


def verify_hardware(path, hosts):
    by_task = defaultdict(list)
    for line in path.read_text().splitlines():
        task, _, content = line.partition(":")
        by_task[task.strip()].append(content.strip())
    for host in set(hosts):
        matching = [lines for lines in by_task.values() if host in lines]
        require(len(matching) == 1, f"missing hardware inventory for {host}")
        lines, = matching
        require(any("Xeon(R) Gold 6336Y" in line for line in lines), f"different CPU model on {host}")
        fields = dict(tuple(part.strip() for part in line.split(":", 1)) for line in lines if ":" in line)
        require(all(fields.get(key) == value for key, value in (
            ("Socket(s)", "2"), ("Core(s) per socket", "24"), ("Thread(s) per core", "2"))),
            f"different CPU topology on {host}")


def pilot_rows():
    records = read("fixed-preflight-submissions.tsv", "\t")
    require(len(records) == len(PILOTS) and {r["layout"] for r in records} == set(PILOTS)
            and len({r["job_id"] for r in records}) == len(PILOTS),
            "expected three distinct pilot jobs in the submission ledger")
    return records


def verify_pilots(account, records):
    result = []
    for record in records:
        name, job = record["layout"], record["job_id"]
        ranks, threads, nodes, n, steps = PILOTS[name]
        require(record["nodes"] == str(nodes), f"incorrect pilot allocation: {record}")
        row = dict(ranks=str(ranks), threads=str(threads), nodes=str(nodes), dims=f"{ranks}x1x1",
                   n=str(n), steps=str(steps), length="1", cfl="0.5")
        prefix = Path(f"logs/pilot.{job}")
        result.append(verify_mpi(row, account[job], prefix, file_with_suffix(prefix, "err"), pilot=True))
    return result


def validated_rows(account, submissions):
    valid, issues = {}, defaultdict(list)
    for task, row in entries(submissions):
        identifier = row["measurement_id"]
        try:
            entry = account[task]
            prefix = Path(f'logs/{identifier}.{entry["JobIDRaw"]}')
            data = verify_mpi(row, entry, prefix, Path(f"logs/{task}.err"))
        except (OSError, KeyError, ValueError) as error:
            issues[identifier].append(f"{task}: {error}")
            continue
        require(identifier not in valid, f"duplicate successful measurement for {identifier}")
        valid[identifier] = data
    return valid, issues


def group_by_configuration(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in CONFIGURATION)].append(row)
    require(len(groups) == 144 and all({row["repetition"] for row in group} == {"1", "2", "3"}
               and len(group) == 3 for group in groups.values()), "invalid campaign grid or repeat count")
    return groups


def serial_rows(account, job):
    entry = account[job]
    status(entry, 1, 1)
    result = []
    for n in (128, 256, 512):
        for length in ("1", "3.1415926535897931"):
            for rep in (1, 2, 3):
                prefix = Path(f"logs/serial-n{n}-l{length}-rep{rep}.{job}")
                binary = "build/wave_solver_serial"
                digest = verify_binary(prefix, binary, Path(f"logs/serial.{job}.err"))
                check_bindings(prefix, 1, 1, 1)
                row = dict(n=str(n), length=length, steps="20", cfl="0.5",
                           threads="1", repetition=rep)
                solver, timings = solver_output(file_with_suffix(prefix, "stdout"))
                elapsed = problem(row, solver)
                full = float(solver["full_run_seconds"])
                require(not timings and math.isfinite(full) and full >= elapsed
                        and "-fopenmp" not in solver["build_flags"].split(),
                        f"invalid serial build or timing: {prefix}")
                result.append({**row, "job_id": job, "hosts": "pg5", "binary": binary,
                               "binary_sha256": digest, "solve_wall_seconds": elapsed,
                               "full_run_seconds": full,
                               **{key: solver[key] for key in ("physical_final_time",
                                                               "max_absolute_error", "build_compiler",
                                                               "build_flags")}})
    return result


def comparison(historical, current, serial):
    old_groups = group_by_configuration(historical)
    new_groups = group_by_configuration(current)
    require(old_groups.keys() == new_groups.keys(), "historical and current configurations differ")
    base = {(row["n"], row["length"]): [float(r["solve_wall_seconds"]) for r in group]
            for group in new_groups.values() for row in group[:1] if row["ranks"] == row["threads"] == "1"}
    serial_groups = defaultdict(list)
    for row in serial:
        serial_groups[row["n"], row["length"]].append(row["solve_wall_seconds"])
    for config, group in new_groups.items():
        row = group[0]
        old = old_groups[config]
        require({r["hosts"] for r in group + old} == {row["hosts"]}, f"different placement: {config}")
        require(all(math.isclose(float(r["physical_final_time"]), float(row["physical_final_time"]),
                                 rel_tol=1e-13) for r in group + old), f"different final time: {config}")
        old_median = statistics.median(float(r["solve_wall_seconds"]) for r in old)
        values = [float(r["solve_wall_seconds"]) for r in group]
        median = statistics.median(values)
        serial_values = serial_groups[row["n"], row["length"]]
        serial_median = statistics.median(serial_values) if serial_values else None
        speedup = statistics.median(base[row["n"], row["length"]]) / median
        yield {
            **dict(zip(CONFIGURATION, config)), "hosts": row["hosts"],
            "binary": row["binary"], "historical_median_s": old_median, "median_s": median,
            "min_s": min(values), "max_s": max(values),
            "change_pct": (median / old_median - 1) * 100,
            "median_full_run_s": statistics.median(r["full_run_seconds"] for r in group),
            "speedup_starling_1x1": speedup, "efficiency_starling_1x1": speedup / row["physical_cores"],
            "serial_median_s": serial_median,
            "speedup_serial": serial_median / median if serial_median else None,
            "efficiency_serial": serial_median / median / row["physical_cores"] if serial_median else None,
        }


def write_table(path, rows):
    if rows:
        with path.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def collect(output):
    output.mkdir()
    manifest = read("manifest.csv")
    require(len(manifest) == len({row["measurement_id"] for row in manifest}) == 432,
            "campaign manifest must have 432 unique rows")
    group_by_configuration(manifest)
    submissions = read("submissions.csv") if Path("submissions.csv").exists() else []
    pilots = pilot_rows()
    serial_job = Path("serial-job-id.txt")
    serial_id = serial_job.read_text().strip() if serial_job.exists() else None
    ids = [row["job_id"] for row in pilots]
    ids += [row["array_job_id"] for row in submissions if row["status"] == "submitted"]
    if serial_job.exists():
        require(serial_id.isdigit(), "unconfirmed serial submission; reconcile it against Slurm")
        ids.append(serial_id)
    account = accounting(ids, output / "accounting.psv")
    write_table(output / "pilots.csv", verify_pilots(account, pilots))
    valid, issues = validated_rows(account, submissions)
    rows = []
    for planned in manifest:
        identifier = planned["measurement_id"]
        if identifier in valid:
            row = valid.pop(identifier)
            require(all(row[key] == value for key, value in planned.items()),
                    f"layout differs from manifest: {identifier}")
            rows.append(row)
        else:
            issues[identifier].append("no validated measurement")
    require(not valid, "measurements outside the manifest")
    write_table(output / "measurements.csv", rows)
    (output / "issues.json").write_text(json.dumps(issues, indent=2) + "\n")
    print(f"valid={len(rows)} expected=432")
    serial = serial_rows(account, serial_id) if serial_id and account.get(serial_id, {}).get("State") == "COMPLETED" else []
    write_table(output / "serial.csv", serial)
    print(f"serial_valid={len(serial)} expected=18")
    if len(rows) != 432:
        raise SystemExit("campaign incomplete; see issues.json")
    require(Counter(row["hosts"] for row in rows) == {"pg5": 306, "pg5,pg6": 126},
            "incorrect one-/two-node totals")
    compared = list(comparison(read("historical-starling.csv"), rows, serial))
    write_table(output / "medians-all.csv", compared)
    write_table(output / "medians-pure-mpi.csv",
                [r for r in compared if r["threads"] == "1" and r["ranks"] in {"1", "4", "8", "16", "32"}])
    write_table(output / "medians-hybrid.csv",
                [r for r in compared if r["threads"] == "4" and r["ranks"] in {"1", "2", "4", "8"}])


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
