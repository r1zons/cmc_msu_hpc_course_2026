import csv
import json
import math
from pathlib import Path
import re
import sys

from collect import (accounting, check_bindings, problem, read, require, solver_output, status,
                     verify_binary, verify_mpi)

def placement(prefix, ranks, threads, nodes):
    hosts = check_bindings(prefix, ranks, threads, nodes)
    masks = []
    for rank in range(ranks):
        target = json.loads(Path(f"{prefix}.rank{rank}.json").read_text())
        if threads > 1:
            raw = Path(f"{prefix}.rank{rank}.err").read_text()
            observed = set((int(thread), int(cpu))
                           for thread, cpu in re.findall(r"^wave-worker (\d+) (\d+)$", raw, re.M))
            require(observed == set(enumerate(target["cpus"])),
                    f"Worker masks differ for rank {rank}: {observed}, expected {target['cpus']}")
        masks.append(target)
    return hosts, masks


def serial(row, entry, prefix, stderr):
    status(entry, 1, 1)
    digest = verify_binary(prefix, "build/wave_solver_serial", stderr)
    solver, timings = solver_output(Path(f"{prefix}.stdout"))
    elapsed = problem(row, solver)
    require(not timings and "-fopenmp" not in solver["build_flags"].split(), str(prefix))
    full = float(solver["full_run_seconds"])
    require(math.isfinite(full) and full >= elapsed, str(prefix))
    return dict(row, job_id=entry["JobIDRaw"], hosts="pg5", physical_cores=1,
                state=entry["State"], exit_code=entry["ExitCode"], binary="build/wave_solver_serial",
                binary_sha256=digest, full_run_seconds=full,
                **{k: solver[k] for k in ("physical_final_time", "solve_wall_seconds",
                                           "max_absolute_error","build_compiler","build_flags")})


def write(path, rows):
    if rows:
        columns = list(dict.fromkeys(k for row in rows for k in row))
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def run(phase, destination):
    destination.mkdir(exist_ok=True)
    jobs = read(f"{phase}.tsv","\t")
    account = accounting([row["job"] for row in jobs], destination/"accounting.psv")
    rows, phases, failed = [], [], []
    for item in jobs:
        job=item["job"]
        stderr=Path(f"logs/grid.{job}.err")
        for row in read(item["manifest"]):
            node, ranks, threads = (int(row[k]) for k in ("nodes","ranks","threads"))
            prefix=Path(f"logs/{row['measurement_id']}.{job}")
            try:
                entry=account[job]
                hosts, masks=placement(prefix,ranks,threads,node)
                if ranks != 1:
                    result=verify_mpi(row,entry,prefix,stderr,
                                      binding_check=lambda *_: hosts)
                else:
                    require(Path(f"{prefix}.status").read_text().strip()=="exit_status=0", str(prefix))
                    result=serial(row,entry,prefix,stderr)
                result.update(cluster="Starling", phase=item["phase"], tau=float(result["physical_final_time"])/int(row["steps"]),
                              placement=json.dumps(masks,separators=(",",":")))
                if row["detailed"] == "1":
                    fields,_=solver_output(Path(f"{prefix}.stdout"))
                    phases.append(dict(measurement_id=row["measurement_id"], job_id=job,
                                       **{k:v for k,v in fields.items() if k.endswith("_seconds")}))
                rows.append(result)
            except (KeyError, OSError, ValueError) as error:
                failed.append(dict(job=job, measurement_id=row["measurement_id"],
                                   state=account.get(job,{}).get("State","unaccounted"), problem=str(error)))
    write(destination/"raw.csv",rows)
    write(destination/"phases.csv",phases)
    write(destination/"failed.csv",failed)
    print(f"{phase} validated={len(rows)} failed={len(failed)}",flush=True)


if __name__=="__main__":
    run(sys.argv[1],Path(sys.argv[2]))
