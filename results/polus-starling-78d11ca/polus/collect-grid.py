"""Cross-check terminal LSF output against the frozen binaries and raw stdout."""
import csv
import math
import os
from pathlib import Path
import re
import sys

sys.path.insert(0,"source/submission")
from polus_series import plan


def read(path, separator=","):
    with open(path, newline="") as stream:
        return list(csv.DictReader(stream,delimiter=separator))


def write(path, rows):
    if rows:
        names=list(dict.fromkeys(k for row in rows for k in row))
        with path.open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=names,lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def expected_cases(job, solver_hash):
    os.environ.update(WAVE_N=job["N"],WAVE_K=job["K"])
    rep_plan = [(1,1)] if job["phase"].startswith("pilot") else [(1,0),(2,0),(3,0),(4,1)]
    reused = job["mode"]=="openmp-grid" and solver_hash==os.environ.get("WAVE_REUSE_OMP_SHA")
    labels={"1":1.0,"pi":math.pi}
    return {(n,k,p,q,labels[l],rep,phase)
            for n,k,p,q in plan(job["mode"]) for l in job["lengths"].split(",")
            if not (reused and (n,l)==(512,"1") and q in (1,10,20))
            for rep,phase in rep_plan}


def collect(dest):
    checksums = {Path(file).name: digest for digest,file in
                 (line.split() for line in Path("SHA256SUMS").read_text().splitlines())}
    os.environ["WAVE_REUSE_OMP_SHA"] = next(r["sha256"] for r in read("old-openmp.csv") if r["variant"]=="final")
    records, phases, statuses = [], [], []
    for ledger in sorted(Path(".").glob("*.tsv")):
        for job in read(ledger,"\t"):
            group,jobid=job["mode"],job["job"]
            folder=Path(f"{group}.{jobid}")
            log=folder.with_suffix(f".{jobid}.out")
            terminal=log.read_text() if log.exists() else ""
            status=("DONE" if re.search(r"in cluster <[^>]+> Done\b",terminal) else
                    "EXIT" if re.search(r"in cluster <[^>]+> Exited\b",terminal) else "unconfirmed")
            statuses.append(dict(job,state=status))
            if status!="DONE":
                print(jobid,group,status, flush=True)
                continue
            rows=read(folder/"measurements.csv")
            assert rows and len({r["binary"] for r in rows})==1
            binary=rows[0]["binary"]
            assert binary==("wave_solver_mpi_cuda" if "gpu" in group else
                            "wave_solver_opt" if "openmp" in group else
                            "wave_solver_serial" if "serial" in group else
                            "wave_solver_mpi_pure" if group.startswith("mpi") else "wave_solver_mpi")
            digest=checksums[binary]
            keys={(int(r["n"]),int(r["steps"]),int(r["ranks"]),int(r["threads"]),float(r["length"]),
                   int(r["rep"]),int(r["detailed"])) for r in rows}
            expected=expected_cases(job,digest)
            assert len(keys)==len(rows) and keys==expected,(job,sorted(expected-keys),sorted(keys-expected))
            phase_dir=folder
            for row in rows:
                assert row["job"]==jobid and row["mode"]==group and row["sha256"]==digest
                n, steps, ranks, threads = (int(row[k]) for k in ("n","steps","ranks","threads"))
                length=float(row["length"])
                tau=0.5*length/(math.sqrt(3)*n)
                assert math.isclose(tau,float(row["tau"]),rel_tol=1e-14)
                assert 0< float(row["solve_s"]) <= float(row["full_s"]) < math.inf
                assert math.isfinite(float(row["error"]))
                expected_error=abs(math.cos(2*steps*math.asin(0.5*math.sin(math.pi/(2*n)))) -
                                   math.cos(steps*math.pi/(2*n)))
                assert abs(float(row["error"])-expected_error)<=1e-12
                l="1" if length==1 else "pi"
                stem=phase_dir/f"{n}-{l}-{ranks}x{threads}-{row['rep']}"
                assert Path(f"{stem}.stderr").exists()
                raw=Path(f"{stem}.stdout").read_text()
                if "serial" not in group and "openmp" not in group:
                    assert "boundary_check=passed" in raw
                fields=dict(line.split("=",1) for line in raw.splitlines()
                            if re.match(r"^[A-Za-z_][A-Za-z_0-9]*=",line) and " " not in line.split("=")[0])
                assert int(fields["n"])==n and int(fields["time_steps"])==steps
                assert math.isclose(float(fields["tau"]),tau,rel_tol=1e-14)
                assert float(fields["max_absolute_error"])==float(row["error"])
                assert float(fields["solve_wall_seconds"])==float(row["solve_s"])
                row.update(cluster="Polus",phase=job["phase"],state=status,exit_code=0,
                           compiler=fields["build_compiler"],flags=fields["build_flags"])
                if row["detailed"]=="1":
                    phases.append(dict(job=jobid,n=n,steps=steps,length=length,mode=group,ranks=ranks,
                                       threads=threads,**{k:v for k,v in fields.items() if k.endswith("_seconds")}))
                records.append(row)
            print(jobid,group,len(rows),"validated",flush=True)
    write(dest/"raw.csv",records)
    write(dest/"phases.csv",phases)
    write(dest/"jobs.csv",statuses)


if __name__=="__main__":
    collect(Path(sys.argv[1]))
