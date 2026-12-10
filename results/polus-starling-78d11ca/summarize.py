"""Summarize complete ordinary repeats using the same cluster's serial timer."""
from collections import defaultdict
import csv
import math
from pathlib import Path
from statistics import median, mean, stdev
import sys

ROOT=Path(__file__).parent

def read(path):
    if not path.exists():
        return []
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(path,rows):
    if rows:
        with path.open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def starling(path):
    for row in read(path):
        ranks,threads=int(row["ranks"]),int(row["threads"])
        mode="serial" if ranks==1 else f"{ranks}x{threads}"
        yield dict(cluster="Starling",phase=row["phase"],job=row["job_id"],mode=mode,n=row["n"],
                   length=float(row["length"]),steps=row["steps"],tau=row["tau"],ranks=ranks,
                   threads=threads,physical_cores=row["physical_cores"],dims=row["dims"],hosts=row["hosts"],
                   placement="socket-alternating, one CPU per core",binary=row["binary"],sha256=row["binary_sha256"],
                   rep=row["repetition"],detailed=row["detailed"],solve_s=row["solve_wall_seconds"],
                   full_s=row["full_run_seconds"],error=row["max_absolute_error"],state=row["state"])


def polus(path):
    for row in read(path):
        phase=row["phase"]
        if phase.startswith("pilot"):
            continue
        if phase=="standard-retry":
            phase="standard"
        mode=row["mode"]
        if mode in ("mpi-grid","mpi-32","mpi"):
            mode="MPI"
        elif mode in ("hybrid-grid","hybrid-8x4","hybrid8","hybrid2"):
            mode="hybrid"
        elif mode.startswith("serial"):
            mode="serial"
        elif mode.startswith("openmp"):
            mode="OpenMP"
        yield dict(cluster="Polus",phase=phase,job=row["job"],mode=mode,n=row["n"],length=float(row["length"]),
                   steps=row["steps"],tau=row["tau"],ranks=int(row["ranks"]),threads=int(row["threads"]),
                   physical_cores=row["physical_cores"],dims=row["dims"],hosts=row["hosts"],
                   placement=row["placement"],binary=row["binary"],sha256=row["sha256"],rep=row["rep"],
                   detailed=row["detailed"],solve_s=row["solve_s"],full_s=row["full_s"],error=row["error"],
                   state=row["state"])


def group(rows, keys):
    groups=defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return groups


def summarize(rows):
    normal=[r for r in rows if r["detailed"]=="0"]
    keys="cluster phase mode n length steps ranks threads physical_cores dims hosts placement binary sha256".split()
    by_config=group(normal,keys)
    bases={}
    output=[]
    for config, runs in by_config.items():
        fields=dict(zip(keys,config))
        numeric=[float(r["tau"]) for r in runs]
        assert math.isclose(min(numeric),max(numeric),rel_tol=1e-13)
        assert len({(r["job"],r["rep"]) for r in runs})==len(runs)
        assert len(runs)>=3,(fields,len(runs))
        item=dict(fields,tau=numeric[0],job_ids=" ".join(sorted({r["job"] for r in runs})),repeats=len(runs),
                  error_max=max(float(r["error"]) for r in runs))
        for timer in ("solve","full"):
            vals=[float(r[timer+"_s"]) for r in runs]
            item.update({timer+"_median_s":median(vals),timer+"_cv_pct":100*stdev(vals)/mean(vals),
                         timer+"_min_s":min(vals),timer+"_max_s":max(vals)})
        if item["mode"]=="serial":
            bases[item["cluster"],item["n"],item["length"],item["steps"]]=item
        output.append(item)
    for item in output:
        key=tuple(item[k] for k in ("cluster","n","length","steps"))
        base=bases.get(key)
        item.update(serial_job_ids="", serial_host="", speedup_solve="", speedup_full="")
        if base:
            assert math.isclose(item["tau"],base["tau"],rel_tol=1e-13)
            original=by_config[tuple(item[k] for k in keys)]
            assert all(abs(float(r["error"])-base["error_max"])<=1e-12 for r in original)
            item.update(serial_job_ids=base["job_ids"],serial_host=base["hosts"],
                        speedup_solve=base["solve_median_s"]/item["solve_median_s"],
                        speedup_full=base["full_median_s"]/item["full_median_s"])
    return sorted(output,key=lambda r:(r["cluster"],int(r["n"]),r["length"],r["mode"],r["ranks"],r["threads"]))


if __name__=="__main__":
    rows=list(polus(ROOT/"collected/polus/raw.csv"))
    rows+=read(ROOT/"collected/polus/reused-openmp.csv")
    starling_path = ROOT/"collected/starling"
    paths = sorted(starling_path.glob("checked-*/raw.csv"))
    if not (starling_path/"checked-large/raw.csv").exists():
        paths.append(starling_path/"provisional-large/raw.csv")
    for path in paths:
        rows.extend(starling(path))
    for row in rows:
        row.update(n=int(row["n"]),length=float(row["length"]),steps=int(row["steps"]),
                   ranks=int(row["ranks"]),threads=int(row["threads"]),physical_cores=int(row["physical_cores"]))
    write(ROOT/"raw.csv",rows)
    summary=summarize(rows)
    write(ROOT/"medians.csv",summary)
    winners=[]
    for (cluster,phase,n,l,k), subset in sorted(group(summary,("cluster","phase","n","length","steps")).items()):
        parallel=[r for r in subset if r["mode"]!="serial"]
        devices=("CPU","GPU") if any(r["mode"].startswith("gpu") for r in parallel) else ("CPU",)
        for device in devices:
            selectable=[r for r in parallel if r["mode"].startswith("gpu")==(device=="GPU")]
            for timer in ("solve","full"):
                field=timer+"_median_s"
                if not selectable:
                    continue
                winner=min(selectable,key=lambda r:r[field])
                winners.append(dict(cluster=cluster,phase=phase,n=n,length=l,steps=k,device=device,
                                    timer=timer,mode=winner["mode"],ranks=winner["ranks"],threads=winner["threads"],
                                    median_s=winner[field],cv_pct=winner[timer+"_cv_pct"],
                                    serial_speedup=winner["speedup_"+timer],job_ids=winner["job_ids"]))
                if float(l)==1:
                    print(cluster,phase,n,device,timer,winner["mode"],
                          f'{winner["ranks"]}x{winner["threads"]}',f'{winner[field]:.6f}',winner["job_ids"])
    write(ROOT/"fastest.csv",winners)
