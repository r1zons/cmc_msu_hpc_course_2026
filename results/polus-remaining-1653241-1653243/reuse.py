"""Extract compatible ordinary timings and contextual older host pairs."""
import csv
from pathlib import Path
import re
import tarfile

from remaining import FIELDS, read

ROOT = Path(__file__).resolve().parent
STANDARD = ROOT.parent/"polus-starling-78d11ca"
CASE = {(r["n"],float(r["length"])):r for r in read(ROOT/"references/cases.csv")}
HASH = dict(reversed(line.split()) for line in (ROOT/"binary.sha256").read_text().splitlines())


def save(name, rows):
    with (ROOT/name).open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def latest():
    reused = []
    archive = ROOT.parent/"polus-cpu-scaling-1653134-1653135"
    case = CASE["512",1.]
    for r in read(archive/"raw.csv"):
        if r["stage"]!="timed" or r["valid"]!="1" or r["exit_status"]!="0":
            continue
        assert r["sha256"]==HASH[r["binary"]]
        assert float(r["final_time"])==float(case["final_time"]) and float(r["tau"])==float(case["tau"])
        assert r["n"]=="512" and float(r["length"])==1 and r["steps"]=="20"
        assert abs(float(r["max_error"])-float(case["reference_error"])) < 1e-12
        if r["config"]=="32x1":
            assert "polus-c4-ib" in r["hosts"] and "polus-c3-ib" in r["hosts"] and r["job_id"]=="1653095"
        record = {field:r[field] for field in FIELDS}
        reused.append(dict(**record,archive="polus-cpu-scaling-1653134-1653135"))
    assert len(reused)==85
    return reused


def contextual():
    mpi1, old_pairs = [], []
    names = {"1652925":"mpi-grid", "1652927":"mpi-32", "1652928":"hybrid-8x4"}
    with tarfile.open(STANDARD/"polus/archive.tar.gz") as tar:
        for r in read(STANDARD/"raw.csv"):
            job = r["job"]
            if r["cluster"]!="Polus" or r["phase"]!="standard" or r["detailed"]!="0" or job not in names:
                continue
            assert r["state"]=="DONE"
            if job=="1652925" and (r["ranks"]!="1" or (r["n"]=="512" and float(r["length"])==1)):
                continue
            case = CASE[r["n"],float(r["length"])]
            config = r["ranks"]+"x"+r["threads"]
            member = f'evidence/{names[job]}.{job}/{r["n"]}-{case["label"]}-{config}-{r["rep"]}.stdout'
            stdout = tar.extractfile(member).read().decode()
            fields = dict(line.split("=",1) for line in stdout.splitlines() if re.match(r"^\w+=[^ ]",line))
            assert all(float(fields[k])==float(case[v]) for k,v in (
                ("physical_final_time","final_time"),("tau","tau"),("time_steps","steps"),("n","n"),
                ("lx","length"),("ly","length"),("lz","length")))
            assert fields["boundary_check"]=="passed" and fields["process_grid"]==r["dims"]
            assert list(dict.fromkeys(fields["hosts"].split(","))) == r["hosts"].split(",")
            assert float(fields["solve_wall_seconds"])==float(r["solve_s"])
            assert max(float(t) for t in re.findall(r"^timing_rank=\d+ full_run_seconds=(\S+)",stdout,re.M))==float(r["full_s"])
            assert r["sha256"]==HASH[r["binary"]]
            assert abs(float(r["error"])-float(case["reference_error"])) < 1e-12
            record = dict(zip(FIELDS, ("",)*len(FIELDS)))
            record.update(job_id=job,stage="timed",round=r["rep"],config=config,n=r["n"],
                          length=case["length"],steps=r["steps"],final_time=case["final_time"],tau=r["tau"],
                          ranks=r["ranks"],threads=r["threads"],dims=r["dims"],hosts=r["hosts"],binary=r["binary"],
                          sha256=r["sha256"],solve_seconds=r["solve_s"],full_seconds=r["full_s"],
                          max_error=r["error"],exit_status=0,valid=1,stdout=member)
            record["archive"] = "polus-starling-78d11ca"
            if job=="1652925":
                assert r["hosts"]==case["host"] and r["binary"]=="wave_solver_mpi_pure"
                mpi1.append(record)
            else:
                old_pairs.append(record)
    assert len(mpi1)==15 and len(old_pairs)==36
    return mpi1,old_pairs


if __name__=="__main__":
    mpi1,old_pairs = contextual()
    save("reused-timings.csv",latest()+mpi1)
    save("archived-c2-c3.csv",old_pairs)
