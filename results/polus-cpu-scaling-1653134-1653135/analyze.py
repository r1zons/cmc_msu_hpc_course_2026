"""Validate collected runs and generate CSV and Markdown summaries."""
from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
from io import StringIO
from pathlib import Path
import re
from statistics import mean, median, stdev
import tarfile

from series import C3, C4, DIMS, ERROR, FIELDS, PAIR, SINGLE, T, TAU, short

ROOT = Path(__file__).resolve().parent
PURE = "wave_solver_mpi_pure"


def rows(text):
    return list(csv.DictReader(StringIO(text)))


def fields(text):
    return dict(line.split("=", 1) for line in text.splitlines()
                if re.match(r"^\w+=[^ ]", line))


def write(name, records):
    with (ROOT/name).open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(records[0]))
        writer.writeheader()
        writer.writerows(records)


def verified_reuse(sha):
    assert (ROOT/"pilot/binary.sha256").read_text().split()[0] == sha
    reuse = []
    with tarfile.open(ROOT/"pilot/polus.1653095.tar.gz") as tar:
        manifest = tar.extractfile("evidence.sha256").read().decode()
        checksums = {file: hexdigest for hexdigest,file in
                     (line.split() for line in manifest.splitlines())}
        def read(name):
            content = tar.extractfile(name).read()
            assert hashlib.sha256(content).hexdigest() == checksums[name], name
            return content.decode()

        raw = rows(read("job.1653095/raw.csv"))
        allocation = read("accounting.1653095.txt")
        assert "Status <DONE>" in allocation and re.search(r"Exclusive Executi\s+on", allocation)
        placement = rows(read("job.1653095/B.binding.csv"))
        assert [int(r["rank"]) for r in placement] == list(range(32))
        assert [r["host"] for r in placement] == [C4]*16 + [C3]*16
        assert Counter((r["host"], r["socket"]) for r in placement) == {
            (h,s):8 for h in (C4,C3) for s in ("0","1")}
        assert len({(r["host"],r["socket"],r["core"]) for r in placement}) == 32
        assert [r["rank"] for r in placement] == re.findall(
            r"^rank (\d+)=",read("job.1653095/B.rankfile"),re.M)
        transport = read("job.1653095/transport-0-B.stderr")
        assert transport.count("select: component ucx selected") == 32
        assert "halo_check=passed" in read("job.1653095/transport-0-B.stdout")
        env = fields(read("job.1653095/allocation.txt"))
        assert env["UCX_TLS"] == "rc,self" and env["UCX_NET_DEVICES"] == "mlx5_0:1"
        for previous in raw:
            if previous["stage"] != "timed" or previous["pair"] != "B":
                continue
            assert previous["exit_status"] == "0" and previous["valid"] == "1"
            output = read("job.1653095/"+previous["stdout"])
            actual = fields(output)
            assert all(actual[key] == expected for key,expected in {
                "n":"512","node_count":str(513**3),"time_steps":"20",
                "lx":"1","ly":"1","lz":"1","mpi_ranks":"32","openmp_threads":"1",
                "process_grid":"4x4x2","boundary_check":"passed"}.items())
            assert float(actual["physical_final_time"]) == T and float(actual["tau"]) == TAU
            assert [short(h) for h in actual["hosts"].split(",")] == [C4]*16+[C3]*16
            times = re.findall(r"^timing_rank=(\d+) full_run_seconds=(\S+)", output, re.M)
            assert sorted(int(r) for r,_ in times) == list(range(32))
            assert max(float(t) for _,t in times) == float(previous["full_seconds"])
            assert float(actual["solve_wall_seconds"]) == float(previous["solve_seconds"])
            command = read("job.1653095/"+previous["stdout"].replace(".stdout",".command"))
            assert "wave_solver_mpi_pure" in command and "--mca pml ucx" in command
            assert "--verify" not in command and "--timings" not in command
            record = {field:previous.get(field, "") for field in FIELDS}
            record.update(config="32x1", nodes=2, ranks=32, threads=1, cores=32, dims="4x4x2",
                          binary=PURE, sha256=sha, n=512, length=1, steps=20, final_time=T, tau=TAU)
            reuse.append({**record, "origin":"reused"})
    assert len(reuse) == 5
    return reuse


def collect():
    hashes = dict(reversed(line.split()) for line in (ROOT/"binary.sha256").read_text().splitlines())
    records = []
    for path in sorted(ROOT.glob("job.*/raw.csv")):
        job = path.parent.name.split(".")[1]
        account = re.sub(r"\n {10,}", "", (ROOT/f"accounting.{job}.txt").read_text())
        assert re.search(r"Exclusive\s*Execution",account), job
        assert re.search(r"Status <(?:DONE|EXIT)>",account), job
        allocation = fields((path.parent/"allocation.txt").read_text())["LSB_MCPU_HOSTS"].split()
        granted = {short(host):int(slots) for host,slots in zip(allocation[::2], allocation[1::2])}
        launched = next(line for line in account.splitlines() if "Started " in line and "Task(s)" in line)
        accounted = Counter(short(host) for host in re.findall(
            r"<(polus-c\d+-ib\.bmc\.hpc\.cs\.msu\.ru)>", launched.split(", Allocated")[0]))
        assert dict(accounted) == granted, (job, accounted, granted)
        batch = rows(path.read_text())
        assert all(r["job_id"] == job for r in batch)
        for previous, following in zip(batch,batch[1:]):
            if previous["finished_utc"] and following["started_utc"]:
                assert previous["finished_utc"] <= following["started_utc"]
        for r in batch:
            assert r["sha256"] == hashes[r["binary"]]
            assert (path.parent/r["stdout"]).exists() and (path.parent/r["stderr"]).exists()
            if r["stage"] in ("timed","warmup") and r["valid"] == "1":
                assert r["exit_status"] == "0"
                assert float(r["final_time"]) == T and float(r["tau"]) == TAU and int(r["steps"]) == 20
                assert int(r["n"]) == 512 and float(r["length"]) == 1
                assert abs(float(r["max_error"])-ERROR) < 1e-12
                assert r["dims"] == ("" if r["config"]=="omp20" else DIMS[int(r["ranks"])])
                expected_hosts = [C4,C3] if r["config"] in PAIR else [C4]
                assert [short(h) for h in r["hosts"].split(",")] == expected_hosts
                binding = rows((path.parent/(r["config"]+".binding.csv")).read_text())
                assert len(binding) == int(r["cores"])
                assert len({(b["host"], b["socket"], b["core"]) for b in binding}) == len(binding)
            records.append({**r,"origin":"new"})
    if not any(r["config"]=="32x1" and r["stage"]=="timed" and r["valid"]=="1" for r in records):
        try:
            records.extend(verified_reuse(hashes[PURE]))
        except AssertionError:
            print("32x1: previous runs could not be validated.")
    started = sorted((r for r in records if r["origin"]=="new" and r["started_utc"] and r["finished_utc"]),
                     key=lambda r:r["started_utc"])
    assert all(datetime.fromisoformat(a["finished_utc"]) <= datetime.fromisoformat(b["started_utc"])
               for a,b in zip(started,started[1:]))
    return records


def metrics(values, prefix):
    return {f"{prefix}_median_s":median(values), f"{prefix}_min_s":min(values),
            f"{prefix}_max_s":max(values), f"{prefix}_cv":stdev(values)/mean(values) if len(values)>1 else ""}


def summarize(records):
    groups = defaultdict(list)
    for r in records:
        if r["stage"]=="timed" and r["valid"]=="1":
            groups[r["config"]].append(r)
    result = []
    for config in SINGLE+PAIR:
        group = groups[config]
        if not group:
            continue
        r = group[0]
        result.append(dict(config=config,nodes=r["nodes"],ranks=r["ranks"],threads=r["threads"],
                           cores=r["cores"],dims=r["dims"],runs=len(group),
                           new=sum(x["origin"]=="new" for x in group),
                           reused=sum(x["origin"]=="reused" for x in group),
                           jobs=" ".join(dict.fromkeys(x["job_id"] for x in group)),
                           **metrics([float(x["solve_seconds"]) for x in group],"solve"),
                           **metrics([float(x["full_seconds"]) for x in group],"full")))
    return result


if __name__ == "__main__":
    data = collect()
    write("raw.csv",data)
    result = summarize(data)
    if result:
        write("summary.csv",result)
    print("| Узлы | Конфигурация | Ядер | Сетка MPI | Замеров | Решение, мс | CV решения | Полное, мс | CV полного |")
    print("|:---|:---|---:|:---:|---:|---:|---:|---:|---:|")
    for s in result:
        print("| {} | {} | {} | {} | {} | {:.3f} | {:.2%} | {:.3f} | {:.2%} |".format(
            "C4" if int(s["nodes"])==1 else "C4+C3",
            "OpenMP-20" if s["config"]=="omp20" else s["config"].replace("x","×"),
            s["cores"],s["dims"] or "—",s["runs"],1000*s["solve_median_s"],s["solve_cv"] or 0,
            1000*s["full_median_s"],s["full_cv"] or 0))
    missing = {c:5 for c in SINGLE+PAIR}
    for s in result:
        missing[s["config"]] -= s["runs"]
    print("\nНовые:",sum(s["new"] for s in result),"· Повторно использованы:",
          sum(s["reused"] for s in result))
    print("Недостающие повторы:",{c:n for c,n in missing.items() if n>0})
