"""Validate collected CSVs and compute medians and two explicit baselines."""
from collections import Counter, defaultdict
import hashlib
from math import isfinite
from pathlib import Path
import re
from statistics import mean, median, stdev

from remaining import CONFIGS, PHASES, read
from reuse import CASE, HASH, ROOT, save

C4 = "polus-c4-ib.bmc.hpc.cs.msu.ru"
C3 = "polus-c3-ib.bmc.hpc.cs.msu.ru"


def fields(text):
    return dict(line.split("=",1) for line in text.splitlines() if re.match(r"^\w+=[^ ]",line))


def collect():
    records, phase_rows = [], []
    for job in sorted(ROOT.glob("job.*")):
        if not (job/"raw.csv").exists():
            continue
        jid = job.name.split(".")[1]
        account = re.sub(r"\n {10,}", "", (ROOT/f"accounting.{jid}.txt").read_text())
        assert re.search(r"Status <(?:DONE|EXIT)>",account) and re.search(r"Exclusive\s*Execution",account)
        allocation = fields((job/"allocation.txt").read_text())["LSB_MCPU_HOSTS"].split()
        actual = dict(zip(allocation[::2],map(int,allocation[1::2])))
        launched = next(line for line in account.splitlines() if "Started " in line and "Task(s)" in line)
        accounted = Counter(re.findall(
            r"<(polus-c\d+-ib\.bmc\.hpc\.cs\.msu\.ru)>", launched.split(", Allocated")[0]))
        assert actual==dict(accounted), (jid,actual,accounted)
        for r in read(job/"raw.csv"):
            assert r["job_id"]==jid and r["sha256"]==HASH[r["binary"]]
            assert (job/r["stdout"]).is_file() and (job/r["stderr"]).is_file()
            if r["valid"]=="1" and r["stage"] in ("timed","warmup","phase"):
                case = CASE[r["n"],float(r["length"])]
                text = (job/r["stdout"]).read_text()
                f = fields(text)
                assert r["exit_status"]=="0" and float(r["final_time"])==float(case["final_time"])
                assert float(f["physical_final_time"])==float(case["final_time"])
                assert float(f["tau"])==float(case["tau"]) and f["time_steps"]==case["steps"]
                assert all(float(f["l"+axis])==float(case["length"]) for axis in "xyz")
                command = (job/r["stdout"].replace(".stdout",".command")).read_text()
                assert ("--timings" in command)==(r["stage"]=="phase")
                assert "--verify" not in command
                assert float(f["max_absolute_error"])==float(r["max_error"])
                assert float(f["solve_wall_seconds"])==float(r["solve_seconds"])
                assert abs(float(r["max_error"])-float(case["reference_error"])) < 1e-12
                binding = read(job/(r["config"]+".binding.csv"))
                used = {(b["host"],b["socket"],b["core"]) for b in binding}
                assert len(used)==int(r["ranks"])*int(r["threads"])
                if r["stage"]=="phase":
                    assert actual=={C4:20} and r["hosts"]==C4
                    assert float(f["full_run_seconds"])==float(r["full_seconds"])
                    phase = next(p for p in read(job/"phases.csv") if p["placement"]==r["config"])
                    assert all(float(phase[k])==float(f[k+"_seconds"]) for k in PHASES)
                    phase_rows.append(dict(job_id=jid,placement=r["config"],hosts=r["hosts"],
                                      n=r["n"],length=r["length"],steps=r["steps"],final_time=r["final_time"],
                                      tau=r["tau"],threads=r["threads"],binary=r["binary"],sha256=r["sha256"],
                                      solve_seconds=r["solve_seconds"],full_seconds=r["full_seconds"],
                                      max_error=r["max_error"],**{k+"_seconds":phase[k] for k in PHASES}))
                else:
                    assert actual=={C4:16,C3:16} and r["hosts"]==f"{C4},{C3}"
                    assert Counter((h,s) for h,s,_ in used)=={
                        (short,s):8 for short in ("polus-c4-ib","polus-c3-ib") for s in ("0","1")}
                    rank_hosts = f["hosts"].split(",")
                    assert rank_hosts == [C4]*(int(r["ranks"])//2)+[C3]*(int(r["ranks"])//2)
                    assert r["dims"]==f["process_grid"]==CONFIGS[r["config"]][2]
                    assert f["boundary_check"]=="passed"
                    assert max(float(t) for t in re.findall(
                        r"^timing_rank=\d+ full_run_seconds=(\S+)",text,re.M))==float(r["full_seconds"])
            records.append(r)
    ordered = sorted((r for r in records if r["started_utc"] and r["finished_utc"]),key=lambda r:r["started_utc"])
    assert all(a["finished_utc"]<=b["started_utc"] for a,b in zip(ordered,ordered[1:]))
    return records,phase_rows


def stats(group):
    result = {}
    for kind in ("solve","full"):
        v = [float(r[kind+"_seconds"]) for r in group]
        assert all(isfinite(x) and x>0 for x in v)
        result.update({kind+"_median_s":median(v),kind+"_cv":stdev(v)/mean(v) if len(v)>1 else "",
                       kind+"_min_s":min(v),kind+"_max_s":max(v)})
    return {**result,"max_error":max(float(r.get("max_error",r.get("reference_error"))) for r in group)}


def summarize(records, origin):
    groups = defaultdict(list)
    columns = ("n","length","steps","final_time","ranks","threads","config","dims","hosts","binary","sha256")
    for r in records:
        if r["stage"]=="timed" and r["valid"]=="1":
            groups[tuple(r[k] for k in columns)].append(r)
    return [dict(zip(columns,key),cluster="Polus",origin=origin,
                 jobs=" ".join(dict.fromkeys(r["job_id"] for r in group)),runs=len(group),
                 physical_cores=int(group[0]["ranks"])*int(group[0]["threads"]),tau=group[0]["tau"],
                 **stats(group)) for key,group in groups.items()]


def key(r):
    return (r["n"],float(r["length"]),r["steps"],float(r["final_time"]))


def baselines():
    groups = defaultdict(list)
    for r in read(ROOT/"references/serial.csv"):
        content = (ROOT/"references"/r["stdout"]).read_bytes()
        assert hashlib.sha256(content).hexdigest()==r["stdout_sha256"]
        f = fields(content.decode())
        assert r["binary"]=="wave_solver_serial" and r["host"]==C4
        assert r["final_time"]==f["physical_final_time"] and r["tau"]==f["tau"]
        assert r["full_seconds"]==f["full_run_seconds"] and r["solve_seconds"]==f["solve_wall_seconds"]
        if r["detailed"]=="0":
            groups[key(r)].append(r)
    assert len(groups)==6 and set(map(len,groups.values()))=={3}
    return [dict(n=r["n"],length=r["length"],steps=r["steps"],tau=r["tau"],final_time=r["final_time"],
                 cluster="Polus",jobs=r["serial_job"],host=C4,binary=r["binary"],sha256=r["sha256"],
                 runs=len(group),**stats(group)) for group in groups.values() for r in group[:1]]


def ratios(summaries, references, kind):
    ref = {key(r):r for r in references}
    result = []
    for r in summaries:
        if r["hosts"].split(",")[0] != C4 or key(r) not in ref:
            continue
        b = ref[key(r)]
        assert b["cluster"]==r["cluster"]
        assert b.get("host",b.get("hosts"))==r["hosts"].split(",")[0]
        if kind=="serial":
            assert b["binary"]=="wave_solver_serial"
        else:
            assert b["ranks"]==b["threads"]=="1" and b["binary"]=="wave_solver_mpi_pure"
        solve = b["solve_median_s"]/r["solve_median_s"]
        full = b["full_median_s"]/r["full_median_s"]
        result.append(dict(**r,baseline_kind=kind,baseline_jobs=b["jobs"],baseline_runs=b["runs"],
                           baseline_host=C4,baseline_binary=b["binary"],baseline_sha256=b["sha256"],
                           baseline_solve_s=b["solve_median_s"],baseline_full_s=b["full_median_s"],
                           speedup_solve=solve,speedup_full=full,efficiency_denominator=r["physical_cores"],
                           efficiency_solve=solve/r["physical_cores"],efficiency_full=full/r["physical_cores"]))
    return result


if __name__=="__main__":
    raw,phases = collect()
    if raw:
        save("raw.csv",raw)
    if phases:
        save("openmp-phases.csv",phases)
    new = summarize(raw,"new")
    reused = summarize(read(ROOT/"reused-timings.csv"),"reused")
    old_pairs = summarize(read(ROOT/"archived-c2-c3.csv"),"archive-other-hosts")
    baseline = baselines()
    mpi1 = [r for r in reused if r["config"]=="1x1"]
    assert len(mpi1)==6 and {key(r) for r in mpi1}=={key(r) for r in baseline}
    save("timed-summary.csv",new+reused+old_pairs)
    save("serial-baselines.csv",baseline)
    save("speedup-serial.csv",ratios(new+reused,baseline,"serial"))
    save("speedup-mpi1.csv",ratios(new+reused,mpi1,"mpi1"))
    save("baseline-gaps.csv",[dict(cluster=r["cluster"],n=r["n"],length=r["length"],steps=r["steps"],
                           final_time=r["final_time"],hosts=r["hosts"],config=r["config"],jobs=r["jobs"],
                           missing_serial_host=r["hosts"].split(",")[0])
                           for r in old_pairs])
    print("New timed rows:",sum(r["runs"] for r in new),"; new phase rows:",len(phases))
    print("Reused rows:",sum(r["runs"] for r in reused),"; other-host archival rows:",
          sum(r["runs"] for r in old_pairs))
    print("| N | L | Ранги × потоки | Повторов | Решение, мс | CV решения | Полное, мс | CV полного | Макс. ошибка |")
    print("|---:|:---:|:---:|---:|---:|---:|---:|---:|---:|")
    for r in sorted(new,key=lambda r:(int(r["n"]),float(r["length"]),int(r["ranks"]))):
        print(f'| {r["n"]} | {"1" if float(r["length"])==1 else "π"} | {r["config"].replace("x","×")} | '
              f'{r["runs"]} | {1000*r["solve_median_s"]:.3f} | {r["solve_cv"]:.2%} | '
              f'{1000*r["full_median_s"]:.3f} | {r["full_cv"]:.2%} | {r["max_error"]:.7e} |')
