"""Fill only the missing standard cases and collect OpenMP phase diagnostics."""
from collections import Counter
import csv
from math import isclose, isfinite
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess
import sys
from time import sleep

from series import C4, C3, local_cores, placements, short, stamp

CONFIGS = {"32x1": (32, 1, "4x4x2", "wave_solver_mpi_pure"),
           "8x4": (8, 4, "2x2x2", "wave_solver_mpi")}
PHASES = ("setup allocation zero_layers initialization team_setup solve_barrier "
          "first_step later_steps rotate_layers pack_faces d2h mpi_post mpi_wait h2d "
          "unpack_faces gpu_wait error_kernel error_d2h error_mpi error_check "
          "verification cleanup mpi_init").split()
FIELDS = ("job_id sequence stage round config n length steps final_time tau "
          "ranks threads dims hosts binary sha256 solve_seconds full_seconds max_error "
          "started_utc finished_utc exit_status valid reason stdout stderr").split()


def read(path):
    with open(path, newline="") as stream:
        return list(csv.DictReader(stream))


def append(path, fields, row):
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def mask(text):
    cpus = []
    for item in text.split(","):
        left, _, right = item.partition("-")
        cpus.extend(range(int(left), int(right or left)+1))
    return cpus


def check_openmp(errors, spec, out):
    expected = [mask(block) for block in re.findall(r"\{([^}]+)\}", spec)]
    actual = {(int(i),tuple(mask(cpus))) for i,cpus in
              re.findall(r"^ARCHIVE_AFF (\d+) ([0-9,-]+)$", errors, re.M)}
    assert actual == {(i,tuple(group)) for i,group in enumerate(expected)}, (actual,expected)
    used = set()
    for i,cpus in sorted(actual):
        topology = set()
        for cpu in cpus:
            directory = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
            topology.add(tuple(int((directory/key).read_text()) for key in ("physical_package_id","core_id")))
        assert len(topology)==1 and not (used & topology), (i,topology)
        used.update(topology)
        package,core = next(iter(topology))
        append(out,("host","thread","socket","core","cpus"),
               dict(host=C4,thread=i,socket=package,core=core,cpus=list(cpus)))


def main():
    job = os.environ["LSB_JOBID"]
    out = Path(f"job.{job}").resolve()
    pool, *only = sys.argv[1:]
    pair = pool == "pair"
    env_hosts = os.environ["LSB_MCPU_HOSTS"].split()
    granted = {short(host):host for host in env_hosts[::2]}
    hosts = [C4,C3] if pair else [C4]
    capacity = "16" if pair else "20"
    assert set(granted)==set(hosts) and env_hosts[1::2]==[capacity]*len(hosts), env_hosts
    assert int(os.environ["LSB_DJOB_NUMPROC"]) == int(capacity)*len(hosts)
    if not pair:
        assert short(socket.gethostname()) == C4
    case_rows = read("references/cases.csv")
    standard = {(r["n"],r["label"]):r for r in case_rows}
    diagnostic = standard[("512","1")]
    hashes = dict(reversed(line.split()) for line in Path("binary.sha256").read_text().splitlines())
    specs = {r["placement"]:r["places"] for r in read("references/openmp-places.csv")}
    rankfiles = {}
    if pair:
        hostfile = out/"hosts"
        hostfile.write_text("".join(f"{granted[h]} slots=16 max_slots=16\n" for h in hosts))
        for config,(ranks,threads,_,_) in CONFIGS.items():
            local = ranks//2
            layout = local_cores(local,threads)
            rankfile = out/(config+".rankfile")
            lines, patterns = [], []
            for local_rank in layout:
                (package, cores), = local_rank.items()
                patterns.append("+".join(str(len(local_rank.get(s,()))) for s in (0,1)))
                lines.append(f"{package}:{cores[0]}" + (f"-{cores[-1]}" if len(cores)>1 else ""))
            rankfile.write_text("".join(f"rank {i}={granted[hosts[i//local]]} slot={lines[i%local]}\n"
                                        for i in range(ranks)))
            rankfiles[config] = (rankfile,",".join(patterns))

    def launch(config, case, stage, repeat):
        ranks,threads,dims,binary = CONFIGS[config] if pair else (
            1,len(re.findall(r"\{",specs[config])),"","wave_solver_opt")
        is_normal = stage in ("warmup","timed","phase")
        n = int(case["n"]) if stage != "placement" else 16
        steps = int(case["steps"]) if is_normal else 2
        final_time = case["final_time"] if is_normal else repr(steps*float(case["tau"]))
        name = f'{stage}-{repeat}-{config}-{n}-{case["label"]}'
        stdout,stderr = out/(name+".stdout"),out/(name+".stderr")
        solver = (Path("bin")/binary).resolve()
        env = os.environ.copy()
        env.pop("GOMP_CPU_AFFINITY",None)
        if pair:
            rankfile, patterns = rankfiles[config]
            cmd = [os.environ["MPIEXEC"],"-np",str(ranks),"--nooversubscribe",
                   "--hostfile",str(hostfile),"--rankfile",str(rankfile),"--bind-to","core",
                   "--mca","pml","ucx","-x","UCX_TLS","-x","UCX_NET_DEVICES"]
            if stage == "transport":
                cmd += ["--mca","pml_base_verbose","30","-x","UCX_LOG_LEVEL=info"]
            cmd += [sys.executable,str(Path("rank.py").resolve()),",".join(hosts),
                    str(ranks),str(threads),patterns,stage,str(solver),"--dims",dims]
        else:
            env.update(OMP_NUM_THREADS=str(threads),OMP_PLACES=specs[config],OMP_DYNAMIC="FALSE",
                       OMP_PROC_BIND="close",OMP_DISPLAY_AFFINITY="TRUE",OMP_AFFINITY_FORMAT="ARCHIVE_AFF %n %A")
            (out/(name+".omp-places")).write_text(specs[config]+"\n")
            cmd = [str(solver),"--timings"]
        for axis in "xyz":
            cmd += ["--l"+axis,case["length"]]
        cmd += ["--n",str(n),"--steps",str(steps),"--time",final_time,"--threads",str(threads)]
        if stage in ("placement","transport"):
            cmd += ["--verify"]
        (out/(name+".command")).write_text(shlex.join(cmd)+"\n")
        launch.sequence += 1
        row = dict(job_id=job,sequence=launch.sequence,stage=stage,round=repeat,config=config,
                   n=n,length=case["length"],steps=steps,final_time=final_time,ranks=ranks,
                   threads=threads,dims=dims,hosts=",".join(granted[h] for h in hosts),binary=binary,
                   sha256=hashes[binary],started_utc=stamp(),stdout=stdout.name,stderr=stderr.name,valid=0)
        try:
            kernel_affinity = ""
            with stdout.open("x") as output,stderr.open("x") as errors:
                if stage == "phase" and threads == 1:
                    requested = mask(re.findall(r"\{([^}]+)\}", specs[config])[0])
                    with subprocess.Popen(cmd,stdout=output,stderr=errors,env=env,
                                          preexec_fn=lambda: os.sched_setaffinity(0,requested)) as process:
                        proc = Path(f"/proc/{process.pid}")
                        for _ in range(200):
                            try:
                                if (proc/"exe").resolve(strict=True)==solver:
                                    tasks = list((proc/"task").iterdir())
                                    status = (proc/"status").read_text()
                                    affinity = re.search(r"^Cpus_allowed_list:\s+([^\n]+)",status,re.M)[1]
                                    if len(tasks)==1 and mask(affinity)==requested:
                                        kernel_affinity = f"ARCHIVE_AFF 0 {affinity}\n"
                                        (out/(name+".kernel-affinity")).write_text(
                                            f"pid={process.pid} solver={solver}\n" + kernel_affinity)
                                        break
                            except FileNotFoundError:
                                pass
                            sleep(.01)
                        row["exit_status"] = process.wait()
                else:
                    row["exit_status"] = subprocess.run(cmd,stdout=output,stderr=errors,env=env).returncode
            row["finished_utc"] = stamp()
            assert row["exit_status"] == 0, "solver launch failed"
            text,errors = stdout.read_text(),stderr.read_text()
            f = dict(line.split("=",1) for line in text.splitlines() if re.match(r"^\w+=[^ ]",line))
            assert int(f["n"])==n and int(f["node_count"])==(n+1)**3
            assert int(f["time_steps"])==steps and int(f["openmp_threads"])==threads
            assert all(float(f["l"+axis])==float(case["length"]) for axis in "xyz")
            assert float(f["physical_final_time"])==float(final_time)
            assert isclose(float(f["tau"]),float(case["tau"]),rel_tol=1e-15)
            row["tau"] = f["tau"]
            if pair:
                assert int(f["mpi_ranks"])==ranks and f["process_grid"]==dims
                assert [short(h) for h in f["hosts"].split(",")] == [h for h in hosts for _ in range(ranks//2)]
                assert f["boundary_check"]=="passed"
                times = [(int(r),float(t)) for r,t in
                         re.findall(r"^timing_rank=(\d+) full_run_seconds=(\S+)",text,re.M)]
                assert sorted(r for r,_ in times)==list(range(ranks))
                full = max(t for _,t in times)
            else:
                assert f["solver_variant"]=="optimized_v2"
                full = float(f["full_run_seconds"])
            solve,error = (float(f[k]) for k in ("solve_wall_seconds","max_absolute_error"))
            row.update(solve_seconds=solve,full_seconds=full,max_error=error)
            assert all(map(isfinite,(solve,full,error))) and 0 < solve < full
            if is_normal:
                assert abs(error-float(case["reference_error"])) < 1e-12
            else:
                assert f["halo_check"]=="passed"
            if stage == "placement":
                placements(text,errors,ranks,threads,hosts,out/(config+".binding.csv"))
            if stage == "transport":
                assert set(re.findall(r"^FABRIC (\S+) (\S+)",text,re.M))=={(h,"InfiniBand") for h in hosts}
                chosen = Counter(re.findall(
                    r"^\[(polus-c\d-ib)[^:]+:\d+\] select: component ucx selected$",errors,re.M))
                assert chosen == {h:ranks//2 for h in hosts}, chosen
            if stage == "phase":
                check_openmp(errors+"\n"+kernel_affinity,specs[config],out/(config+".binding.csv"))
                phase_rows = {phase:float(f[phase+"_seconds"]) for phase in PHASES}
                assert all(isfinite(v) and v>=0 for v in phase_rows.values())
                append(out/"phases.csv",("job_id","placement","threads","full_seconds","max_error",*PHASES),
                       dict(job_id=job,placement=config,threads=threads,full_seconds=full,max_error=error,**phase_rows))
            row["valid"] = 1
        except (AssertionError, KeyError, ValueError, OSError) as exc:
            row["reason"] = str(exc) or f"{type(exc).__name__}: diagnostic or result mismatch"
        finally:
            append(out/"raw.csv",FIELDS,row)
            print(stamp(),name,row["valid"],row.get("reason",""),flush=True)
        return bool(row["valid"])

    launch.sequence = 0
    if not pair:
        selected = only or list(specs)
        assert set(selected)<=set(specs)
        return 0 if all([launch(config,diagnostic,"phase",1) for config in selected]) else 2

    todo = [(config,case) for case in case_rows if (case["n"],case["label"])!=("512","1")
            for config in CONFIGS
            if not only or f'{config}-{case["n"]}-{case["label"]}' in only]
    assert todo and (not only or len(todo)==len(only))
    eligible = {config for config in dict.fromkeys(config for config,_ in todo)
                if launch(config,diagnostic,"placement",0) and launch(config,diagnostic,"transport",0)}
    active = [(c,case) for c,case in todo if c in eligible and launch(c,case,"warmup",0)]
    counts = Counter()
    for index in range(8):
        if not active:
            break
        offset = index%len(active)
        for config,case in active[offset:]+active[:offset]:
            key = (config,case["n"],case["label"])
            if counts[key]<5 and launch(config,case,"timed",index+1):
                counts[key] += 1
        if sum(counts.values())==5*len(active):
            break
    return 0 if sum(counts.values())==5*len(todo) else 2


if __name__=="__main__":
    sys.exit(main())
