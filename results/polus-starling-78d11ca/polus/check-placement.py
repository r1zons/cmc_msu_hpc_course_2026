"""Read the actual Open MPI bindings and verify C2's 20×8 workers."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import re
import sys

def verify(raw, archive):
    rows = []
    for row in csv.DictReader(raw.open()):
        job, mode = row["job"], row["mode"]
        n, ranks, threads, rep = (int(row[k]) for k in ("n","ranks","threads","rep"))
        l = "1" if float(row["length"]) == 1 else "pi"
        folder = archive / f"{mode}.{job}"
        prefix = folder / f"{n}-{l}-{ranks}x{threads}-{rep}"
        stderr = Path(f"{prefix}.stderr").read_text()
        stderr_lines = stderr.splitlines()
        placement = {}
        for match in re.finditer(r"^\[([^:\]]+):\d+\] MCW rank (\d+) bound to (.+?): \[",stderr,re.M):
            host, rank, bindings = match.groups()
            cores = [(int(socket), int(core)) for socket,core in re.findall(r"socket (\d+)\[core (\d+)",bindings)]
            assert int(rank) not in placement
            placement[int(rank)] = (host, cores)
        physical = int(row["physical_cores"])
        if mode.startswith(("mpi","hybrid","gpu")):
            assert set(placement)==set(range(ranks)), (prefix,sorted(placement))
            assert {host for host, _ in placement.values()} == set(row["hosts"].split(","))
            used = [(host,*core) for host, cores in placement.values() for core in cores]
            assert len(used)==len(set(used))==(ranks if mode.startswith("gpu") else physical)
        runtime = defaultdict(set)
        for pid,t,mask in re.findall(r"^wave-worker (\d+) (\d+) ([\d,-]+)$",stderr,re.M):
            runtime[pid].add((int(t),mask))
        if mode=="hybrid8":
            stdout = Path(f"{prefix}.stdout").read_text()
            observed_rank = [mask for rank,socket,core,mask in re.findall(
                r"^rank_binding=(\d+) socket=(\d+) core=(\d+) cpus=([\d,]+)$",stdout,re.M)]
            expected = {frozenset(map(int,mask.split(","))) for mask in observed_rank}
            actual = {frozenset(int(mask) for tid,mask in workers) for workers in runtime.values()}
            assert len(runtime)==len(actual)==len(observed_rank)==20 and actual==expected
            assert len(set.union(*(set(mask) for mask in actual)))==160
            assert all({t for t,m in workers}==set(range(8)) for workers in runtime.values())
        rows.append(dict(job=job,mode=mode,n=n,length=row["length"],rep=rep,
                         omp_places=row["placement"], mpi_rank_placement=json.dumps(placement,sort_keys=True),
                         worker_masks=json.dumps({pid:sorted(masks) for pid,masks in runtime.items()},sort_keys=True)))
    return rows

if __name__=="__main__":
    raw,archive,output=map(Path,sys.argv[1:])
    rows=verify(raw,archive)
    with output.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} placement records verified")
