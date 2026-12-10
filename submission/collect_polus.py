"""Reconcile raw Polus job logs with the compact report data."""
import csv
import math
import re
import sys
from pathlib import Path

from polus_series import plan


def read(path, separator=","):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter=separator))


def write(path, rows):
    if rows:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def collect(root, data):
    records, diagnostic = [], []
    for job in read(root / "series-submissions.tsv", "\t"):
        group, job_id = job["mode"], job["job_id"]
        log = root / f"{group}.{job_id}.out"
        if not log.exists():
            print(f"{job_id} {group}: no terminal log")
            continue
        if not re.search(r"in cluster <[^>]+> Done\b", log.read_text()):
            print(f"{job_id} {group}: unsuccessful; raw logs retained")
            continue
        directory = root / f"{group}.{job_id}"
        rows = read(directory / "measurements.csv")
        keys = {(int(r["n"]), float(r["length"]), int(r["ranks"]), int(r["threads"]), int(r["rep"])) for r in rows}
        expected = {(n, length, p, q, rep) for n, _, p, q in plan(group)
                    for length in (1., math.pi) for rep in (1, 2, 3)}
        if keys != expected or len(rows) != len(expected):
            raise ValueError(f"{job_id} {group}: wrong measurement set")
        for r in rows:
            assert r["job"] == job_id and r["mode"] == group
            assert re.fullmatch(r"[a-f0-9]{64}", r["sha256"])
            assert 0 < float(r["solve_s"]) <= float(r["full_s"]) < math.inf
            assert 0 <= float(r["error"]) < math.inf
            if r["detailed"] == "1":
                length = "1" if float(r["length"]) == 1 else "pi"
                stem = f'{r["n"]}-{length}-{r["ranks"]}x{r["threads"]}-{r["rep"]}.stdout'
                for line in (directory/stem).read_text().splitlines():
                    if re.fullmatch(r"[a-z0-9_]+_seconds=.+", line):
                        phase, value = line.split("=", 1)
                        diagnostic.append(dict(job=job_id, mode=group, n=r["n"], length=r["length"],
                                               ranks=r["ranks"], threads=r["threads"], phase=phase, seconds=value))
        records.extend(rows)
        print(f"{job_id} {group}: {len(rows)} validated")
    write(data / "polus-current.csv", records)
    write(data / "polus-current-phases.csv", diagnostic)


if __name__ == "__main__":
    collect(*map(Path, sys.argv[1:]))
