"""Regenerate the measured pilot tables from raw.csv."""
import csv
from pathlib import Path
from statistics import mean, median, stdev
import sys

with Path(sys.argv[1]).open(newline="") as stream:
    rows = [r for r in csv.DictReader(stream)
            if r["stage"] == "timed" and r["valid"] == "1" and r["exit_status"] == "0"]

samples = {pair: {int(r["round"]): r for r in rows if r["pair"] == pair} for pair in "AB"}
assert len(samples["A"]) >= 5 and len(samples["B"]) >= 5
assert sum(len(group) for group in samples.values()) == len(rows)

print("| Раунд | Порядок | A, решение / полное, мс | B, решение / полное, мс |")
print("|---:|:---:|---:|---:|")
for round_id in sorted(samples["A"].keys() & samples["B"].keys()):
    a, b = [samples[p][round_id] for p in "AB"]
    order = "AB" if int(a["sequence"]) < int(b["sequence"]) else "BA"
    timings = ["{:.3f} / {:.3f}".format(
        1000 * float(r["solve_seconds"]), 1000 * float(r["full_seconds"])) for r in (a, b)]
    print("| {} | {} | {} | {} |".format(round_id, order, *timings))

print()
print("| Пара | Запусков | Медиана решения, мс | CV решения | Медиана полного, мс | CV полного |")
print("|:---|---:|---:|---:|---:|---:|")
for pair, group in samples.items():
    stats = []
    for field in ("solve_seconds", "full_seconds"):
        values = [float(r[field]) for r in group.values()]
        stats.extend((1000 * median(values), 100 * stdev(values) / mean(values)))
    print("| {} | {} | {:.3f} | {:.2f}% | {:.3f} | {:.2f}% |".format(pair, len(group), *stats))

for field in ("solve_seconds", "full_seconds"):
    a, b = [{j: float(r[field]) for j, r in group.items()} for group in samples.values()]
    differences = [a[j] - b[j] for j in sorted(a.keys() & b.keys())]
    delta = median(a.values()) - median(b.values())
    print("\n{} A−B: {:+.3f} ms ({:+.2f}% к медиане A). Победы A/B: {}/{}. "
          "Парные разности A−B, мс: {}.".format(
              field, 1000 * delta, 100 * delta / median(a.values()),
              sum(x < 0 for x in differences), sum(x > 0 for x in differences),
              ", ".join("{:+.3f}".format(x * 1000) for x in differences)))
