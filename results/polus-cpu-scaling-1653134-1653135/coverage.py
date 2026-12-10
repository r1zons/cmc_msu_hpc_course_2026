"""Summarize assignment coverage from the existing validated archives."""
from collections import Counter, defaultdict
import csv
from pathlib import Path

here = Path(__file__).resolve().parent
archived = here.parent/"polus-starling-78d11ca"
repo = here.parent.parent
with (archived/"coverage.csv").open() as stream:
    coverage = list(csv.DictReader(stream))
with (archived/"raw.csv").open() as stream:
    runs = list(csv.DictReader(stream))
counts = defaultdict(list)
for row in coverage:
    key = tuple(row[k] for k in ("cluster","phase","n","length"))
    counts[key].append(row)
with (repo/"submission/data/starling-measurements.csv").open() as stream:
    current_starling = list(csv.DictReader(stream))
starling = defaultdict(Counter)
for row in current_starling:
    if row["state"] == "COMPLETED" and row["exit_code"] == "0:0" and row["steps"] == "20":
        starling[(int(row["n"]),float(row["length"]))][(row["ranks"],row["threads"])] += 1
with (archived/"historical/polus-N868-two-layer.csv").open() as stream:
    historical = list(csv.DictReader(stream))
result = []
for (cluster,phase,n,length),group in sorted(counts.items(), key=lambda entry:(
        int(entry[0][2]),float(entry[0][3]),entry[0][0],entry[0][1])):
    matched = [r for r in runs if (r["cluster"],r["phase"],r["n"],r["length"]) ==
               (cluster,phase,n,length) and r["detailed"] == "0"]
    steps = sorted({int(r["steps"]) for r in matched})
    missing = [f'{r["mode"]} {r["ranks"]}×{r["threads"]}' for r in group if r["state"]!="complete"]
    starling_24 = ""
    if cluster=="Starling" and phase=="standard":
        layout_counts = starling[(int(n),float(length))]
        starling_24 = sum(reps >= 3 for reps in layout_counts.values())
        if starling_24 < 24:
            missing.append(f"{24-starling_24} раскладок из 24 на Starling")
    result.append(dict(cluster=cluster, phase=phase, n=n, length=length,
                       steps="/".join(map(str,steps)),
                       archived_configs=len(group)-sum(r["state"]!="complete" for r in group),
                       expected_configs=len(group), archived_runs=len(matched),
                       starling_24=starling_24, missing="; ".join(missing)))

with (here/"assignment-coverage.csv").open("w") as stream:
    writer = csv.DictWriter(stream, fieldnames=tuple(result[0]))
    writer.writeheader()
    writer.writerows(result)
print("| Сетка N | L | K | ПОЛЮС, режимов | Starling, режимов | Пробелы |")
print("|---:|:---:|---:|---:|---:|:---|")
for n in (128,256,512,1000):
    for length in (1.0,3.141592653589793):
        a,b = [next(r for r in result if r["cluster"]==cluster and int(r["n"])==n
                    and float(r["length"])==length and r["phase"]!="96")
               for cluster in ("Polus","Starling")]
        assert a["steps"] == b["steps"]
        archived_b = f'{b["archived_configs"]}/{b["expected_configs"]}'
        if b["starling_24"]!="":
            archived_b += f' и {b["starling_24"]}/24 раскладки'
        missing = [r["missing"] for r in (a,b) if r["missing"]]
        if n==1000:
            missing.append("в этой матрице для K=20 совпадающих замеров нет")
        print(f'| {n} | {"1" if length==1 else "π"} | {a["steps"]} | '
              f'{a["archived_configs"]}/{a["expected_configs"]} | {archived_b} | '
              f'{", ".join(missing) or "нет в архивной матрице"} |')
print("\nОтдельная серия N=868, L=1 на ПОЛЮСе:",
      ", ".join(sorted({r["mode"] for r in historical})),
      "при K=" + "/".join(sorted({r["steps"] for r in historical})) + ".")
print("Серия на 96 ядрах Starling (L=1, N=512 и 1000) учтена в CSV отдельно.")
