"""Plot the measured medians and ranges with Matplotlib."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, ScalarFormatter

root = Path(__file__).resolve().parent
with (root/"summary.csv").open() as stream:
    results = list(csv.DictReader(stream))
results = [row for row in results if int(row["runs"]) >= 5]
plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,
                     "axes.spines.right":False,"figure.dpi":150})
blue, orange = "#176488", "#b6531d"


def times(rows):
    x = [int(r["ranks"]) for r in rows]
    low, med, high = ([float(r[f"solve_{metric}_s"]) for r in rows]
                      for metric in ("min","median","max"))
    return x,low,med,high


fig, ax = plt.subplots(figsize=(8,4.7),layout="constrained")
for cores, color, marker, offset in ((32,blue,"o",10),(40,orange,"s",-16)):
    group = sorted((r for r in results if int(r["cores"])==cores),key=lambda r:int(r["ranks"]))
    if not group:
        continue
    x,low,med,high = times(group)
    ax.errorbar(x,[s*1000 for s in med],
                [[(m-l)*1000 for m,l in zip(med,low)],[(h-m)*1000 for h,m in zip(high,med)]],
                label=f"{cores} физических ядер",color=color,marker=marker,capsize=4,lw=1.5)
    for r, ranks, seconds in zip(group,x,med):
        ax.annotate(r["config"].replace("x","×"),(ranks,seconds*1000),xytext=(0,offset),
                    textcoords="offset points",ha="center",color=color,fontsize=9)
ax.set(xscale="log",xlabel="MPI-ранги",ylabel="Время решения, мс",
       title="MPI и MPI+OpenMP на C4+C3")
ax.xaxis.set_major_locator(FixedLocator([2,4,8,10,16,20,32,40]))
ax.xaxis.set_major_formatter(ScalarFormatter())
ax.minorticks_off()
ax.margins(x=.08,y=.17)
ax.grid(axis="y",alpha=.22)
ax.legend(title="Точки — медианы, отрезки — min–max")
fig.savefig(root/"mpi-hybrid-ranks.png")

pure = sorted((r for r in results if r["config"].endswith("x1")),key=lambda r:int(r["cores"]))
x, low, med, high = times(pure)
assert x[0]==1
baseline = med[0]
fig, ax = plt.subplots(figsize=(8,4.7),layout="constrained")
ax.plot(x,x,"--",color="#888888",label="Идеальное ускорение",linewidth=1)
ax.axvline(26,color="#87919a",linestyle=":",linewidth=1,label="Переход на два узла")
for nodes, color, label in ((1,blue,"C4"), (2,orange,"C4+C3")):
    indices = [i for i,r in enumerate(pure) if int(r["nodes"])==nodes]
    if not indices:
        continue
    ax.errorbar([x[i] for i in indices],[baseline/med[i] for i in indices],
                [[baseline/med[i]-baseline/high[i] for i in indices],
                 [baseline/low[i]-baseline/med[i] for i in indices]],
                  label=label,color=color,marker="o",capsize=4,lw=1.5)
    for i in indices:
        ax.annotate(f"{baseline/med[i]:.2f}×",(x[i],baseline/med[i]),xytext=(15,5) if x[i]==1 else (0,-15),
                    textcoords="offset points",ha="center",color=color,fontsize=9)
ax.set(xlabel="Физические ядра",ylabel="Ускорение относительно 1 ранга C4",
       title="Сильное масштабирование pure MPI",xticks=x)
ax.grid(axis="y",alpha=.22)
ax.legend()
fig.savefig(root/"pure-mpi-scaling.png")
