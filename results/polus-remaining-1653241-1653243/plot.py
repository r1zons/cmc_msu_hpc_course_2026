"""Plot the complete 32-core matrix against the matching C4 serial reference."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from remaining import read

root = Path(__file__).resolve().parent
data = [r for r in read(root/"speedup-serial.csv") if r["config"] in ("32x1","8x4")
        and int(r["runs"])>=5 and r["hosts"].startswith("polus-c4-ib")
        and "polus-c3-ib" in r["hosts"]]
plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,
                     "axes.spines.right":False,"figure.dpi":150})
for metric,title,file in (("speedup","Ускорение относительно wave_solver_serial на C4","speedup-serial.png"),
                          ("efficiency","Эффективность относительно wave_solver_serial на C4, 32 ядра","efficiency-serial.png")):
    fig,axes = plt.subplots(1,2,figsize=(10,4.6),layout="constrained")
    factor = 100 if metric=="efficiency" else 1
    for ax,kind,panel in zip(axes,("solve","full"),("Решение","Полное время")):
        for config,color,mark in (("32x1","#176488","o"),("8x4","#b6531d","s")):
            for length,label,style in ((1.,"1","-"),(3.141592653589793,"π","--")):
                group = sorted((r for r in data if r["config"]==config and float(r["length"])==length),
                               key=lambda r:int(r["n"]))
                ax.plot([int(r["n"]) for r in group],
                        [factor*float(r[metric+"_"+kind]) for r in group],
                        linestyle=style,color=color,marker=mark,label=f'{config.replace("x","×")}, L={label}')
        if kind=="full":
            ax.axhline(1 if metric=="speedup" else 100,color="#999999",ls=":",lw=1)
        ax.set(title=panel,xlabel="Интервалы по оси N",xticks=[128,256,512],
               ylabel="Эффективность, %" if metric=="efficiency" else "Ускорение, раз")
        ax.grid(axis="y",alpha=.25)
    axes[0].legend(loc="upper left",fontsize=9)
    fig.suptitle(title)
    fig.savefig(root/file)
