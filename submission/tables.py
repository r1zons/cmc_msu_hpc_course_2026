"""Generate LaTeX rows and plot coordinates from the bundled measurements."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev

DATA = Path(__file__).with_name("data")


def load(name):
    with (DATA / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def group(rows, *keys):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[key] for key in keys)].append(row)
    return result


def med(rows, key):
    return median(float(row[key]) for row in rows)


def table(name, rows):
    print("\\newcommand{\\" + name + "}{%")
    for row in rows:
        print(" & ".join(map(str, row)) + r" \\")
    print("}")


def number(value):
    return f"{value:.5g}"


def error(value):
    mantissa, power = f"{value:.3e}".split("e")
    return rf"$ {mantissa}\cdot 10^{{{int(power)}}} $"


def length(value):
    return "1" if float(value) == 1 else r"$\pi$"


def fields(rows, solve="solve_s", full="full_s"):
    return [len(rows), number(med(rows, solve)), number(med(rows, full)),
            error(max(float(r["error"]) for r in rows))]


def historical(rows):
    for (platform, mode, n, length_value), subset in sorted(
        group(rows, "platform", "mode", "n", "length").items(),
        key=lambda item: (item[0][0], item[0][1] != "mpi", int(item[0][2]), float(item[0][3]))
    ):
        q = "1" if mode == "mpi" else "4"
        series = group((r for r in subset if r["threads"] == q), "ranks")
        label = "MPI, $q=1$" if q == "1" else "Гибрид, $q=4$"
        rank_order = (1, 4, 8, 16, 32) if q == "1" else (1, 2, 4, 8)
        cells = [f"{number(med(series[str(p),], 'solve_s'))}" for p in rank_order]
        yield [platform, label, n, length(length_value), *cells, *(['--'] if q == "4" else [])]


def starling_comparison(history):
    if not (DATA / "starling-measurements.csv").exists():
        return []
    keys = ("ranks", "threads", "dims", "nodes", "hosts")
    def matches(row):
        return row["n"] == "512" and float(row["length"]) == 1 and row["steps"] == "20"

    old = group((r for r in history if r["platform"] == "Starling" and matches(r)), *keys)
    current = group((r for r in load("starling-measurements.csv") if matches(r)), *keys)
    reference = [r for r in load("starling-serial.csv") if matches(r)]
    result = []
    for (p, q, dims, nodes, hosts), rows in current.items():
        if (q == "1" and p not in ("1", "4", "8", "16", "32")) or (q != "1" and q != "4"):
            continue
        previous = old[p, q, dims, nodes, hosts]
        if len(rows) != 3 or len(previous) != 3:
            continue
        assert all(abs(float(r["final_time"]) - float(rows[0]["physical_final_time"])) < 1e-13 for r in previous)
        solve = med(rows, "solve_wall_seconds")
        speedup = med(reference, "solve_wall_seconds")/solve
        result.append([f"{p}×{q}", dims.replace("x", "×"), hosts, number(med(previous, "solve_s")),
                       number(solve), number(med(rows, "full_run_seconds")), number(speedup),
                       number(speedup/(int(p)*int(q)))])
    return result


def large_gpu_ratios(groups):
    modes = group((rows[0] for rows in groups.values() if rows[0]["n"] == "868"), "length")
    for (value,), representatives in modes.items():
        times = {r["mode"]: groups[r["mode"], r["n"], value, r["ranks"], r["threads"]]
                 for r in representatives}
        if not {"gpu1", "gpu2"}.issubset(times):
            continue
        for field, label in (("solve_s", "Решение"), ("full_s", "Процесс")):
            first, second = (med(times[key], field) for key in ("gpu1", "gpu2"))
            cpu = [key for key in ("openmp", "mpi", "hybrid2", "hybrid8") if key in times]
            fastest_cpu = min(cpu, key=lambda key: med(times[key], field))
            yield [length(value), label, number(first/second), fastest_cpu,
                   number(med(times[fastest_cpu], field)/min(first, second))]


def layer_experiments():
    paired = DATA / "openmp-two-layer-runs.csv"
    variants = {"october": "Октябрь O2", "october-o3": "Октябрь O3",
                "before": "До изменений O3", "error": "Только таблицы O3", "final": "Два слоя O3"}
    places = {"1": "1", "10-local": "10", "10-split": "5+5", "20": "20"}
    rows = []
    if paired.exists():
        pairs = group(load(paired.name), "placement", "variant")
        for place, kind in places.items():
            for variant, label in variants.items():
                runs = pairs.get((place, variant), [])
                if len(runs) != 5:
                    continue
                values = [[float(r[key]) for r in runs] for key in ("solve_s", "full_s")]
                rows.append([kind, label, *(f"{value:.5g}" for sample in values
                                            for value in (median(sample), 100*stdev(sample)/mean(sample))),
                             f'{med(runs, "peak_kib") / 1024:.1f}'])
    table("LayerOpenmp", rows)
    modes = {"serial": "Serial", "openmp": "OpenMP-20", "mpi": "MPI-20",
             "gpu1": "1 P100", "gpu2": "2 P100"}
    path = DATA / "polus-layers-two.csv"
    normal = [r for r in load(path.name) if r["detailed"] == "0"] if path.exists() else []
    batches = group(normal, "mode", "length", "job")
    baseline = {key[1]: rows for key, rows in batches.items() if key[0] == "serial" and len(rows) == 2}
    table("LayerLarge", ([job, modes[mode], length(l), *fields(runs)[1:],
                         number(med(baseline[l], "solve_s") / med(runs, "solve_s")) if l in baseline else "--"]
                        for mode in modes for (name, l, job), runs in batches.items()
                        if name == mode and len(runs) == 2))
    memory = DATA / "polus-two-layer-vram.csv"
    table("LayerMemory", ([r["job"], r["pci"], r["idle_mib"], r["peak_mib"]]
                          for r in load(memory.name)
                          if int(r["peak_mib"]) > int(r["idle_mib"])) if memory.exists() else [])


def main():
    layer_experiments()
    openmp = group(load("openmp-december.csv"), "n", "threads", "variant")
    table("OpenmpCV", (
        [n, threads, len(base), number(med(base, "solve_s")), number(med(opt, "solve_s")),
         f'{100*stdev(float(r["solve_s"]) for r in base)/mean(float(r["solve_s"]) for r in base):.3f}',
         f'{100*stdev(float(r["solve_s"]) for r in opt)/mean(float(r["solve_s"]) for r in opt):.3f}']
        for n in (128, 256, 512) for threads in (1, 4, 8, 10, 16, 20)
        for base, opt in [(openmp[str(n), str(threads), "baseline"], openmp[str(n), str(threads), "optimized"])]
    ))
    table("Convergence", ([r["n"], r"$\pi$" if "lpi" in r["id"] else "1", error(float(r["error"]))]
                          for r in sorted(load("fixed-tau.csv"), key=lambda r: ("lpi" in r["id"], int(r["n"])))))
    history = load("historical-mpi.csv")
    table("History", historical(history))
    table("StarlingCurrent", starling_comparison(history))
    flags = load("starling-flags-medians.csv") if (DATA / "starling-flags-medians.csv").exists() else []
    table("StarlingFlags", ([r["layout"].replace("-", r"\mbox{-}"), r["n"],
                            *[number(float(r[key])) for key in ("solve_O2_median_s", "solve_O3_median_s",
                                                                "full_O2_median_s", "full_O3_median_s")],
                            f'{float(r["solve_change_pct"]):+.2f}'] for r in flags))
    names = {"october": "Октябрь", "december": "6 декабря", "current": r"Текущая \texttt{-O3}",
             "final": r"С исправленным таймером \texttt{-O3}"}
    for path, macro in (("paired-1652683.csv", "PairedOriginal"), ("paired-corrected.csv", "PairedCorrected")):
        data = load(path) if (DATA / path).exists() else []
        table(macro, ([names[variant], threads, *fields(rows, full="process_s")]
                      for (threads, variant), rows in group((r for r in data if r["places"] == "cores"),
                                                           "threads", "variant").items()))
    final_pairs = group(load("paired-corrected.csv"), "threads", "rep") if (DATA / "paired-corrected.csv").exists() else {}
    deltas = []
    for (threads, rep), rows in final_pairs.items():
        builds = {r["variant"]: r for r in rows}
        october, final = builds["october"], builds["final"]
        milliseconds = [1000*(float(final[key])-float(october[key])) for key in ("solve_s", "process_s")]
        deltas.append([threads, rep, *(f"{value:+.3f}" for value in milliseconds)])
    table("PairedDeltas", deltas)
    gpu = group((r for r in load("gpu-runs.csv") if r["path"] == "pinned"), "n", "ranks")
    cpu = group(load("cpu-runs.csv"), "mode")
    table("GpuControlled", ([n, f"{ranks} P100", *fields(rows)] for (n, ranks), rows in gpu.items()))
    table("CpuControlled", ([mode[0], *fields(rows)] for mode, rows in cpu.items() if len(rows) == 5))
    phases = [(128, r) for r in load("phases.csv") if r["path"] == "pinned" and r["ranks"] == "2" and r["n"] == "128"]
    phases += [(512, r) for r in load("phases.csv") if r["path"] == "pinned" and r["ranks"] == "2" and r["n"] == "512"]
    phase_names = {"mpi_init":"MPI Init", "setup":"CUDA и декомпозиция", "allocation":"Выделение",
                   "zero_layers":"Обнуление", "initialization":"Начальное поле", "first_step":"Первый шаг",
                   "later_steps":"Остальные шаги", "pack_faces":"Упаковка", "d2h":"D2H",
                   "mpi_post":"Публикация MPI", "mpi_wait":"Ожидание MPI", "h2d":"H2D",
                   "unpack_faces":"Распаковка", "error_check":"Проверка ошибки", "cleanup":"Очистка",
                   "mpi_finalize":"MPI Finalize"}
    table("GpuPhases", ([label, *(number(1e3*float(r[key+"_s"])) for _, r in phases)]
                        for key, label in phase_names.items()))
    historic_large = load("near-capacity-1652614.csv")
    table("LargePilot", ([r["mode"], r["steps"], number(float(r["solve_seconds"])),
                          number(float(r["full_seconds"])), error(float(r["error"]))]
                         for r in historic_large))
    normal = [r for r in load("polus-current.csv") if r["detailed"] == "0"] if (DATA / "polus-current.csv").exists() else []
    groups = {k:v for k,v in group(normal, "mode", "n", "length", "ranks", "threads").items() if len(v) == 2}
    serial = {(n,l):v for (mode,n,l,p,q),v in groups.items() if mode in ("serial","serial-grid")}
    control_ratios = []
    for (n, ranks), rows in gpu.items():
        baseline = serial.get((n, "1.0"))
        if baseline:
            solve_speedup = med(baseline, "solve_s") / med(rows, "solve_s")
            full_speedup = med(baseline, "full_s") / med(rows, "full_s")
            control_ratios.append([n, ranks, number(med(baseline, "solve_s")), number(med(baseline, "full_s")),
                                   number(solve_speedup), number(solve_speedup/int(ranks)), number(full_speedup)])
    table("GpuSerialReference", control_ratios)
    table("PolusCurrent", ([mode, n, length(l), f"{p}×{q}" if q != "0" else p, *fields(rows),
                             number(med(serial[n,l],"solve_s")/med(rows,"solve_s"))
                             if (n,l) in serial and mode not in ("mpi-32", "hybrid-8x4") else "--"]
                           for (mode,n,l,p,q),rows in sorted(groups.items(), key=lambda x:(int(x[0][1]),float(x[0][2]),x[0][0],int(x[0][3])))))
    table("LargeGpuRatios", large_gpu_ratios(groups))
    memory = load("polus-memory.csv") if (DATA / "polus-memory.csv").exists() else []
    table("GpuMemory", ([r["job"], r["device"], r["pci"], r["used_bytes"],
                         r["free_bytes"], r["total_bytes"]] for r in memory))
    point_names = {"serial":"Serial","openmp":"OpenMP","mpi":"MPI","hybrid2":"Hybrid","gpu1":"1 P100","gpu2":"2 P100"}
    counts = {"serial":1,"openmp":20,"mpi":20,"hybrid2":20,"gpu1":1,"gpu2":2}
    phase_path = "polus-current-phases.csv"
    large_phases = {mode: {r["phase"]: float(r["seconds"]) for r in subset}
                    for (mode,), subset in group((r for r in load(phase_path) if r["n"] == "868"
                                                  and float(r["length"]) == 1), "mode").items()
                    } if (DATA / phase_path).exists() else {}
    phase_modes = [key for key in point_names if key in large_phases]
    print(r"\newcommand{\LargePhaseCount}{" + str(len(phase_modes)) + "}")
    print(r"\newcommand{\LargePhaseHeader}{" + " & ".join(["Фаза", *(point_names[m] for m in phase_modes)]) + r" \\}")
    table("LargePhases", (["Подготовка" if key == "setup" else label,
                           *(number(large_phases[m][key+"_seconds"])
                                   if key+"_seconds" in large_phases[m] else "--" for m in phase_modes)]
                         for key, label in phase_names.items()) if phase_modes else [])
    large = {mode:med(rows,"solve_s") for (mode,n,l,_,_),rows in groups.items() if n=="868" and float(l)==1}
    full_plot = "serial" in large and len(large) > 1
    if not full_plot:
        large = {r["mode"]:float(r["solve_seconds"]) for r in historic_large}
        large["openmp"] = large.pop("openmp-opt")
        large["mpi"] = large.pop("mpi20")
    coords = [(point_names[k],large["serial"]/large[k],large["serial"]/large[k]/counts[k])
              for k in point_names if k in large]
    symbol_list = ",".join(name for name,_,_ in coords)
    print(r"\newcommand{\PlotModes}{" + symbol_list + "}")
    for column,command in ((1,"PlotSpeedup"),(2,"PlotEfficiency")):
        print("\\newcommand{\\"+command+"}{"+ " ".join(f"({r[0]},{r[column]:.7g})" for r in coords) + "}")
    print(r"\newcommand{\PlotSeries}{" + ("текущая серия, два повтора" if full_plot else "пилот 1652614, один повтор") + "}")


if __name__ == "__main__":
    main()
