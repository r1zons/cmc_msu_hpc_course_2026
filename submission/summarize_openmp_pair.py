"""Summarize paired Polus timings and verify each recorded CPU mask."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median


def summarize(run, reference):
    with (run / "runs.csv").open() as stream:
        groups = defaultdict(dict)
        for row in csv.DictReader(stream):
            key = row["threads"], row["places"], row["variant"]
            rep = int(row["rep"])
            assert rep not in groups[key], row
            prefix = run / f'{row["variant"]}.t{row["threads"]}.{row["places"]}.r{rep}'
            stdout = Path(f"{prefix}.stdout").read_text().splitlines()
            if "solver_variant=optimized_v2" not in stdout:
                raise ValueError(f"{prefix}: expected the optimized OpenMP executable")
            affinity = Path(f"{prefix}.affinity")
            masks = tuple(line.split()[-1] for line in affinity.read_text().splitlines()) if affinity.exists() else ()
            if len(masks) != int(row["threads"]):
                raise ValueError(f"{affinity}: got {len(masks)} tasks, expected {row['threads']}")
            assert float(row["solve_s"]) > 0 and float(row["process_s"]) >= float(row["solve_s"])
            groups[key][rep] = (float(row["solve_s"]), float(row["process_s"]), sorted(masks))
    for (threads, places, variant), rows in groups.items():
        assert set(rows) == set(range(1, 6)), (variant, threads, places, sorted(rows))
        solve, full, _ = zip(*[rows[rep] for rep in sorted(rows)])
        base = groups[threads, places, reference]
        paired = [100 * (rows[rep][0] / base[rep][0] - 1) for rep in sorted(rows)]
        masks_match = all(rows[rep][2] == base[rep][2] for rep in rows)
        print(f"{threads:>2} {places:>5} {variant:>16} solve_s={median(solve):.6f} "
              f"range={min(solve):.6f}–{max(solve):.6f} process_s={median(full):.2f} "
              f"pair_delta_pct={[round(value, 3) for value in paired]} masks_match={masks_match}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--reference", default="october")
    options = parser.parse_args()
    summarize(options.run, options.reference)
