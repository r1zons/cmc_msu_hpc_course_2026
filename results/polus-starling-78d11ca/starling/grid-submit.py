import csv
from itertools import product
from pathlib import Path
import subprocess
import sys

LAYOUTS = {"r64-t1": "4x4x4", "r32-t2": "4x4x2", "r16-t4": "4x2x2",
           "r8-t8":"2x2x2", "r4-t16":"2x2x1", "r96-t1":"6x4x4", "r24-t4":"4x3x2"}
FIELDS = "measurement_id ranks threads dims nodes n length steps cfl repetition detailed".split()
LENGTHS = ("1", "3.1415926535897931")


def submit(phase, n_large=0, k_large=0, winners=()):
    if phase == "standard":
        names = ("serial", *list(LAYOUTS)[:5])
        problems = list(product((128,256,512), LENGTHS, (20,)))
    elif phase == "large":
        names = ("serial", "r64-t1", *dict.fromkeys((*winners, "r16-t4")))
        problems = list(product((n_large,), LENGTHS, (k_large,)))
    elif phase == "96":
        names = ("r96-t1","r24-t4")
        problems = [(512, "1", 20), (n_large, "1", k_large)]
    else:
        raise ValueError(phase)
    Path("tasks").mkdir(exist_ok=True)
    with Path(f"{phase}.tsv").open("x", buffering=1) as journal:
        journal.write("phase\tlayout\tjob\tmanifest\n")
        for name in names:
            portable = name == "serial"
            ranks, threads = (1,1) if portable else tuple(int(v[1:]) for v in name.split("-"))
            nodes = 1 if portable else 2
            dims = LAYOUTS.get(name, "1x1x1")
            tag = f"layouts/{phase}-{name}.csv"
            runner = "grid-serial.sh" if portable else "grid-batch.sh"
            rows = []
            for n, length, steps in problems:
                count = 5 if phase=="standard" and not portable and n==512 and length=="1" else 3
                for rep in range(1, count+2):
                    rows.append((f"{phase}-{name}-n{n}-l{length}-r{rep}", ranks, threads, dims, nodes,
                                 n, length, steps, 0.5, rep, int(rep>count)))
            with (Path(tag).open("x", newline="")) as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(FIELDS)
                writer.writerows(rows)
            layout = Path(tag).stem.removeprefix(phase+"-")
            if not portable:
                # The repository launcher indexes CSV rows using the array index.
                target = Path("layouts") / f"{layout}.csv"
                if phase != "standard":
                    # Separate job names and files for layouts reused on larger grids.
                    layout += f"-{phase}"
                    target = Path("layouts") / f"{layout}.csv"
                target.write_bytes(Path(tag).read_bytes())
                (Path("tasks")/layout).write_text("".join(f"{i}\n" for i in range(len(rows))))
            job = subprocess.check_output([
                "sbatch","--parsable","--partition=high","--exclusive","--mem=32G",
                "--time=00:28:00" if portable and phase!="standard" else "--time=00:12:00",
                f"--nodes={nodes}",f"--nodelist={'pg5' if portable else 'pg5,pg6'}",
                f"--ntasks={ranks}",f"--ntasks-per-node={ranks//nodes}",f"--cpus-per-task={threads}",
                "--hint=nomultithread","--distribution=block:block",f"--job-name=wave-{phase}-{name}",
                "--output=logs/grid.%j.out","--error=logs/grid.%j.err",runner,tag if portable else layout],
                text=True).strip().split(";")[0]
            assert job.isdigit(), job
            journal.write(f"{phase}\t{name}\t{job}\t{tag}\n")
            print(phase, name, job, flush=True)


if __name__ == "__main__":
    phase, *args = sys.argv[1:]
    submit(phase, *(int(v) for v in args[:2]), winners=args[2:])
