import csv
from pathlib import Path
import subprocess
from collect import read


def save(path, rows):
    with Path(path).open("x", newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


validated={row["measurement_id"] for row in read("before-resume/raw.csv")}
with Path("standard-resume.tsv").open("x", buffering=1) as journal:
    journal.write("phase\tlayout\tjob\tmanifest\n")
    for item in read("standard.tsv","\t"):
        name, prior = item["layout"], item["job"]
        rows=read(item["manifest"])
        recovered=[row for row in rows if row["measurement_id"] in validated]
        missing=[row for row in rows if row["measurement_id"] not in validated]
        if recovered:
            path=f"layouts/{name}-recovered.csv"
            save(path,recovered)
            journal.write(f"standard\t{name}\t{prior}\t{path}\n")
        if not missing:
            continue
        layout=f"{name}-retry"
        path=f"layouts/{layout}.csv"
        save(path,missing)
        nodes,ranks,threads=(int(rows[0][key]) for key in ("nodes","ranks","threads"))
        portable=nodes==1
        if not portable:
            (Path("tasks")/layout).write_text("".join(f"{i}\n" for i in range(len(missing))))
        job=subprocess.check_output(
            ["sbatch","--parsable","--partition=high","--exclusive","--mem=32G","--time=00:12:00",
             f"--nodes={nodes}",f"--nodelist={'pg5' if portable else 'pg5,pg6'}",
             f"--ntasks={ranks}",f"--ntasks-per-node={ranks//nodes}",f"--cpus-per-task={threads}",
             "--hint=nomultithread","--distribution=block:block",f"--job-name=wave-retry-{name}",
             "--output=logs/grid.%j.out","--error=logs/grid.%j.err",
             "grid-serial.sh" if portable else "grid-batch.sh",path if portable else layout],
            text=True).strip().split(";")[0]
        assert job.isdigit(), job
        journal.write(f"standard\t{name}\t{job}\t{path}\n")
        print(name,job,len(missing),flush=True)
