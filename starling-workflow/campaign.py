import csv
import fcntl
from collections import Counter
from pathlib import Path
import subprocess
import sys

from collect import accounting, entries, layout, pilot_rows, read, require, validated_rows, verify_pilots


FIELDS = ("measurement_id", "ranks", "threads", "dims", "nodes",
          "n", "length", "steps", "cfl", "repetition")
PRIORITY = [(1, 1), (4, 1), (8, 1), (16, 1), (32, 1),
            (1, 4), (2, 4), (4, 4), (8, 4)]


def write_csv(path, fields, rows):
    with path.open("x", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(fields)
        writer.writerows(rows)


def prepare(source):
    with open(source, newline="") as data:
        layouts = {}
        for row in csv.DictReader(data):
            key = int(row["ranks"]), int(row["threads"])
            placement = row["dims"], int(row["expected_nodes"])
            if layouts.setdefault(key, placement) != placement:
                raise ValueError(f"inconsistent historical layout for {key}")
    expected = {(ranks, cores // ranks)
                for cores in (1, 2, 4, 8, 16, 32)
                for ranks in (1, 2, 4, 8, 16, 32) if cores % ranks == 0 and cores // ranks <= 16}
    expected.update((ranks, 10) for ranks in range(1, 5))
    assert len(expected) == 24 and set(layouts) == expected
    Path("layouts").mkdir()
    Path("logs").mkdir(exist_ok=True)
    matrix = []
    jobs = []
    for ranks, threads in PRIORITY + sorted(expected - set(PRIORITY)):
        dims, nodes = layouts[ranks, threads]
        assert nodes == (2 if ranks * threads > 20 else 1)
        name = f"r{ranks}-t{threads}"
        rows = [(f"starling-{name}-n{n}-l{label}-rep{rep}", ranks, threads, dims, nodes,
                 n, length, 20, "0.5", rep)
                for n in (128, 256, 512)
                for label, length in (("1", "1"), ("pi", "3.1415926535897931"))
                for rep in range(1, 4)]
        write_csv(Path(f"layouts/{name}.csv"), FIELDS, rows)
        jobs.append((name, ranks, threads, nodes))
        matrix.extend(rows)
    assert len(matrix) == len({row[0] for row in matrix}) == 432
    write_csv(Path("manifest.csv"), FIELDS, matrix)
    write_csv(Path("arrays.csv"), ("layout", "ranks", "threads", "nodes"), jobs)


def submit_command(cmd):
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    job = result.stdout.strip().split(";")[0]
    if result.returncode or not job.isdigit():
        raise SystemExit(f"submission uncertain: {result.stderr or result.stdout}")
    return job


def submit_array(row, indices, previous):
    name = row["layout"]
    ranks, threads, nodes = (int(row[key]) for key in ("ranks", "threads", "nodes"))
    hosts = "pg5" if nodes == 1 else "pg5,pg6"
    cmd = ["sbatch", "--parsable", "--partition=high", "--exclusive", "--mem=12G",
           "--time=00:10:00", f"--nodes={nodes}", f"--ntasks={ranks}", f"--nodelist={hosts}",
           f"--ntasks-per-node={(ranks+nodes-1)//nodes}", f"--cpus-per-task={threads}",
           "--hint=nomultithread", "--distribution=block:block", f"--array={indices}%2",
           f"--job-name=wave-{name}", "--output=logs/%A_%a.out", "--error=logs/%A_%a.err"]
    if previous:
        cmd.append(f"--dependency=afterany:{previous}")
    return submit_command(cmd + ["job.sh", name])


def retry_indices(submissions):
    require(submissions, "submit the initial arrays first")
    account = accounting([row["array_job_id"] for row in submissions])
    valid, _ = validated_rows(account, submissions)
    finished = {"BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED",
                "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED", "REVOKED", "TIMEOUT"}
    attempted = {}
    for task, row in entries(submissions):
        attempted.setdefault(row["measurement_id"], []).append(task)
    retries = {}
    for descriptor in read("arrays.csv"):
        name = descriptor["layout"]
        indices = []
        for index, row in enumerate(layout(name)):
            identifier = row["measurement_id"]
            tasks = attempted.get(identifier, ())
            if identifier not in valid and tasks and all(
                    account.get(task, {}).get("State", "").split(" by ")[0] in finished for task in tasks):
                indices.append(str(index))
        if indices:
            retries[name] = ",".join(indices)
    return retries


def submit(action, ids=()):
    pilots = pilot_rows()
    pilot_ids = {row["layout"]: row["job_id"] for row in pilots}
    if ids:
        require(list(ids) == [pilot_ids["2x10"], pilot_ids["3x10"]], "pilot IDs differ from the ledger")
    verify_pilots(accounting(pilot_ids.values()), pilots)
    path = Path("submissions.csv")
    with Path("submission.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        submissions = read(path) if path.exists() else []
        pending = Counter((row["layout"], row["task_ids"]) for row in submissions
                          if row["status"] == "submitting")
        settled = Counter((row["layout"], row["task_ids"]) for row in submissions
                          if row["status"] == "submitted")
        require(all(count <= settled[key] for key, count in pending.items()),
                "unconfirmed submission; reconcile the ledger against Slurm before continuing")
        submissions = [row for row in submissions if row["status"] == "submitted"]
        previous = submissions[-1]["array_job_id"] if submissions else None
        if action == "retry":
            planned = retry_indices(submissions)
        else:
            submitted = {row["layout"] for row in submissions}
            planned = {row["layout"]: "0-17" for row in read("arrays.csv") if row["layout"] not in submitted}
        if not planned:
            print("no eligible array tasks")
            return
        with path.open("a", newline="") as stream:
            writer = csv.writer(stream)
            if not submissions:
                writer.writerow(("layout", "array_job_id", "task_ids", "status"))
            for row in read("arrays.csv"):
                name = row["layout"]
                if name not in planned:
                    continue
                indices = planned[name]
                writer.writerow((name, "", indices, "submitting"))
                stream.flush()
                previous = submit_array(row, indices, previous)
                writer.writerow((name, previous, indices, "submitted"))
                stream.flush()
                print(name, previous, indices, flush=True)


def submit_serial():
    with Path("serial-job-id.txt").open("x") as ledger:
        job = submit_command([
            "sbatch", "--parsable", "--partition=high", "--exclusive", "--mem=12G", "--time=00:10:00",
            "--nodes=1", "--ntasks=1", "--cpus-per-task=1", "--nodelist=pg5", "--hint=nomultithread",
            "--job-name=wave-serial-reference", "--output=logs/serial.%j.out",
            "--error=logs/serial.%j.err", "serial.sh"])
        ledger.write(job + "\n")
    print("serial", job)


if __name__ == "__main__":
    action, *args = sys.argv[1:]
    if action == "prepare" and len(args) == 1:
        prepare(args[0])
    elif action == "submit" and len(args) == 2:
        submit(action, args)
    elif action == "retry" and not args:
        submit(action)
    elif action == "serial" and not args:
        submit_serial()
    else:
        raise SystemExit("campaign.py prepare POLUS_CSV | submit SINGLE_PILOT MULTI_PILOT | retry | serial")
