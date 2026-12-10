import json
import os
from pathlib import Path
import socket
import sys


def physical_cores(affinity):
    cores = {}
    for cpu in affinity:
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        core = tuple(int((topology / field).read_text())
                     for field in ("physical_package_id", "core_id"))
        cores.setdefault(core, []).append(cpu)
    return cores


def smt_mask(cores):
    selected = {}
    for package in (0, 1):
        socket_cores = sorted(core for core in cores if core[0] == package)
        if len(socket_cores) != 24 or any(len(cores[core]) != 2 for core in socket_cores):
            raise ValueError(f"SMT64 needs access to 24 cores with SMT2 on socket {package}")
        for index, core in enumerate(socket_cores):
            selected[core] = cores[core][:2 if index < 8 else 1]
    return selected


def bind(prefix, program):
    threads = int(os.environ["OMP_NUM_THREADS"])
    local_rank = int(os.environ["SLURM_LOCALID"])
    host = socket.gethostname().split(".")[0]
    rank = int(os.environ["SLURM_PROCID"])
    expected_host = "pg5" if rank < int(os.environ["STARLING_RANKS_PER_NODE"]) else "pg6"
    if host != expected_host:
        raise SystemExit(f"rank {rank}: expected {expected_host}, got {host}")
    affinity = sorted(os.sched_getaffinity(0))
    cores = physical_cores(affinity)
    if os.environ.get("STARLING_SMT64") == "1":
        if (rank, local_rank, host, threads) != (0, 0, "pg5", 64):
            raise ValueError("SMT64 requires one 64-thread rank on pg5")
        selected = smt_mask(cores)
    else:
        socket_cores = sorted(core for core in cores if core[0] == local_rank % 2)
        offset = local_rank // 2 * threads
        if len(socket_cores) != 24 or offset + threads > 24:
            raise SystemExit(f"rank {rank}: expected whole socket in exclusive allocation; mask={affinity}")
        selected = {core: cores[core][:1] for core in socket_cores[offset:offset + threads]}
    cpus = [cpu for siblings in selected.values() for cpu in siblings]
    os.sched_setaffinity(0, cpus)
    if os.sched_getaffinity(0) != set(cpus):
        raise SystemExit(f"rank {rank}: requested affinity not applied")
    binding = dict(host=host, local_rank=local_rank, cores=list(selected), cpus=cpus)
    if threads == 64:
        binding["siblings"] = list(selected.values())
    with open(f"{prefix}.rank{rank}.json", "x") as output:
        json.dump(binding, output)
    if threads > 1 and os.environ.get("WAVE_CHECK_WORKERS") == "1":
        os.environ["OMP_AFFINITY_FORMAT"] = "wave-worker %n %A"
        fd = os.open(f"{prefix}.rank{rank}.err", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        os.dup2(fd, 2)
        os.close(fd)
    os.execv(program[0], program)


def check_bindings(prefix, ranks, threads, nodes):
    prefix = Path(prefix)
    if len(list(prefix.parent.glob(f"{prefix.name}.rank*.json"))) != ranks:
        raise ValueError(f"{prefix}: incorrect number of rank records")
    hosts = ("pg5",) if nodes == 1 else ("pg5", "pg6")
    per_host = (ranks + nodes - 1) // nodes
    rank_hosts = []
    used = set()
    for rank in range(ranks):
        binding = json.loads(Path(f"{prefix}.rank{rank}.json").read_text())
        host, local = hosts[rank // per_host], rank % per_host
        keys = {(host, *core) for core in binding["cores"]}
        first_cpu = local % 2 * 24 + local // 2 * threads
        expected_cpus = list(range(first_cpu, first_cpu + threads))
        if ((binding["host"], binding["local_rank"]) != (host, local)
                or sorted(binding["cpus"]) != expected_cpus
                or len(binding["cores"]) != threads or len(keys) != threads
                or keys & used or {key[1] for key in keys} != {local % 2}):
            raise ValueError(f"{prefix}: incorrect placement at rank {rank}: {binding}")
        used.update(keys)
        rank_hosts.append(host)
    if set(rank_hosts) != set(hosts):
        raise ValueError(f"{prefix}: expected ranks on all allocated nodes")
    return rank_hosts


def check(prefix, ranks, threads, nodes):
    hosts = check_bindings(prefix, ranks, threads, nodes)
    data = dict(line.split("=", 1) for line in Path(f"{prefix}.stdout").read_text().splitlines()
                if "=" in line and not line.startswith("timing_rank="))
    if (data.get("mpi_ranks"), data.get("openmp_threads"), data.get("boundary_check")) != (
            str(ranks), str(threads), "passed"):
        raise SystemExit(f"wrong solver layout or boundary check: {data}")
    if data["hosts"].split(",") != hosts:
        raise SystemExit(f"wrong MPI rank order: {data['hosts']}")
    if "/pilot." in prefix and data.get("halo_check") != "passed":
        raise SystemExit("pilot halo check missing")


if __name__ == "__main__":
    if sys.argv[1] == "--check":
        check(sys.argv[2], *map(int, sys.argv[3:]))
    else:
        bind(sys.argv[1], sys.argv[2:])
