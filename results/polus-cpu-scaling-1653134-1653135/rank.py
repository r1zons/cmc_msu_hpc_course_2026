"""Use the rankfile's cores and bind one OpenMP worker to each of them."""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import socket
import sys

hosts, ranks, threads, placement, stage, solver = sys.argv[1:7]
hosts = hosts.split(",")
ranks, threads = int(ranks), int(threads)
rank = int(os.environ.get("OMPI_COMM_WORLD_RANK", "0"))
host = socket.gethostname().split(".")[0]
assert host == hosts[rank // (ranks // len(hosts))], (rank, host, hosts)
assert int(os.environ.get("OMPI_COMM_WORLD_SIZE", "1")) == ranks
cores = defaultdict(list)
for cpu in sorted(os.sched_getaffinity(0)):
    topo = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
    key = tuple(int((topo / field).read_text())
                for field in ("physical_package_id", "core_id"))
    cores[key].append(cpu)
expected = placement.split(",")[rank % (ranks // len(hosts))]
socket_counts = Counter(package for package, _ in cores)
assert len(cores) == threads and socket_counts == {
    package: count for package, count in enumerate(map(int, expected.split("+"))) if count
}, (rank, host, dict(cores), threads, expected)
locations = [(package, core, cpus) for (package, core), cpus in sorted(cores.items())]
os.environ.pop("GOMP_CPU_AFFINITY", None)
os.environ.update(OMP_NUM_THREADS=str(threads), OMP_DYNAMIC="FALSE",
                  OMP_PROC_BIND="close", OMP_DISPLAY_AFFINITY="FALSE")
if threads > 1:
    os.environ["OMP_PLACES"] = ",".join("{" + str(cpus[0]) + "}" for _, _, cpus in locations)
if stage == "placement":
    print("BIND " + json.dumps(dict(host=host, rank=rank, cores=locations)), flush=True)
    if threads > 1:
        os.environ.update(OMP_DISPLAY_AFFINITY="TRUE", OMP_AFFINITY_FORMAT=f"WAVE_AFF {rank} %n %A")
if stage == "transport" and rank in (0, ranks // 2):
    print("FABRIC", host, Path("/sys/class/infiniband/mlx5_0/ports/1/link_layer").read_text().strip(),
          flush=True)
    assert os.environ["OMPI_MCA_pml"] == "ucx"
    assert os.environ["UCX_TLS"] == "rc,self" and os.environ["UCX_NET_DEVICES"] == "mlx5_0:1"
os.execv(solver, [solver] + sys.argv[7:])
