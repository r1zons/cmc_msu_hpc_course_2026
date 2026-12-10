"""Record Linux physical-core affinity, then replace this process with the solver."""
import json
import os
from pathlib import Path
import socket
import sys

ranks = int(os.environ["OMPI_COMM_WORLD_SIZE"])
rank = int(os.environ["OMPI_COMM_WORLD_RANK"])
host = socket.gethostname().split(".")[0]
partner, stage, solver = sys.argv[1:4]
assert ranks == 32 and host == ("polus-c4-ib" if rank < 16 else partner), (host, rank)
cpus = sorted(os.sched_getaffinity(0))
cores = set()
for cpu in cpus:
    topology = Path("/sys/devices/system/cpu/cpu{}/topology".format(cpu))
    cores.add(tuple(int((topology / name).read_text())
                    for name in ("physical_package_id", "core_id")))
assert len(cores) == 1, (host, rank, cpus, cores)
if stage == "placement":
    package, core = next(iter(cores))
    print("BIND " + json.dumps(dict(host=host, rank=rank, socket=package,
                                    core=core, cpus=cpus)), flush=True)
if stage == "transport":
    if rank in (0, 16):
        for port in Path("/sys/class/infiniband/mlx5_0/ports/1").glob("link_layer"):
            print("FABRIC", host, port.read_text().strip(), flush=True)
    assert os.environ["OMPI_MCA_pml"] == "ucx"
    assert os.environ["UCX_TLS"] == "rc,self"
    assert os.environ["UCX_NET_DEVICES"] == "mlx5_0:1"
os.execv(solver, [solver] + sys.argv[4:])
