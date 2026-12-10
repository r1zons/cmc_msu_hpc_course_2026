import os
import sys
from pathlib import Path


threads = int(sys.argv[1])
cores = set()
mask = sorted(os.sched_getaffinity(0))
for cpu in mask:
    topology = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
    socket = (topology / 'physical_package_id').read_text().strip()
    core = (topology / 'core_id').read_text().strip()
    cores.add((socket, core))
if len(cores) != 1 or len(mask) < threads:
    sys.exit(f'Expected one physical core with at least {threads} hardware threads, got {cores}, CPUs {mask}')
socket, core = cores.pop()
rank = os.environ['OMPI_COMM_WORLD_RANK']
cpus = ','.join(map(str, mask))
os.write(1, f'rank_binding={rank} socket={socket} core={core} cpus={cpus}\n'.encode())
os.execv(sys.argv[2], sys.argv[2:])
