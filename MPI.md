# MPI and hybrid MPI+OpenMP wave solver

Both MPI modes use a 3D Cartesian block
decomposition of the interior nodes and six face halo exchanges. Local blocks
may have uneven extents. The last array axis is contiguous. Nonblocking face
transfers use committed subarray datatypes. Each step exchanges halos, updates
the stencil, then swaps the two layer pointers. MPI calls stay outside
OpenMP regions under `MPI_THREAD_FUNNELED`; updates use static plane work
sharing and SIMD along rows. The global elapsed time includes exchanges and
updates, with the maximum rank time reported. Numerical source files and this
communication architecture are unchanged by the benchmark infrastructure.

`make mpi-pure` собирает `build/wave_solver_mpi_pure` без OpenMP.
`make hybrid` и прежняя цель `make mpi` собирают `build/wave_solver_mpi`
с OpenMP. `run.sh mpi` выбирает `wave_solver_mpi_pure`, а `run.sh hybrid`
выбирает `wave_solver_mpi`. Путь можно переопределить через `MPI_SOLVER`.

```sh
make mpi-pure hybrid
./run.sh mpi --ranks 2 \
  --n 8 --lx 1 --ly 1.3 --lz 2 --steps 5 --time 0.05 --dims 2x1x1 --verify
```

При `--verify` проверяются обмен маркерами через halo, физические границы,
дискретное решение на последнем слое и максимальная ошибка относительно
аналитического решения на каждом шаге. В `step_verification_seconds`
записывается максимальная по рангам сумма длительностей пошаговых проверок
с их редукциями. `solve_wall_seconds` берёт максимум времени решения
по рангам после вычета этой работы на каждом ранге.

Сборка и просмотр команды запуска на ПОЛЮСе:

```sh
source scripts/polus/config.sh
polus_cpu_env
source scripts/polus/mpi_env.sh
make mpi-pure hybrid
./run.sh mpi --ranks 4 --n 128 --length pi --steps 20 --cfl 0.5 --dims 2x2x1 --dry-run
./run.sh hybrid --ranks 2 --threads 4 --n 128 --length 1 --steps 20 --cfl 0.5 --dry-run
```

`run.sh` also accepts `MPIEXEC`, `MPI_SOLVER`, `MPI_HOSTFILE`, `MPI_MAP_BY`,
`OMP_PLACES` and `OMP_PROC_BIND` from the environment. `--length` sets all three
axis lengths, and an explicit `--lx`, `--ly`, or `--lz` overrides that axis.
Choose either `--time` or `--cfl`. The launcher validates positive rank/thread
counts, rejects more than one thread for pure MPI, prints the full
launcher command for `--dry-run`, and checks rank-thread slots against an LSF
allocation when inside a job. Cluster settings stay in `scripts/polus/`.

Для двухузловых заданий CPU сценарии ПОЛЮСа вызывают `polus_mpi_ucx` из
`scripts/polus/config.sh`. Профиль экспортирует `OMPI_MCA_pml=ucx`,
`UCX_TLS=rc,self` и `UCX_NET_DEVICES=mlx5_0:1`. При ручном запуске из
двухузлового выделения вызовите `polus_mpi_ucx` перед `run.sh`.

Отдельная проверка 1655334 на C4+C3 подтвердила выбор PML UCX на обоих
рангах и обмен через InfiniBand `mlx5_0:1`. Диагностика 1655289 показала,
что OpenFabrics предупреждает при инициализации BTL `openib`, в том
числе при успешном выборе PML UCX.

## Frozen campaign protocol

The campaign contains 54 configurations with 10 independently ordered rounds:

| Mode | N | L | Ranks | Threads per rank | Rows |
|---|---|---|---|---:|---:|
| MPI | 128, 256, 512 | 1, pi | 1, 4, 8, 16, 32 | 1 | 300 |
| Hybrid | 128, 256, 512 | 1, pi | 1, 2, 4, 8 | 4 | 240 |

Each row runs 20 steps at CFL fraction 0.5. Here `N` is the number of
intervals on each axis. For the cubic domain the physical final time is
`T = 20 * 0.5 / sqrt(3 * (N/L)^2)`. This gives the same mathematical problem
for every rank/thread layout. The recorded balanced Cartesian grids are
`1x1x1`, `2x1x1`, `2x2x1`, `2x2x2`, `4x2x2`, and `4x4x2` for 1, 2, 4, 8,
16, and 32 ranks respectively. Axis permutations are accepted by the analyzer.

The rank/thread layouts request one node up to 16 slots and two nodes above
16 slots. The two-node rows request 16 slots per node. The job checks the real
LSF allocation before launch; the expected node count is a manifest value,
not an assumption that a specific host remains available. The configured
16-slot value comes from the earlier Polus verification. Confirm it and the
queue's current limits before preparing a campaign. `config.sh` and
`PROTOCOL['slots_per_node']` must agree; submission checks the actual
allocation and stops if it differs.

## Prepare and freeze

Create a new destination for every campaign. Preparation refuses an existing
directory and never calls LSF:

```sh
campaign="results/polus/mpi-campaigns/$(date -u +%Y%m%dT%H%M%SZ)"
python3 scripts/mpi_campaign.py prepare "$campaign" --seed 20261114
```

The seed determines the order of configurations in each round. IDs are unique
and encode the configuration and repetition, so order changes do not change an
ID. The 540-row
`manifest.csv` is authoritative. Its columns identify mode, N, L, steps,
physical time, CFL, ranks, threads, Cartesian dimensions, repetition, expected
nodes, slots and hosts. `submissions.csv` tracks each ID as it moves through
submission. `jobs/`, `logs/`, `measurements/`, `analysis/`, and `bin/` are
created empty (except a brief `jobs/README.txt`).

On the Polus build host, initialize and build with the configured toolchain:

```sh
source scripts/polus/config.sh
polus_cpu_env
source scripts/polus/mpi_env.sh
make optimized mpi-pure hybrid
```

Then freeze the built binaries and provenance into the chosen campaign. This
refuses to overwrite a non-empty `bin/` and copies the pure MPI and hybrid
solvers and the optimized V1 reference. It records checksums and the build options embedded in
each binary, and the MPI wrapper and launcher versions on the freeze host:

```sh
bash scripts/freeze_mpi_campaign.sh "$campaign"
cat "$campaign/bin/build-and-runtime.txt"
```

The script freezes existing build outputs; it does not claim a build occurred
if any executable is missing. Keep the campaign directory and binaries
unchanged after the first submission.

## Inspect and submit deliberately

Inspect the entire plan without submitting:

```sh
python3 scripts/mpi_campaign_submit.py "$campaign" --plan
```

For example, inspect the first round, then submit a small selection with both
job-count and slot-count caps. This command performs the submissions, so run it
only as the separately authorized POLUS execution step:

```sh
POLUS_SUBMISSION_HOST=1 python3 scripts/mpi_campaign_submit.py "$campaign" --submit-batch \
  --repetition 1 --ids mpi-n128-l1-r1-t1-rep01,mpi-n128-l1-r4-t1-rep01,mpi-n128-l1-r8-t1-rep01,mpi-n128-l1-r16-t1-rep01 \
  --max-jobs 4 --max-slots 32
```

One explicit measurement can be submitted with `--submit-one ID --max-jobs 1
--max-slots SLOTS`. A local preview of that same action adds `--dry-run`; it
prints the `bsub` arguments and generated per-job script without invoking
`bsub`. The submission helper requires an explicit submit action, refuses
selections over either cap, records a `submitting` state before calling LSF,
and blocks possible duplicate submissions. Each LSF job uses `-x`, requests
the slots in the manifest, uses a single host up to 16 slots, or
`span[ptile=16]` for 32 slots. It does not pin a multi-node job to a named host.
At runtime it checks the actual host/slot allocation and rejects unexpected
layouts or oversubscription before running the solver.

If submission stops around the `bsub` response, leave the row blocked and
reconcile first. Check `bjobs` and `bhist` for that measurement ID. Then record
the observed outcome explicitly:

```sh
python3 scripts/mpi_campaign_submit.py "$campaign" --resolve mpi-n128-l1-r1-t1-rep01 \
  --outcome submitted --job-id JOB_ID
# or, only after confirming there is no corresponding job:
python3 scripts/mpi_campaign_submit.py "$campaign" --resolve mpi-n128-l1-r1-t1-rep01 --outcome not-found
```

If a submitted job ended unsuccessfully, use `not-found` only after confirming
the job is finished and there is no valid measurement row. Only a confirmed
`not-found` state can be submitted again. Preserve LSF stdout/stderr logs and
the per-measurement raw solver stdout. The result row
records actual solver parameters, job ID, queue, allocated hosts/slots,
hostname, timestamps, MPI library, runtime environment, and timing/error.

## Analyze results

Run the analyzer at any point, including after an interrupted campaign:

```sh
python3 scripts/analyze_mpi.py "$campaign"
cat "$campaign/analysis/validation.txt"
cat "$campaign/analysis/summary.csv"
```

It compares each recorded measurement with the manifest and reports missing,
failed, malformed, duplicate, unexpected, parameter-mismatched, and
numerically incorrect rows. The report labels partial campaigns incomplete.
Statistics use only valid rows and include min, max, mean, median, sample
standard deviation, coefficient of variation, valid repetition count,
speedup, and efficiency. MPI baselines use 1 rank × 1 thread; hybrid baselines
use 1 rank × 4 threads. Speedup is the ratio of matching baseline and result
median times. Missing baselines leave speedup/efficiency blank. The summary
keeps expected node count in each group so single-node and two-node data are
distinguishable. Hybrid efficiency is relative to the one-rank, four-thread
hybrid baseline; it is not efficiency relative to a single CPU core.

## Local validation and Polus follow-up

Infrastructure tests use synthetic rows only; they do not represent measured
performance. Run them with:

```sh
python3 tests/test_mpi_campaign.py
bash -n run.sh
bash -n scripts/freeze_mpi_campaign.sh
bash -n scripts/polus/mpi_campaign_job.lsf
python3 -m py_compile scripts/mpi_campaign.py scripts/mpi_campaign_submit.py \
  scripts/mpi_campaign_record.py scripts/analyze_mpi.py
git diff --check
```

The available local checks validate protocol generation, deterministic order,
statistics, validation failures, non-overwrite behavior and submission dry
runs. MPI compilation, LSF allocation behavior, host placement and all real
performance data require a later Polus phase. Do not treat synthetic records
as experimental evidence. Prior Polus verification and its measured examples
remain in [MPI_VERIFICATION.md](MPI_VERIFICATION.md); those are earlier
single-run results, not this 540-measurement campaign.

For another cluster, keep the campaign manifest and analyzer, then adapt the
LSF template, queue/time limits, slot topology and environment initialization
in `scripts/polus/`. Keep the same solver parameters and record actual
allocation metadata. This repository does not provide a non-LSF scheduler
submission implementation.

## Polus verification, 2026-11-14

An isolated checkout at `~/wave-infra-verify.KQHZrlgb` was built with GCC
13.4.0, Open MPI 4.0.2 and POWER8 flags. The frozen MPI and optimized V1
binaries have SHA-256 hashes `444b3f1bb5134a516942907482d888ee9005e5e9113d74e5f2c655042768433d`
and `033355d634a5a4ea31e8dd5603aa1c647bd0e25dea7043a072ec471222c544b2`, respectively.
`short` was open with a 30-minute limit. Job 1618669 passed 15 single-node
correctness cases; job 1618665 passed both two-node cases using 16 slots each
on c2 and c3. The OpenFabrics `mlx5_0` initialization warning occurred;
the actual inter-node transport requires a separate diagnostic result. The
diagnostic job 1618675 remained pending for an exclusive two-node allocation
and was cancelled; it did not execute.

Measurement jobs 1618666–1618668 failed while converting output because the
job selected an old system Python; job 1618670 succeeded after selecting the
configured Python. Its partial campaign had one valid row out of 540. The
failed jobs' raw output is retained in the isolated campaign. Correctness job
1618664 initially failed because it expected the old build metadata filename.
Both causes have been fixed locally. The four-measurement allowance was
exhausted, so a successful multi-rank and hybrid end-to-end campaign record,
and speedup from real campaign records, remain unverified. Do not launch the
full campaign until those checks and the transport diagnosis are complete.

## Follow-up preflight on Polus

An independent checkout at `~/wave-preflight.rTNQRzTu` rebuilt binaries with
the same hashes recorded above. Jobs 1618676–1618679 completed the four
N=128, L=1 MPI and hybrid campaign measurements. All four records passed
manifest and numerical checks. The analyzer reported `valid=4` and an
incomplete 540-row campaign; the 536 other measurements were missing. The
single-sample MPI and hybrid speedups were 3.9071 and 3.2846 respectively;
these are smoke checks, not scaling results.

Diagnostic job 1618680 ran two ranks on c2 and c3. Its verbose log shows that
Open MPI's `openib` and `uct` BTLs failed initialization, while the `tcp` BTL
initialized. The run completed and `mlx5_0` again raised the OpenFabrics
warning. This is evidence consistent with TCP fallback, but the log does not
establish the selected PML, actual data path or network interface. The cause of
device initialization failure and any use of RDMA remain unresolved. TCP
results should not be presented as directly comparable to measurements on a
verified RDMA transport. Resolve the transport before interpreting two-node
performance or launching the full campaign.

The follow-up also moved every LSF-side Python invocation to the configured
interpreter and excluded duplicate measurement IDs from valid statistics.
The four real records were reanalyzed successfully after the latter change;
synthetic local tests cover duplicate rejection.

## Inter-node transport diagnosis

Result: **UNRESOLVED**. Jobs 1618693 and 1618694 used exclusive allocations
of 16 slots each on c2 and c3 in `short`, with a five-minute limit.
Both collected node inventory but exited before the payload test: the first
hit an empty Bash array under `nounset`, and the second found no `strace`
in the compute job's PATH. The login node's `strace` is not evidence of
compute-node availability. No diagnostic jobs remained pending.

Both compute ranks could query `mlx5_0` via `ibv_devinfo`. Firmware was
12.17.2020, with InfiniBand port state `PORT_ACTIVE` and physical state
`LINK_UP`. UCX 1.3.0 and the verbs and mlx5 libraries were present.
The Open MPI 4.0.2 UCX PML plugin resolved its UCX libraries. This rules
out a missing device or inactive port in these allocations but does not
explain why the earlier job's OpenIB initialization failed.

Logs and submitted scripts are under `~/wave-transport.ceW10JEL` and its
`second/` subdirectory. In a future authorized two-node allocation, source
the same Polus MPI environment and use the allocation's hostfile. Run the
small exchange with `--mca pml_base_verbose 100 --mca bml_base_verbose 100
--mca btl_base_verbose 100` first. Repeat with `--mca pml ob1 --mca btl
self,vader,tcp` as a control. Keep tracers optional and collect per-peer
transport evidence or payload socket/counter evidence on the compute nodes.
Use the same workload for both, with two ranks mapped by
`--map-by ppr:1:node:PE=1 --bind-to core --nooversubscribe` and solver flags
`--n 128 --lx 1 --ly 1 --lz 1 --steps 3 --cfl 0.5 --dims 2x1x1 --threads 1`.
Before adopting either configuration for the full campaign, identify the
payload path and record the exact transport settings in the cluster launcher.

## Two-node UCX pilot

Job 1618707 selected UCX by default on both ranks and passed the solver
boundary check. Its explicit TCP control logged BML sends and a TCP
connection, then stalled after trying a Docker address. The job was stopped.

Job 1618708 completed with `OMPI_MCA_pml=ucx UCX_TLS=rc,self
UCX_NET_DEVICES=mlx5_0:1`, with the UCX variables explicitly forwarded via
`mpirun -x`. Both ranks selected UCX and the solver passed on c2 and c3.
This supports use of RC on the specified adapter, but UCX did not log the
actual endpoint lanes. The OpenIB warning still appeared.

The same transport environment was supplied at submission of jobs 1618709
(hybrid 8 × 4) and 1618710 (MPI 32 × 1), on c2 and c3 with 16 requested
slots each and core binding. All 40 ranks across the two jobs selected
UCX, both boundary checks passed, and the analyzer accepted both records.
These are isolated pilot results for N=128, L=1, K=20. The job scripts,
transport logs and pilot results are under `~/wave-path-confirm.ZFufqPJT`.
The production series was not submitted. Direct UCX lane verification or
job-scoped device-counter evidence is still needed to claim an observed
RDMA payload path.

Job 1618712 subsequently verified the configured InfiniBand path with
the frozen solver on c2 and c3, using 16 requested slots per node and
core binding. The script and raw data are in
`~/wave-ib-counters.nVDeupqG` on Polus. It explicitly passed
`--mca pml ucx -x UCX_TLS -x UCX_NET_DEVICES` with
`UCX_TLS=rc,self` and `UCX_NET_DEVICES=mlx5_0:1`. All ranks selected
UCX, and both the 32 × 1 and 8 × 4 runs passed at N=256, L=1, K=20.
Each InfiniBand port transmitted 10.54–10.59 MB during each run, close
to the 10.404 MB expected per direction for 20 full halo exchanges over
the 255 × 255 interior plane. The four-second idle interval showed
0.002–1.029 MB transmitted per port. RX also rose but exceeded the
expected payload, so the port counters are not a per-job byte count.
The OpenIB warning persisted alongside successful UCX selection. The
exact UCX lane was not printed. Use the explicit settings above for
every two-node measurement and record them in the campaign metadata.
