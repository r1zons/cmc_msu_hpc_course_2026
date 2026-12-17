# 3D wave equation solver — variant 1

The solver uses an explicit seven-point finite-difference scheme with
homogeneous Dirichlet conditions. Plain `make` builds the measured OpenMP solver.
Use `make baseline` for the original OpenMP solver used in equivalence tests and
`make serial` for the optimized sequential solver.

For the distributed MPI and hybrid MPI+OpenMP builds, see [MPI.md](MPI.md).
Сборки CUDA и MPI+CUDA, а также поля `--timings` для CPU и GPU описаны в
[CUDA.md](CUDA.md).

`N` is the number of intervals on **each** spatial axis. Node indices are
`0..N`, so the solver stores `(N+1)^3` nodes per time layer. `T` is physical
simulation time; it is unrelated to the measured program runtime.

## Build

| Цель `make` | Файл в `BUILD_DIR` | Решатель |
| --- | --- | --- |
| `all` (по умолчанию), `openmp`, `optimized` | `wave_solver_opt` | `wave_opt::solve` в `wave_optimized.cpp`, оптимизированный OpenMP |
| `baseline` | `wave_solver` | `wave::solve` в `wave.cpp`, исходный OpenMP |
| `serial` | `wave_solver_serial` | `wave_opt::solve` в `wave_optimized.cpp`, сборка без OpenMP |
| `mpi-pure` | `wave_solver_mpi_pure` | `wave_mpi.cpp`, MPI без OpenMP |
| `hybrid`, `mpi` (совместимая цель) | `wave_solver_mpi` | `wave_mpi.cpp`, MPI + OpenMP |

Основная оптимизированная OpenMP-сборка запускается так.

```sh
make
./build/wave_solver_opt --n 8 --lx 1 --ly 1.3 --lz 2 --time 0.05 --steps 5 --threads 4
```

По умолчанию `BUILD_DIR=build` и `CXXFLAGS=-O3 -Wall -Wextra -Wpedantic`.
В вывод каждого CPU-запуска попадают `build_compiler` и `build_flags`.
Эти поля также можно получить отдельным вызовом `--build-info` без расчёта.
`build_flags` содержит параметры компиляции и линковки, переданные из
Makefile. Параметры, добавленные MPI-обёрткой, доступны через
`mpicxx --showme:compile` и `mpicxx --showme:link` в Open MPI.
Для сравнения флагов используйте отдельные каталоги сборки. Make может
переиспользовать файл при изменении значения переменной из командной строки.

```sh
make BUILD_DIR=build/o3 optimized
make BUILD_DIR=build/o2 optimized CXXFLAGS='-O2 -Wall -Wextra -Wpedantic'
```

Сценарии первоначальных бенчмарков и пилотных запусков OpenMP
используют исторический `wave_solver`, который собирается командой `make baseline`.
Полная серия V1 и повторная проверка копируют его в каталог запуска. Скрипт A/B сохраняет две сборки под именами
`wave_solver_baseline` и `wave_solver_optimized`. Размещение памяти
оптимизированной версии описано в [OPTIMIZATION.md](OPTIMIZATION.md).

## Run

All mathematical and threading parameters are required:

```sh
./build/wave_solver_opt \
  --n 128 --lx 1 --ly 1 --lz 1 --time 1 --steps 256 --threads 4
```

Use `./build/wave_solver_opt --help` for a concise description. The program rejects
unstable inputs instead of changing the requested time step. Output is emitted
as stable `key=value` lines and includes numerical solve time and final-layer
maximum absolute error against the analytical solution.

Для `wave_solver_serial` укажите `--threads 1`. Сборка использует общее
ядро с `wave_solver_opt` и сообщает `solver_variant=optimized_serial`.
`solve_wall_seconds` охватывает счёт первого и последующих шагов, включая
ротацию, после выделения слоёв и инициализации `u⁰`. Финальная оценка ошибки
выполняется за пределами этого интервала.

Флаг `--verify` добавляет `step_<номер>_max_absolute_error` для слоёв с
первого по `K` и `step_verification_seconds` для суммарного времени этих
проверок. Длительность проверочных проходов вычитается из времени решения.
Для замеров производительности запускайте решатель без `--verify`, так как
проверочные проходы меняют состояние кэша и синхронизацию.

## Tests

```sh
make test-all
```

`make test-serial` проверяет последовательный исполняемый файл и сравнивает
его с исходным решателем и оптимизированной OpenMP-сборкой.

Python-based benchmark infrastructure tests require Python 3.7 or newer. The
interpreter is configurable without changing the C++ toolchain:

```sh
make test PYTHON=/path/to/compatible/python3
```

The dependency-free tests cover the `K=1` hand calculation, zero boundaries,
one-versus-multiple-thread consistency, a noncubic domain, invalid parameters,
CFL rejection, and basic CLI behavior. `make test-workflows` also checks launch
commands and builds the standalone Starling source bundle with the configured
`CXX` and `MPICXX`.

## IBM Polus (LSF)

### Проверка рефакторинга

Для проверки нужны исходники текущей и архивной трёхслойной версий.
Скопируйте из архива `Makefile`, `src` и `include` в отдельную папку `reference`.
В текущей версии сохраните `tests`, `scripts`, `starling-workflow` и
`results/starling-fixed-complete/measurements.csv`. Из корня проекта на узле
входа ПОЛЮСа соберите CUDA-бинарники и отправьте задания в LSF.

```sh
bsub -q short -W 00:10 -n 16 -R 'span[hosts=1]' -o cpu.%J.out -e cpu.%J.err \
  bash scripts/polus/verify_refactor.lsf cpu reference
bash scripts/polus/verify_refactor.lsf prepare-gpu reference gpu-builds
bsub -q short -W 00:10 -n 2 -R 'span[hosts=1]' -gpu 'num=2:mode=exclusive_process' \
  -o gpu.%J.out -e gpu.%J.err bash scripts/polus/verify_refactor.lsf gpu gpu-builds
bsub -q short -W 00:10 -n 1 -R 'span[hosts=1]' -gpu 'num=1:mode=exclusive_process' \
  -o gpu-single.%J.out -e gpu-single.%J.err \
  bash scripts/polus/verify_refactor.lsf gpu-single gpu-builds
```

Каждое задание создаёт отдельный каталог. Задания CPU и GPU сравнивают поля
после 1, 2, 3 и 20 шагов, всего 48 случаев на CPU и 20 на GPU.
`gpu-single` запускает штатные проверки CUDA и MPI+CUDA на одном GPU.
Подготовка A/B в задании CPU не отправляет дополнительные задания в очередь.

### Настройка окружения

Из корня проекта на ПОЛЮСе активируйте существующее окружение
`wave-cpp17` и соберите CPU-решатели.

```sh
source scripts/polus/config.sh
polus_cpu_env
make
source scripts/polus/mpi_env.sh
make mpi-pure hybrid
```

`polus_cpu_env` выбирает GCC 13.4.0, подключает библиотеки окружения и
сбрасывает `CPPFLAGS`, `LDFLAGS`, `CXXFLAGS` и `OPENMP_FLAGS`, добавленные
Conda. Makefile задаёт C++17, `-O3 -Wall -Wextra -Wpedantic` и `-fopenmp`
для сборок OpenMP. Переопределения передавайте аргументами `make`, например
`make CXXFLAGS='-O2 -Wall -Wextra -Wpedantic'`. `mpi_env.sh` загружает
Open MPI 4.0.2. Диагностика окружения доступна через
`bash scripts/polus/check_env.sh`. У CUDA собственная сборочная цепочка на узле входа.

### OpenMP scaling benchmark

The benchmark runs 1, 2, 4, and 8 threads in each of three repetition rounds,
for 12 sequential measurements on one exclusive node. Activate the configured
Conda environment, then build the baseline executable and submit from the
repository root:

```sh
make baseline
mkdir -p logs/polus
bsub < scripts/polus/openmp_benchmark.lsf
bjobs
```

LSF writes job logs to `logs/polus/openmp_benchmark.JOB_ID.out` and
`logs/polus/openmp_benchmark.JOB_ID.err`. Successful measurements are written
to `results/polus/openmp_benchmark_JOB_ID.csv`; individual solver outputs are
kept in `results/polus/openmp_benchmark_JOB_ID_raw/` for debugging. Replace
`JOB_ID` with the numeric ID reported by `bsub`:

```sh
cat results/polus/openmp_benchmark_JOB_ID.csv
ls results/polus/openmp_benchmark_JOB_ID_raw/
```

### Separate scaling jobs

For independent scheduling at 1, 2, 4, 8, 16, and 20 threads, use the batch
submission helper. Each LSF job requests exactly its thread count and performs
three sequential repetitions. Validate all six job files without submitting:

```sh
bash scripts/polus/submit_openmp_scaling.sh --dry-run
```

After building and testing with the configured Conda environment, submit all
six jobs and monitor them:

```sh
bash scripts/polus/submit_openmp_scaling.sh
bjobs
```

Each job writes separate scheduler logs named
`logs/polus/openmp_scaling_<threads>t.JOB_ID.{out,err}`. Its three-row CSV is
`results/polus/openmp_<threads>t_JOB_ID.csv`, and raw solver output is retained
in `results/polus/openmp_<threads>t_JOB_ID_raw/`. For example:

```sh
cat logs/polus/openmp_scaling_16t.JOB_ID.out
cat logs/polus/openmp_scaling_16t.JOB_ID.err
cat results/polus/openmp_16t_JOB_ID.csv
ls results/polus/openmp_16t_JOB_ID_raw/
```

### Large-grid pilot

Two one-run pilot jobs cover `N=256, K=512` and `N=512, K=1024`, both with 16
threads. They record solver timing, numerical error, effective thread count,
job ID, hostname, and exit status in per-job CSV files.
Error is checked against an independently evaluated discrete sine-mode
recurrence for each grid, with an absolute comparison tolerance of `1e-9`.

The pilot job files request `03:00`, matching the confirmed 180-minute run limit
of the `normal` queue. Verify that limit before submitting, then validate and
submit without overriding the directives in the files:

```sh
bqueues -l normal
bash scripts/polus/submit_large_grid_pilots.sh --dry-run
bash scripts/polus/submit_large_grid_pilots.sh
bjobs
```

Each job writes separate LSF logs under `logs/polus/`. Structured and raw pilot
results use the job ID in their filenames. Peak memory is reported by LSF in
its standard job resource summary; the running script does not parse or copy it
into the CSV. Inspect the scheduler stdout log (and `bjobs -l` or `bhist -l`, as
available on Polus) for that summary:

```sh
cat logs/polus/large_grid_pilot_n256.JOB_ID.out
cat logs/polus/large_grid_pilot_n512.JOB_ID.out
cat results/polus/large_grid_pilot_n256_JOB_ID.csv
cat results/polus/large_grid_pilot_n512_JOB_ID.csv
bjobs -l JOB_ID
bhist -l JOB_ID
```

### Final V1 benchmark

The final benchmark contains **360 independent LSF jobs and measurements**:
36 configurations (`N=128,256,512`, cubic `L=1,pi`, and
`threads=1,2,4,8,16,20`) repeated ten times. Each job executes the solver
exactly once, without warm-ups. All jobs retain the `short` queue, `00:10`
walltime, exclusive allocation (`-x`), `span[hosts=1]`, and the exact host
restriction `polus-c4-ib.bmc.hpc.cs.msu.ru`. Requested slots equal the
OpenMP thread count. Across all requests the sum is 3,060 slots; this is not a
simultaneous core allocation.

Ten logical rounds each contain every configuration once. Configuration
order is shuffled independently using `random.Random(20261023 + round)`.
The seed rule and Python version are recorded in metadata; manifest row order
is the complete planned submission order. Round equals repetition.
LSF may reorder execution: per-process UTC start/completion times and job IDs
are saved, and full LSF logs retain scheduler timestamps. Separate jobs sample
different scheduling and temporal conditions but do not guarantee independent
hardware states.

The queue and walltime are defined once in `scripts/polus/config.sh` as
`POLUS_FULL_V1_QUEUE` and `POLUS_FULL_V1_WALLTIME`. Ten minutes provides
headroom over the current conservative 5--6 minute estimate for one `N=512`,
one-thread measurement, but the actual `short`-queue RUNLIMIT has not been
independently confirmed. Checking it is mandatory before submission:

```sh
bqueues -l short
```

If the reported limit does not permit `00:10`, adjust
`POLUS_FULL_V1_WALLTIME` in the shared configuration before creating the
campaign. Do not submit with the historical `03:00` reservation and do not
fall back automatically to `normal`.

This campaign follows the assignment's request for approximately 20 time
steps: every run uses `K=20` and a normalized CFL fraction of `0.5`. For each
spatial grid, the submission script calculates

```text
dt = 0.5 / sqrt(1/hx^2 + 1/hy^2 + 1/hz^2)
T  = 20 * dt
```

where `hx=Lx/N`, `hy=Ly/N`, and `hz=Lz/N`. On a cubic domain this reduces to
`dt = 0.5*L/(sqrt(3)*N)`. Consequently the solver's squared CFL expression is
`dt^2*(1/hx^2 + 1/hy^2 + 1/hz^2) = 0.25`. Values are written to the manifest
and passed to `--time` with approximately 17 significant decimal digits. All
thread counts and repetitions for a given `N,L` pair use exactly the same
physical problem.

The resulting physical final time is not one second and is not constant as the
grid changes:

| N | L | dt | T |
|---:|---:|---:|---:|
| 128 | 1 | 0.0022552744890219759 | 0.045105489780439517 |
| 256 | 1 | 0.0011276372445109880 | 0.022552744890219759 |
| 512 | 1 | 0.00056381862225549399 | 0.011276372445109879 |
| 128 | pi | 0.0070851537665399134 | 0.14170307533079826 |
| 256 | pi | 0.0035425768832699567 | 0.070851537665399131 |
| 512 | pi | 0.0017712884416349784 | 0.035425768832699565 |

Here `T` is simulated physical time. It is distinct from
`solve_wall_seconds`, which is measured execution time and is used for the
OpenMP scaling statistics.

Prepare and verify the existing Conda environment, then build and test before
submitting. LSF jobs never rebuild the executable:

```sh
./setup.sh
```

`setup.sh` activates the configured environment, performs a clean build, and
runs the existing tests. It keeps the environment active in the interactive
shell when sourced; when executed normally, activation is limited to the
script process. It uses GCC from `wave-cpp17` and explicitly runs Python tests
with `${POLUS_CONDA_BASE}/bin/python3` (Python 3.10.12 on the confirmed Polus
installation), rather than the system Python 3.6. Every generated LSF job
initializes Conda independently.

Inspect the complete plan without creating files or contacting LSF:

```sh
bash scripts/polus/submit_full_v1.sh --dry-run
```

On Polus, verify the queue limit and host, create a new timestamped campaign,
prepare its files, then submit a bounded batch:

```sh
bqueues -l short
bhosts polus-c4-ib.bmc.hpc.cs.msu.ru
bash scripts/polus/submit_full_v1.sh --dry-run
bash scripts/polus/submit_full_v1.sh --prepare
# Copy the campaign_directory printed above:
bash scripts/polus/submit_full_v1.sh --submit-next CAMPAIGN_DIRECTORY
bjobs
```

Each `--prepare` invocation creates a different directory such as
`results/polus/full_v1/2026-10-21_03-30-00/`. It contains the complete manifest,
incremental submission records, a private solver copy and checksum, generated
LSF scripts, scheduler logs, and raw measurement files:

```text
CAMPAIGN_DIRECTORY/
  manifest.csv
  submissions.csv
  metadata.txt
  config.sh
  wave_solver
  jobs/
  logs/
  measurements/
  analysis/
```

Every job uses the copied solver rather than mutable `build/wave_solver` and
checks its SHA-256 checksum before execution. Solver stdout, stderr, and a small
metadata file are stored separately for every measurement. Names include the
configuration, repetition, and LSF job ID. Jobs record `hostname`,
`hostname -f`, and `LSB_HOSTS`; they do not reject a valid allocation merely
because Polus reports a short hostname. LSF log files contain the scheduler's
resource summary, including peak-memory information. The campaign is otherwise
self-contained; execution still requires Bash, LSF, a SHA-256 utility, and the
Conda installation and environment named in its copied `config.sh`.

Preparation never calls `bsub`. Each `--submit-next` call submits at most
**12 jobs and 120 requested slots**, preserving manifest order. If the next
job does not fit the remaining slot budget, the batch stops there. After the
previous batch has drained, explicitly run the same command again:

```sh
bjobs
bash scripts/polus/submit_full_v1.sh --submit-next CAMPAIGN_DIRECTORY
```

These limits count only newly submitted jobs in this invocation. They do not
account for pending/running jobs in other batches, campaigns, or users; the
operator must check current scheduler/account limits. There is no polling,
automatic retry, or automatic rerun of an accepted job, even if it later fails.

The submission record writes an intent before calling `bsub` and immediately
records each accepted ID. A failure, malformed response, or interrupted intent
blocks subsequent batches conservatively. Check `bjobs`, `bhist -l JOB_ID`,
the job name, and `submissions.csv` before manual reconciliation. If LSF
accepted a job before interruption, record that accepted ID using the same CSV
schema; never blindly retry. For a confirmed unaccepted attempt, preserve a
backup of the records before removing that attempt's rows to permit an explicit
retry. The `.submitting` directory prevents concurrent submitters; after a
crash, remove it manually only after verifying no submitter is active.

Analysis identifies failed/missing measurements in `missing_or_failed.csv`.
Inspect raw files and LSF logs. Accepted jobs are never automatically rerun.
Keep the original campaign intact and document any replacement experiment
separately; duplicate measurement attempts are flagged rather than silently
selected for better timings.

After the jobs finish, copy the entire campaign directory to the local machine
and analyze it without LSF access:

```sh
"${POLUS_CONDA_BASE}/bin/python3" scripts/analyze_full_v1.py CAMPAIGN_DIRECTORY
cat CAMPAIGN_DIRECTORY/analysis/report.txt
cat CAMPAIGN_DIRECTORY/analysis/summary.csv
cat CAMPAIGN_DIRECTORY/analysis/missing_or_failed.csv
```

On a local macOS machine, use any Python 3.7-or-newer interpreter in place of
the Polus path. The analyzer uses `manifest.csv` to determine completeness, validates solver
parameters, `T/K`, CFL policy, and effective thread counts, independently
evaluates the discrete sine-mode recurrence, and reports duplicates, corrupt
outputs, failed runs, and missing runs. The comparison tolerance is
`max(5e-12, 1e-6*expected_error)`, which remains meaningful for the expected
errors down to roughly `4.4e-9`. Statistics and speedups use only valid
measurements for identical `N`, domain, `K`, and `T`. Incomplete campaigns
still produce useful partial analysis but return a nonzero status. Core
analysis uses only the Python standard library; five labeled plots are added
when matplotlib is available, including timing boxplots and an ideal speedup
line. `summary.csv` reports min/max, mean, median, sample standard deviation,
and CV (sample standard deviation divided by mean). Larger CV indicates more
variation; all valid outliers remain included. Missing baselines produce blank
speedups. `measurement_order.csv` records process timestamps and reported host
spellings; these records alone cannot independently certify physical identity.
The analyzer recognizes both historical three-repetition formats and the new
ten-round schema; historical campaigns are not rewritten.

The finite-difference method is second order in space and time. The new error
plot is a **CFL-scaled, fixed-step-count benchmark**: because both `dt` and `T`
change when `N` changes, it is not a conventional fixed-final-time convergence
study. In particular, the approximately 16-fold error reduction observed when
doubling `N` must not be described as fourth-order convergence, and this
campaign is not expected to produce `1e-13` errors. The earlier `T=1`,
`K=2*N` campaign remains a separate fixed-time convergence study; the analyzer
continues to recognize its historical manifest format and does not rewrite it.

The new campaign no longer uses the `normal` queue or its former three-hour
reservation. The short-queue RUNLIMIT, host acceptance, and observed runtime
still require validation on Polus. Confirm the generated plan and run a small
preflight before committing cluster resources to the first batch.

## Scope

### Targeted OpenMP anomaly recheck

The standalone recheck creates three jobs on the same required Polus host:
`N=128,L=pi,16 threads` (A), `N=128,L=1,16 threads` (B), and
`N=128,L=pi,20 threads` (C). Each uses the existing `K=20,CFL=0.5`
policy, two separate-process warm-ups and ten measured processes. It retains
stdout, stderr, exit status, affinity diagnostics, and full LSF logs under a
new `results/polus/openmp_recheck/TIMESTAMP.SUFFIX/` directory. Warm-ups are
excluded from timing statistics; a new process still starts for every run.

```sh
source ./setup.sh
bash scripts/polus/submit_openmp_recheck.sh --dry-run
bash scripts/polus/submit_openmp_recheck.sh
bjobs
"${POLUS_CONDA_BASE}/bin/python3" scripts/analyze_openmp_recheck.py CAMPAIGN_DIRECTORY
```

Offline analysis also works with local Python >=3.7. Optionally supply
`--original ORIGINAL_CAMPAIGN_DIRECTORY` to compare original raw A timings.
Without it the report labels the approximate user-supplied historical values.
Inspect `analysis/summary.csv`, `analysis/invocation_order.csv`, and
`analysis/report.txt`; `analysis/missing_or_failed.txt` lists detected issues.
The optional original-campaign comparison covers A, B, and C and reports each
new/original median ratio. Invalid, missing, or duplicate runs produce nonzero
analysis status. Compare invocation order with timings and stderr affinity
records. The three jobs preserve `short`, `00:10`, exclusive allocation,
single-host placement, and the full host restriction. CPU slots alone do not
prove physical-core placement. The runtime affinity diagnostics can add small
overhead outside the solver timer, so interpret comparisons with that caveat.

V1 uses C++17, `double`, three contiguous time-layer arrays, and OpenMP. It has
no MPI, CUDA, alternate boundary variants, or algorithmic runtime limit.
