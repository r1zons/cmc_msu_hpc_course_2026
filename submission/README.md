# Комплект варианта 1

В `report.tex` находится единый отчёт, в `status.tex` — статусы
измерений. `data/` содержит входы для таблиц и графиков: архивные
CPU-измерения с сохранёнными именами бинарников и ID заданий,
OpenMP CV и сходимость, парные повторы и обычные и фазовые замеры GPU.

Из каталога `submission/`:

```sh
python3 tables.py > results.tex
latexmk -xelatex -interaction=nonstopmode -halt-on-error report.tex
```

Нужен TeX Live с XeLaTeX, Libertinus, Latin Modern, babel-russian и
PGFPlots. Файл `report.pdf` соответствует исходникам в комплекте.
Для Polus сценарий `collect_polus.py` принимает каталог, содержащий
`series-submissions.tsv`, журналы LSF, `measurements.csv` по заданиям и
диагностические stdout. Результаты записываются в `data/polus-current.csv`
и `data/polus-current-phases.csv`. Параметры замеров и расположение
исходных журналов приведены в `job-ledger.md`.

## Сборка и проверка

Из корня проекта в вычислительной среде ПОЛЮСа:

```sh
make -j2 serial all optimized mpi-pure hybrid
make test-all test-mpi-infra
./run.sh mpi --ranks 2 --n 11 --lx 1 --ly 1.3 --lz 2 \
  --steps 5 --time 0.02 --dims 2x1x1 --verify
./run.sh hybrid --ranks 2 --threads 2 --n 11 --lx 1 --ly 1.3 --lz 2 \
  --steps 5 --time 0.02 --dims 2x1x1 --verify
```

Для парной сверки в отдельном рабочем каталоге на ПОЛЮСЕ поместите
проект в `source/`, а `polus_environment.sh` скопируйте в `environment.sh`.
Затем выполните:

```sh
source environment.sh
make -C source optimized BUILD_DIR="$PWD/builds/final"
sha256sum builds/final/wave_solver_opt > builds.sha256
MODE=final CANDIDATE=final TEST_SOURCE=source \
  FINAL_FLAGS='-O3 -Wall -Wextra -Wpedantic' bsub < source/submission/paired-openmp.lsf
```

Сценарий ожидает архивные бинарники с исходными путями и SHA-256.
После завершения выполните `python3 source/submission/summarize_openmp_pair.py runs.ID`.

Для CUDA используйте CUDA 10.2, Open MPI 4.0.2 и GCC 7 внутри mpicc.
Переменные сборки CUDA и правила для рабочих каталогов:

```sh
export OMPI_CC=/opt/rh/devtoolset-7/root/usr/bin/gcc
export PATH=/opt/rh/devtoolset-7/root/usr/bin:$PATH
make mpi-cuda cuda HOST_COMP=mpicc ARCH=sm_35 BUILD_DIR=build/sm_35 \
  CXX=/opt/rh/devtoolset-7/root/usr/bin/g++ NVCC=/usr/local/cuda-10.2/bin/nvcc
make mpi-cuda cuda HOST_COMP=mpicc ARCH=sm_60 BUILD_DIR=build/sm_60 \
  CXX=/opt/rh/devtoolset-7/root/usr/bin/g++ NVCC=/usr/local/cuda-10.2/bin/nvcc
```

В выделении с двумя P100 и одной машиной:

```sh
mpirun -np 2 --map-by ppr:2:node --bind-to core --report-bindings \
  build/sm_60/wave_solver_mpi_cuda --n 868 --lx 1 --ly 1 --lz 1 \
  --steps 10 --time 0.0033257503985577525 --dims 2x1x1 --halo-transfer pinned
```

Для пакета замеров сценарий `submit_polus.sh` выполняется на ПОЛЮСе из
нового каталога с `source/`, файлом `environment.sh` и собранными
`builds/cpu/`. Исходные задания и порядок запуска описаны в
`job-ledger.md`. Сценарий записывает `series-submissions.tsv`.
Сверьте этот журнал с LSF перед повторной отправкой.
На Starling используйте `../starling-workflow/README.md`.
