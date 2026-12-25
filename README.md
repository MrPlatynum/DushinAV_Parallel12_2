# Лабораторная работа № 12, часть 2: MPI + OpenMP на C

| Студент | Группа | Дисциплина |
|---|---|---|
| Душин Александр Владимирович | ПИН-м-о-26-1 | Параллельные вычисления |

Гибридный «Hello World», умножение матрицы на вектор и метод сопряжённых градиентов на C: между процессами —
MPI, внутри процесса — потоки OpenMP. Отчёт: [report.md](report.md). Часть 1 (Python) —
в репозитории [DushinAV_Parallel12_1](https://github.com/MrPlatynum/DushinAV_Parallel12_1).

| Файл | Что делает |
|---|---|
| `src/hello_hybrid.c` | часть 2.1: каждый поток каждого процесса сообщает свой номер и логический процессор |
| `src/matvec_hybrid.c` | часть 2.2: `b = A x`, строки по процессам, внутри процесса — `#pragma omp parallel for`, сборка `Gatherv` |
| `src/cg_hybrid.c` | часть 2.3: МСГ для симметричной положительно определённой матрицы; `Allgatherv` и два `Allreduce` на итерацию |
| `src/common.h` | разбиение строк, генерация матриц, привязка процессов к процессорам, время CPU |
| `Makefile`, `build.bat` | сборка под Linux (`mpicc -fopenmp`) и под Windows (Visual Studio + MS-MPI) |
| `slurm/*.sh` | скрипты для кластера |
| `scripts/check.py`, `scripts/benchmark.py`, `scripts/analyze.py` | проверка, замеры, графики |

## Сборка

Windows: Visual Studio 2022 (компонент «Разработка классических приложений на C++») и
[Microsoft MPI v10.1.3](https://www.microsoft.com/en-us/download/details.aspx?id=105289) — `msmpisetup.exe`
(среда выполнения, `mpiexec`) и `msmpisdk.msi` (заголовки и библиотеки). Из каталога `lab12_2`:

```bat
build.bat
```

Скрипт сам находит Visual Studio и вызывает `cl /O2 /openmp` с `msmpi.lib`; программы появляются в `bin\`.

Linux / кластер (Open MPI или MPICH и компилятор с OpenMP):

```bash
make
```

## Запуск

`mpiexec` — из MS-MPI (`C:\Program Files\Microsoft MPI\Bin\mpiexec.exe`); если в `PATH` раньше стоит другой
`mpiexec` (например, Intel MPI из виртуального окружения ЛР1–11), путь нужно указать полностью. Число потоков —
`OMP_NUM_THREADS`, привязка — `PIN_DOMAIN=omp` (у `mpiexec` MS-MPI нет привязки процесса к группе
процессоров, поэтому её делает сама программа: процесс получает `OMP_NUM_THREADS` логических процессоров,
сначала по одному на физическое ядро).

```bat
mpiexec -n 2 -env OMP_NUM_THREADS 4 bin\hello_hybrid.exe
mpiexec -n 2 -env OMP_NUM_THREADS 3 -env PIN_DOMAIN omp bin\matvec_hybrid.exe --M 12000 --N 8000
mpiexec -n 3 -env OMP_NUM_THREADS 2 -env PIN_DOMAIN omp bin\cg_hybrid.exe --N 3000
```

Параметры: `matvec_hybrid` — `--M`, `--N` (2000×1500), `--repeats` (20); `cg_hybrid` — `--N` (3000),
`--tol` (относительная норма невязки, $10^{-10}$), `--maxiter` ($N$). С `--json` программа печатает итог одной
строкой JSON. Матрицы строятся по формуле от индексов, поэтому каждый процесс создаёт только свои строки, и
результат не зависит от числа процессов.

На кластере (после `make`):

```bash
sbatch slurm/hybrid_job.sh        # 2.1: 2 узла x 1 процесс x 4 потока
sbatch --nodes=8 slurm/hybrid.sh  # гибрид: процесс на узел, 14 потоков
sbatch --nodes=8 slurm/pure_mpi.sh
bash slurm/sweep.sh               # 1, 2, 4, 8 узлов x разбиения 14x1, 2x7, 1x14
```

Доступа к кластеру не было, скрипты не запускались.

## Проверка

```bash
python scripts/check.py
```

Около 5 секунд: `hello_hybrid` — у каждого процесса заданное число потоков; `matvec_hybrid` на неровных
размерах и 7 разбиениях $p \times t$ — выборка строк совпадает с последовательным `A x`; `cg_hybrid` —
невязка и ошибка решения меньше $10^{-9}$, число итераций не зависит от $p \times t$.

## Замеры

```bash
python scripts/benchmark.py
python scripts/analyze.py
```

`benchmark.py` (около 3 минут; на время замеров закройте тяжёлые программы) — 24 конфигурации $p \times t$
по три круга; `analyze.py` (нужен `matplotlib`) строит `report/*.png` и `report/*.csv`.
