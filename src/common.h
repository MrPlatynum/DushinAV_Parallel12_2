/* Общее для программ части 2: разбиение строк, детерминированные матрицы, номер логического процессора, время CPU. */
#ifndef COMMON_H
#define COMMON_H

#ifndef _WIN32
#define _GNU_SOURCE
#endif

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <mpi.h>
#include <omp.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <sched.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

static int current_cpu(void)
{
#ifdef _WIN32
    return (int)GetCurrentProcessorNumber();
#else
    return sched_getcpu();
#endif
}

/* Процессорное время всего процесса (все потоки), с. */
static double process_cpu_seconds(void)
{
#ifdef _WIN32
    FILETIME created, exited, kernel, user;
    GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user);
    ULARGE_INTEGER k, u;
    k.LowPart = kernel.dwLowDateTime;
    k.HighPart = kernel.dwHighDateTime;
    u.LowPart = user.dwLowDateTime;
    u.HighPart = user.dwHighDateTime;
    return (double)(k.QuadPart + u.QuadPart) * 1e-7;
#else
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_utime.tv_sec + ru.ru_stime.tv_sec + 1e-6 * (ru.ru_utime.tv_usec + ru.ru_stime.tv_usec);
#endif
}

/*
 * Аналог I_MPI_PIN_DOMAIN=omp (Intel MPI) и --cpus-per-task с --cpu-bind (Slurm) для mpiexec без привязки:
 * при PIN_DOMAIN=omp процесс с локальным номером r получает OMP_NUM_THREADS логических процессоров.
 * Процессоры раздаются сначала по одному на физическое ядро, затем — их SMT-соседи.
 */
static void pin_domain(void)
{
    const char *mode = getenv("PIN_DOMAIN");
    if (mode == NULL || strcmp(mode, "omp") != 0)
        return;
    MPI_Comm node;
    int local;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
    MPI_Comm_rank(node, &local);
    MPI_Comm_free(&node);
    int threads = omp_get_max_threads(), order[256], n = 0;
#ifdef _WIN32
    SYSTEM_LOGICAL_PROCESSOR_INFORMATION info[256];
    DWORD bytes = sizeof(info);
    GetLogicalProcessorInformation(info, &bytes);
    int cores = (int)(bytes / sizeof(info[0]));
    for (int pass = 0; pass < 2; pass++)
        for (int c = 0; c < cores; c++) {
            if (info[c].Relationship != RelationProcessorCore)
                continue;
            int seen = 0;
            for (int bit = 0; bit < 64 && n < 256; bit++)
                if (info[c].ProcessorMask >> bit & 1) {
                    if ((pass == 0 && seen == 0) || (pass == 1 && seen > 0))
                        order[n++] = bit;
                    seen++;
                }
        }
    DWORD_PTR mask = 0;
    for (int k = 0; k < threads && n > 0; k++)
        mask |= (DWORD_PTR)1 << order[(local * threads + k) % n];
    SetProcessAffinityMask(GetCurrentProcess(), mask);
#else
    n = (int)sysconf(_SC_NPROCESSORS_ONLN);
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int k = 0; k < threads && n > 0; k++)
        CPU_SET((local * threads + k) % n, &set);
    sched_setaffinity(0, sizeof(set), &set);
#endif
}

static void block_range(long n, int size, int rank, long *start, long *count)
{
    long base = n / size, extra = n % size;
    *count = base + (rank < extra ? 1 : 0);
    *start = rank * base + (rank < extra ? rank : extra);
}

static void block_layout(long n, int size, int *counts, int *displs)
{
    for (int r = 0; r < size; r++) {
        long start, count;
        block_range(n, size, r, &start, &count);
        counts[r] = (int)count;
        displs[r] = (int)start;
    }
}

/*
 * Элемент матрицы как функция индексов: любой процесс строит свои строки сам, без рассылки,
 * и результат не зависит от числа процессов. Значения из [-0.5, 0.5).
 */
static double hash_value(unsigned long long i, unsigned long long j)
{
    unsigned long long h = i * 0x9E3779B97F4A7C15ULL ^ (j + 0x632BE59BD9B4E019ULL) * 0xC2B2AE3D27D4EB4FULL;
    h ^= h >> 31;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 29;
    return (double)(h >> 11) * (1.0 / 9007199254740992.0) - 0.5;
}

static double rect_entry(long i, long j)
{
    return hash_value((unsigned long long)i, (unsigned long long)j);
}

/*
 * Симметричная матрица: внедиагональные элементы равномерны на [-0.5, 0.5), на диагонали sqrt(n) + 1.
 * Собственные числа случайной части лежат примерно в [-0.58 sqrt(n), 0.58 sqrt(n)] (закон полукруга),
 * так что матрица положительно определена с числом обусловленности около 4 — МСГ делает около 20 итераций.
 */
static double spd_entry(long i, long j, long n)
{
    if (i == j)
        return sqrt((double)n) + 1.0;
    return i < j ? hash_value((unsigned long long)i, (unsigned long long)j)
                 : hash_value((unsigned long long)j, (unsigned long long)i);
}

static double x_true(long j)
{
    return sin(0.001 * (double)j) + 1.0;
}

static int compare_doubles(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median(double *v, int n)
{
    qsort(v, n, sizeof(double), compare_doubles);
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static long arg_long(int argc, char **argv, const char *name, long fallback)
{
    for (int i = 1; i + 1 < argc; i++)
        if (strcmp(argv[i], name) == 0)
            return atol(argv[i + 1]);
    return fallback;
}

static double arg_double(int argc, char **argv, const char *name, double fallback)
{
    for (int i = 1; i + 1 < argc; i++)
        if (strcmp(argv[i], name) == 0)
            return atof(argv[i + 1]);
    return fallback;
}

static int arg_flag(int argc, char **argv, const char *name)
{
    for (int i = 1; i < argc; i++)
        if (strcmp(argv[i], name) == 0)
            return 1;
    return 0;
}

#endif
