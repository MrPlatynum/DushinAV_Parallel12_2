/*
 * Часть 2.2: гибридное умножение матрицы на вектор b = A x. Строки A — блоками по процессам (каждый строит
 * свои строки сам), внутри процесса строки делятся между потоками OpenMP. Результат собирается на процессе 0
 * (Gatherv), который сверяет выборку строк с последовательным вычислением.
 *
 * Запуск: mpiexec -n 2 -env OMP_NUM_THREADS 3 matvec_hybrid.exe [--M 12000] [--N 8000] [--repeats 20] [--json]
 */
#include "common.h"

static void matvec(const double *A, const double *x, double *b, long rows, long cols)
{
    long i;
#pragma omp parallel for schedule(static)
    for (i = 0; i < rows; i++) {
        const double *a = A + i * cols;
        double s = 0.0;
        for (long j = 0; j < cols; j++)
            s += a[j] * x[j];
        b[i] = s;
    }
}

int main(int argc, char **argv)
{
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    pin_domain();
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    long M = arg_long(argc, argv, "--M", 2000), N = arg_long(argc, argv, "--N", 1500);
    int repeats = (int)arg_long(argc, argv, "--repeats", 20);
    int json = arg_flag(argc, argv, "--json");

    long start, rows;
    block_range(M, size, rank, &start, &rows);
    double *A = malloc((size_t)(rows > 0 ? rows : 1) * N * sizeof(double));
    double *x = malloc(N * sizeof(double));
    double *b = malloc((rows > 0 ? rows : 1) * sizeof(double));
    long i;
    /* Строки заполняют те же потоки, что потом их умножают: страницы памяти достаются «своему» ядру. */
#pragma omp parallel for schedule(static)
    for (i = 0; i < rows; i++)
        for (long j = 0; j < N; j++)
            A[i * N + j] = rect_entry(start + i, j);
    for (long j = 0; j < N; j++)
        x[j] = x_true(j);

    matvec(A, x, b, rows, N);
    double *times = malloc(repeats * sizeof(double));
    double cpu0 = process_cpu_seconds(), wall0 = MPI_Wtime();
    for (int k = 0; k < repeats; k++) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        matvec(A, x, b, rows, N);
        times[k] = MPI_Wtime() - t0;
    }
    double wall = MPI_Wtime() - wall0, cpu = process_cpu_seconds() - cpu0;
    double *slowest = malloc(repeats * sizeof(double));
    MPI_Allreduce(times, slowest, repeats, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    double util = cpu / (wall * omp_get_max_threads()), util_mean;
    MPI_Reduce(&util, &util_mean, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    int *counts = malloc(size * sizeof(int)), *displs = malloc(size * sizeof(int));
    block_layout(M, size, counts, displs);
    double *full = rank == 0 ? malloc(M * sizeof(double)) : NULL;
    MPI_Barrier(MPI_COMM_WORLD);
    double g0 = MPI_Wtime();
    MPI_Gatherv(b, (int)rows, MPI_DOUBLE, full, counts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    double gather = MPI_Wtime() - g0;

    if (rank == 0) {
        long step = M > 200 ? M / 200 : 1;
        double diff = 0.0;
        for (long r = 0; r < M; r += step) {
            double s = 0.0;
            for (long j = 0; j < N; j++)
                s += rect_entry(r, j) * x[j];
            diff = fmax(diff, fabs(s - full[r]));
        }
        double best = slowest[0];
        for (int k = 1; k < repeats; k++)
            best = fmin(best, slowest[k]);
        double med = median(slowest, repeats);
        int threads = omp_get_max_threads();
        if (json) {
            printf("{\"prog\": \"matvec\", \"p\": %d, \"t\": %d, \"M\": %ld, \"N\": %ld, \"ms\": %.6f, \"ms_min\": %.6f, "
                   "\"gather_ms\": %.6f, \"cpu_util\": %.3f, \"check_diff\": %.3e}\n",
                   size, threads, M, N, med * 1e3, best * 1e3, gather * 1e3, util_mean / size, diff);
        } else {
            printf("processes %d x threads %d, A %ld x %ld\n", size, threads, M, N);
            printf("A x: %.3f ms (median of %d, slowest process), min %.3f ms; Gatherv %.3f ms\n", med * 1e3,
                   repeats, best * 1e3, gather * 1e3);
            printf("CPU utilisation (CPU time / (wall time x threads)): %.2f\n", util_mean / size);
            printf("check %ld sampled rows against sequential A x: max diff %.1e %s\n", (M + step - 1) / step, diff,
                   diff < 1e-12 ? "OK" : "FAIL");
        }
        free(full);
    }
    free(A);
    free(x);
    free(b);
    free(times);
    free(slowest);
    free(counts);
    free(displs);
    MPI_Finalize();
    return 0;
}
