/*
 * Часть 2.3: гибридный метод сопряжённых градиентов для A x = b, A — симметричная положительно определённая
 * N x N. Строки A и куски векторов — блоками по процессам; внутри процесса умножение на матрицу, обновления
 * векторов и скалярные произведения делятся между потоками OpenMP. На итерации: Allgatherv направления p
 * (для умножения нужна вся p) и два Allreduce (p·Ap и r·r).
 *
 * Правая часть b = A x*, где x* известно, — так проверяется не только невязка, но и ошибка решения.
 *
 * Запуск: mpiexec -n 2 -env OMP_NUM_THREADS 3 cg_hybrid.exe [--N 3000] [--tol 1e-10] [--maxiter N] [--json]
 */
#include "common.h"

static double comm_time = 0.0;

static void matvec(const double *A, const double *x, double *y, long rows, long cols)
{
    long i;
#pragma omp parallel for schedule(static)
    for (i = 0; i < rows; i++) {
        const double *a = A + i * cols;
        double s = 0.0;
        for (long j = 0; j < cols; j++)
            s += a[j] * x[j];
        y[i] = s;
    }
}

static double dot_all(const double *a, const double *b, long n)
{
    double local = 0.0, global;
    long i;
#pragma omp parallel for reduction(+ : local) schedule(static)
    for (i = 0; i < n; i++)
        local += a[i] * b[i];
    double t0 = MPI_Wtime();
    MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    comm_time += MPI_Wtime() - t0;
    return global;
}

static void gather_all(const double *part, long rows, double *full, const int *counts, const int *displs)
{
    double t0 = MPI_Wtime();
    MPI_Allgatherv(part, (int)rows, MPI_DOUBLE, full, counts, displs, MPI_DOUBLE, MPI_COMM_WORLD);
    comm_time += MPI_Wtime() - t0;
}

int main(int argc, char **argv)
{
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    pin_domain();
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    long N = arg_long(argc, argv, "--N", 3000);
    double tol = arg_double(argc, argv, "--tol", 1e-10);
    long maxiter = arg_long(argc, argv, "--maxiter", N);
    int json = arg_flag(argc, argv, "--json");

    long start, rows, i;
    block_range(N, size, rank, &start, &rows);
    int *counts = malloc(size * sizeof(int)), *displs = malloc(size * sizeof(int));
    block_layout(N, size, counts, displs);
    size_t nr = rows > 0 ? rows : 1;
    double *A = malloc(nr * N * sizeof(double));
    double *xs = malloc(N * sizeof(double));
    double *p_full = malloc(N * sizeof(double));
    double *b = malloc(nr * sizeof(double)), *x = malloc(nr * sizeof(double)), *r = malloc(nr * sizeof(double));
    double *p = malloc(nr * sizeof(double)), *Ap = malloc(nr * sizeof(double));

#pragma omp parallel for schedule(static)
    for (i = 0; i < rows; i++)
        for (long j = 0; j < N; j++)
            A[i * N + j] = spd_entry(start + i, j, N);
    for (long j = 0; j < N; j++)
        xs[j] = x_true(j);
    matvec(A, xs, b, rows, N);

    for (i = 0; i < rows; i++) {
        x[i] = 0.0;
        r[i] = b[i];
        p[i] = b[i];
    }
    double bb = dot_all(b, b, rows), rr = bb;
    gather_all(p, rows, p_full, counts, displs);

    MPI_Barrier(MPI_COMM_WORLD);
    comm_time = 0.0;
    double cpu0 = process_cpu_seconds(), t0 = MPI_Wtime();
    long it = 0;
    while (it < maxiter && sqrt(rr / bb) > tol) {
        matvec(A, p_full, Ap, rows, N);
        double alpha = rr / dot_all(p, Ap, rows);
#pragma omp parallel for schedule(static)
        for (i = 0; i < rows; i++) {
            x[i] += alpha * p[i];
            r[i] -= alpha * Ap[i];
        }
        double rr_new = dot_all(r, r, rows);
        double beta = rr_new / rr;
        rr = rr_new;
#pragma omp parallel for schedule(static)
        for (i = 0; i < rows; i++)
            p[i] = r[i] + beta * p[i];
        gather_all(p, rows, p_full, counts, displs);
        it++;
    }
    double loop = MPI_Wtime() - t0, cpu = process_cpu_seconds() - cpu0;
    double my[2] = {loop, comm_time}, slowest[2];
    MPI_Allreduce(my, slowest, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    double util = cpu / (loop * omp_get_max_threads()), util_sum;
    MPI_Reduce(&util, &util_sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    /* Настоящая невязка ||b - A x|| / ||b|| и ошибка ||x - x*|| / ||x*||. */
    gather_all(x, rows, p_full, counts, displs);
    matvec(A, p_full, Ap, rows, N);
    double res_local = 0.0, err_local = 0.0, ref_local = 0.0, sums[3], local[3];
    for (i = 0; i < rows; i++) {
        res_local += (b[i] - Ap[i]) * (b[i] - Ap[i]);
        err_local += (x[i] - xs[start + i]) * (x[i] - xs[start + i]);
        ref_local += xs[start + i] * xs[start + i];
    }
    local[0] = res_local;
    local[1] = err_local;
    local[2] = ref_local;
    MPI_Reduce(local, sums, 3, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double residual = sqrt(sums[0] / bb), error = sqrt(sums[1] / sums[2]);
        double per_it = it > 0 ? slowest[0] / it : 0.0;
        int threads = omp_get_max_threads();
        if (json) {
            printf("{\"prog\": \"cg\", \"p\": %d, \"t\": %d, \"N\": %ld, \"iterations\": %ld, \"loop_s\": %.6f, "
                   "\"iteration_ms\": %.6f, \"comm_ms\": %.6f, \"cpu_util\": %.3f, \"residual\": %.3e, \"error\": %.3e}\n",
                   size, threads, N, it, slowest[0], per_it * 1e3, it > 0 ? slowest[1] / it * 1e3 : 0.0,
                   util_sum / size, residual, error);
        } else {
            printf("processes %d x threads %d, N = %ld\n", size, threads, N);
            printf("iterations %ld, loop %.4f s (%.3f ms per iteration, communication %.3f ms)\n", it, slowest[0],
                   per_it * 1e3, it > 0 ? slowest[1] / it * 1e3 : 0.0);
            printf("CPU utilisation (CPU time / (wall time x threads)): %.2f\n", util_sum / size);
            printf("||b - A x|| / ||b|| = %.3e, ||x - x*|| / ||x*|| = %.3e\n", residual, error);
        }
    }
    free(A);
    free(xs);
    free(p_full);
    free(b);
    free(x);
    free(r);
    free(p);
    free(Ap);
    free(counts);
    free(displs);
    MPI_Finalize();
    return 0;
}
