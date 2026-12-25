/*
 * Часть 2.1: гибридный «Hello World». Каждый поток каждого процесса сообщает свой номер и логический
 * процессор, на котором он работает. Строки потоков идут в случайном порядке, а сводку по процессам печатает
 * процесс 0, собрав данные через MPI_Gather.
 *
 * Запуск: mpiexec -n 2 -env OMP_NUM_THREADS 4 hello_hybrid.exe
 */
#include "common.h"

#define MAX_THREADS 64

int main(int argc, char **argv)
{
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    pin_domain();
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    char host[MPI_MAX_PROCESSOR_NAME];
    int host_len;
    MPI_Get_processor_name(host, &host_len);

    int info[MAX_THREADS][2];
    int team = 0;
#pragma omp parallel
    {
        int id = omp_get_thread_num();
        /* Немного работы, чтобы потоки успели разойтись по процессорам. */
        volatile double s = 0.0;
        for (int k = 0; k < 20000000; k++)
            s += k * 1e-9;
        if (id < MAX_THREADS) {
            info[id][0] = id;
            info[id][1] = current_cpu();
        }
#pragma omp critical
        {
            printf("MPI process %d/%d, OpenMP thread %d/%d\n", rank, size, id, omp_get_num_threads());
            fflush(stdout);
        }
#pragma omp single
        team = omp_get_num_threads();
    }

    int *all_teams = rank == 0 ? malloc(size * sizeof(int)) : NULL;
    int *all_info = rank == 0 ? malloc(size * MAX_THREADS * 2 * sizeof(int)) : NULL;
    MPI_Gather(&team, 1, MPI_INT, all_teams, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Gather(info, MAX_THREADS * 2, MPI_INT, all_info, MAX_THREADS * 2, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        const char *levels[] = {"SINGLE", "FUNNELED", "SERIALIZED", "MULTIPLE"};
        printf("\nhost %s, MPI_Init_thread: requested FUNNELED, provided %s\n", host,
               provided >= 0 && provided <= 3 ? levels[provided] : "?");
        int ok = 1;
        int expected = omp_get_max_threads();
        for (int r = 0; r < size; r++) {
            printf("process %d: %d threads, logical CPUs:", r, all_teams[r]);
            for (int t = 0; t < all_teams[r] && t < MAX_THREADS; t++)
                printf(" %d", all_info[(r * MAX_THREADS + t) * 2 + 1]);
            printf("\n");
            ok &= all_teams[r] == expected;
        }
        printf("every process has OMP_NUM_THREADS = %d threads: %s\n", expected, ok ? "OK" : "FAIL");
        free(all_teams);
        free(all_info);
    }
    MPI_Finalize();
    return 0;
}
