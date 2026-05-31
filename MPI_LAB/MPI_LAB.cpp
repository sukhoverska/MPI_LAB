#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <windows.h>
#include "mpi.h"

#pragma warning(disable: 6387)
#pragma warning(disable: 6011)
#pragma warning(disable: 28020)
#pragma warning(disable: 4566)

#define MAX_VALUE 100

void bubble_sort(int* arr, int n)
{
    int i, j, tmp;
    for (i = 0; i < n - 1; i++)
        for (j = 0; j < n - i - 1; j++)
            if (arr[j] > arr[j + 1]) {
                tmp = arr[j]; arr[j] = arr[j + 1]; arr[j + 1] = tmp;
            }
}

void merge_arrays(int* left, int nl, int* right, int nr, int* out)
{
    int i = 0, j = 0, k = 0;
    while (i < nl && j < nr)
        out[k++] = (left[i] <= right[j]) ? left[i++] : right[j++];
    while (i < nl) out[k++] = left[i++];
    while (j < nr) out[k++] = right[j++];
}

void merge_all(int* arr, int total, int chunk_size)
{
    int* tmp = (int*)malloc(total * sizeof(int));
    if (tmp == NULL) return;
    int step, i, nl, nr;
    for (step = chunk_size; step < total; step *= 2) {
        for (i = 0; i < total; i += 2 * step) {
            nl = step;
            nr = (i + 2 * step <= total) ? step : (total - i - step);
            if (nr <= 0) { memcpy(tmp + i, arr + i, (size_t)nl * sizeof(int)); continue; }
            merge_arrays(arr + i, nl, arr + i + step, nr, tmp + i);
        }
        memcpy(arr, tmp, (size_t)total * sizeof(int));
    }
    free(tmp);
}

int is_sorted(int* arr, int n)
{
    int i;
    for (i = 1; i < n; i++)
        if (arr[i] < arr[i - 1]) return 0;
    return 1;
}

/* Run parallel sort with np processes using sub-communicator */
double run_parallel(int* src, int array_size, int np, int rank)
{
    /* Split communicator: first np ranks work, rest are idle */
    int color = (rank < np) ? 0 : MPI_UNDEFINED;
    MPI_Comm sub_comm;
    MPI_Comm_split(MPI_COMM_WORLD, color, rank, &sub_comm);

    if (sub_comm == MPI_COMM_NULL)
        return 0.0;  /* idle process */

    int sub_rank;
    MPI_Comm_rank(sub_comm, &sub_rank);
    int local_size = array_size / np;

    int* arr_copy = NULL;
    if (sub_rank == 0) {
        arr_copy = (int*)malloc((size_t)array_size * sizeof(int));
        if (arr_copy) memcpy(arr_copy, src, (size_t)array_size * sizeof(int));
    }

    int* local_arr = (int*)malloc((size_t)local_size * sizeof(int));
    if (local_arr == NULL) { MPI_Comm_free(&sub_comm); return 0.0; }

    MPI_Barrier(sub_comm);
    double t1 = MPI_Wtime();

    MPI_Scatter(arr_copy, local_size, MPI_INT,
        local_arr, local_size, MPI_INT,
        0, sub_comm);

    bubble_sort(local_arr, local_size);

    MPI_Barrier(sub_comm);

    MPI_Gather(local_arr, local_size, MPI_INT,
        arr_copy, local_size, MPI_INT,
        0, sub_comm);

    double t2 = MPI_Wtime();
    double elapsed = t2 - t1;

    if (sub_rank == 0) {
        merge_all(arr_copy, array_size, local_size);
        /* write result back so rank 0 can check */
        memcpy(src, arr_copy, (size_t)array_size * sizeof(int));
        free(arr_copy);
    }

    free(local_arr);
    MPI_Comm_free(&sub_comm);
    return elapsed;
}

/* ================================================================== */
int main(int argc, char* argv[])
{
    SetConsoleOutputCP(65001);
    SetConsoleCP(65001);

    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    /* Test array sizes — divisible by 1,2,4,8 */
    int test_sizes[] = { 256, 512, 1024, 2048, 4096, 8192 };
    int num_tests = 6;

    /* Process counts to test — only those <= available processes */
    int all_procs[] = { 1, 2, 4 };
    int num_configs = 3;

    /* Filter configs to available processes */
    int proc_counts[4];
    int num_valid = 0;
    int c;
    for (c = 0; c < num_configs; c++)
        if (all_procs[c] <= size)
            proc_counts[num_valid++] = all_procs[c];

    if (rank == 0) {
        printf("=== Parallel Bubble Sort via MPI ===\n");
        printf("Available processes: %d\n\n", size);

        /* Header */
        printf("%-10s  %-12s", "Array", "Serial(s)");
        for (c = 0; c < num_valid; c++)
            printf("  T(p=%d)(s)   S(p=%d)", proc_counts[c], proc_counts[c]);
        printf("\n");

        int header_len = 10 + 2 + 12;
        for (c = 0; c < num_valid; c++) header_len += 22;
        int hh;
        for (hh = 0; hh < header_len; hh++) printf("-");
        printf("\n");
    }

    int t;
    for (t = 0; t < num_tests; t++) {
        int array_size = test_sizes[t];

        /* Generate reproducible array */
        int* base_arr = NULL;
        double t_serial = 0.0;

        if (rank == 0) {
            base_arr = (int*)malloc((size_t)array_size * sizeof(int));
            if (base_arr == NULL) continue;

            srand(42 + t);
            int i;
            for (i = 0; i < array_size; i++)
                base_arr[i] = rand() % MAX_VALUE + 1;

            /* Serial measurement */
            int* sc = (int*)malloc((size_t)array_size * sizeof(int));
            if (sc) {
                memcpy(sc, base_arr, (size_t)array_size * sizeof(int));
                double s1 = MPI_Wtime();
                bubble_sort(sc, array_size);
                double s2 = MPI_Wtime();
                t_serial = s2 - s1;
                free(sc);
            }
        }
        else {
            base_arr = (int*)malloc((size_t)array_size * sizeof(int));
            if (base_arr == NULL) continue;
        }

        /* Broadcast base array to all */
        MPI_Bcast(base_arr, array_size, MPI_INT, 0, MPI_COMM_WORLD);

        double par_times[4] = { 0.0, 0.0, 0.0, 0.0 };

        for (c = 0; c < num_valid; c++) {
            int np = proc_counts[c];

            /* Fresh copy for each run */
            int* work_arr = (int*)malloc((size_t)array_size * sizeof(int));
            if (work_arr == NULL) continue;
            memcpy(work_arr, base_arr, (size_t)array_size * sizeof(int));

            double pt = run_parallel(work_arr, array_size, np, rank);

            if (rank == 0)
                par_times[c] = pt;

            free(work_arr);
            MPI_Barrier(MPI_COMM_WORLD);
        }

        if (rank == 0) {
            printf("%-10d  %-12.6f", array_size, t_serial);
            for (c = 0; c < num_valid; c++) {
                double sp = (par_times[c] > 0.0) ? t_serial / par_times[c] : 0.0;
                printf("  %-12.6f %-6.2fx", par_times[c], sp);
            }
            printf("\n");
        }

        free(base_arr);
    }

    if (rank == 0) {
        printf("\nS(p) = T_serial / T_parallel\n");
    }

    MPI_Finalize();
    return 0;
}