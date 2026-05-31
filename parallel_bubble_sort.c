#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <mpi.h>

#define ARRAY_SIZE 32
#define MAX_VALUE  100

void bubble_sort(int *arr, int n) {
    int i, j, tmp;
    for (i = 0; i < n - 1; i++)
        for (j = 0; j < n - i - 1; j++)
            if (arr[j] > arr[j+1]) { tmp=arr[j]; arr[j]=arr[j+1]; arr[j+1]=tmp; }
}

void merge(int *left, int nl, int *right, int nr, int *out) {
    int i=0, j=0, k=0;
    while (i<nl && j<nr) out[k++]=(left[i]<=right[j])?left[i++]:right[j++];
    while (i<nl) out[k++]=left[i++];
    while (j<nr) out[k++]=right[j++];
}

void merge_all(int *arr, int total, int chunk_size) {
    int *tmp = (int*)malloc(total*sizeof(int));
    int step, i, nl, nr;
    for (step=chunk_size; step<total; step*=2) {
        for (i=0; i<total; i+=2*step) {
            nl=step;
            nr=(i+2*step<=total)?step:(total-i-step);
            if (nr<=0) { memcpy(tmp+i,arr+i,nl*sizeof(int)); continue; }
            merge(arr+i,nl,arr+i+step,nr,tmp+i);
        }
        memcpy(arr,tmp,total*sizeof(int));
    }
    free(tmp);
}

void print_array(const char *label, int *arr, int n) {
    int i;
    printf("%s: [", label);
    for (i=0; i<n; i++) printf("%s%d", i?", ":"", arr[i]);
    printf("]\n");
}

int is_sorted(int *arr, int n) {
    int i;
    for (i=1; i<n; i++) if (arr[i]<arr[i-1]) return 0;
    return 1;
}

int main(int argc, char *argv[]) {
    int rank, size;
    int *global_arr = NULL;
    int *local_arr;
    int local_size;
    double t_start, t_end;
    int i;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (ARRAY_SIZE % size != 0) {
        if (rank==0) fprintf(stderr,"???????: %d ?? ???????? ?? %d\n",ARRAY_SIZE,size);
        MPI_Finalize(); return 1;
    }

    local_size = ARRAY_SIZE / size;
    local_arr  = (int*)malloc(local_size*sizeof(int));

    if (rank==0) {
        global_arr = (int*)malloc(ARRAY_SIZE*sizeof(int));
        srand((unsigned int)time(NULL));
        for (i=0; i<ARRAY_SIZE; i++) global_arr[i]=rand()%MAX_VALUE+1;
        printf("=== ?????????? ?????????? ?????????? (MPI) ===\n");
        printf("????????: %d | ?????? ??????: %d | ?? ??????: %d\n\n",size,ARRAY_SIZE,local_size);
        print_array("??????? ?????", global_arr, ARRAY_SIZE);
        t_start = MPI_Wtime();
    }

    MPI_Scatter(global_arr,local_size,MPI_INT,local_arr,local_size,MPI_INT,0,MPI_COMM_WORLD);
    printf("?????? %d: ?????? ???? ???????...\n", rank);
    bubble_sort(local_arr, local_size);
    printf("?????? %d: ??????.\n", rank);
    MPI_Barrier(MPI_COMM_WORLD);
    MPI_Gather(local_arr,local_size,MPI_INT,global_arr,local_size,MPI_INT,0,MPI_COMM_WORLD);

    if (rank==0) {
        printf("\n???????????? ?????:\n");
        for (i=0; i<size; i++) {
            char label[32];
            sprintf(label,"  ???? ????.%d",i);
            print_array(label, global_arr+i*local_size, local_size);
        }
        merge_all(global_arr, ARRAY_SIZE, local_size);
        t_end = MPI_Wtime();
        printf("\n");
        print_array("?????????    ", global_arr, ARRAY_SIZE);
        printf("???????????  : %s\n", is_sorted(global_arr,ARRAY_SIZE)?"OK":"???????");
        printf("???          : %.6f ?\n", t_end-t_start);
        free(global_arr);
    }

    free(local_arr);
    MPI_Finalize();
    return 0;
}
