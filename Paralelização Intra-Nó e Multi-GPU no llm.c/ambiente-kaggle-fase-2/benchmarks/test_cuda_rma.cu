#include <cuda_runtime.h>
#include <mpi.h>
#include <stdio.h>
#include <math.h>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    cudaSetDevice(rank);

    if (rank == 0 && size >= 2) {
        int can_p2p = 0;
        cudaDeviceCanAccessPeer(&can_p2p, 0, 1);
        printf("[INFO] cudaDeviceCanAccessPeer(GPU0 -> GPU1) = %d\n", can_p2p);
    }

    const int N = 1024;
    float *d_src = nullptr, *d_win = nullptr;
    cudaMalloc(&d_src, N * sizeof(float));
    cudaMalloc(&d_win, N * sizeof(float));

    float h_init[N];
    for (int i = 0; i < N; ++i) h_init[i] = (rank == 0) ? 42.5f : 0.0f;
    cudaMemcpy(d_src, h_init, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_win, 0, N * sizeof(float));
    cudaDeviceSynchronize();

    MPI_Win win;
    MPI_Win_create(d_win, N * sizeof(float), sizeof(float), MPI_INFO_NULL, MPI_COMM_WORLD, &win);

    MPI_Win_fence(0, win);
    if (rank == 0 && size >= 2) {
        // Escrita unilateral direto da VRAM da GPU 0 para a VRAM da GPU 1
        MPI_Put(d_src, N, MPI_FLOAT, 1, 0, N, MPI_FLOAT, win);
    }
    MPI_Win_fence(0, win);

    if (rank == 1) {
        float h_check = -1.0f;
        cudaMemcpy(&h_check, d_win, sizeof(float), cudaMemcpyDeviceToHost);
        if (fabsf(h_check - 42.5f) < 1e-5f) {
            printf("[PASSOU] GPU 1 recebeu %.2f direto na VRAM via MPI-3 RMA!\n", h_check);
        } else {
            printf("[FALHOU] Esperado 42.50, recebido %.2f\n", h_check);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    MPI_Win_free(&win);
    cudaFree(d_src);
    cudaFree(d_win);
    MPI_Finalize();
    return 0;
}
