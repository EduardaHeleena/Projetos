#include <cuda_runtime.h>
#include <mpi.h>
#include <nccl.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>
#include "../src/rma_backend.cuh"

struct TensorCase {
    const char* layer_name;
    size_t nelem_fp32;
};

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, world_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    int dev_count = 0;
    cudaGetDeviceCount(&dev_count);
    int local_dev = rank % dev_count;
    cudaSetDevice(local_dev);

    // Inicializa NCCL
    ncclUniqueId id;
    if (rank == 0) ncclGetUniqueId(&id);
    MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
    ncclComm_t nccl_comm;
    ncclCommInitRank(&nccl_comm, world_size, id, rank);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    rma_backend_init(rank, world_size, local_dev);

    // Tamanhos reais dos tensores do GPT-2 124M (FP32 = 4 bytes/elem)
    std::vector<TensorCase> cases = {
        {"LayerNorm_weight_768",      768},         // 3 KB
        {"Attn_QKV_bias_2304",        2304},        // 9 KB
        {"MLP_fc_bias_3072",          3072},        // 12 KB
        {"Pos_Embedding_786K",        786432},      // 3 MB
        {"Attn_Proj_589K",            589824},      // 2.25 MB
        {"Attn_QKV_Weight_1.7M",      1769472},     // 6.75 MB
        {"MLP_FC_Weight_2.3M",        2359296},     // 9.0 MB
        {"Token_Embedding_38.6M",     38597376},    // 147.2 MB
        {"Full_Grad_Bucket_64M",      16777216}     // 64.0 MB (bucket tipico)
    };

    const int warmup = 10;
    const int iters = 50;
    const char* mode_name = getenv("LLMC_COMM_BACKEND") ? getenv("LLMC_COMM_BACKEND") : "NCCL";

    if (rank == 0) {
        printf("backend,gpus,layer,nelem,bytes,latency_us,algbw_gbs,busbw_gbs\n");
    }

    for (const auto& tc : cases) {
        size_t bytes = tc.nelem_fp32 * sizeof(float);
        float* d_buf = nullptr;
        cudaMalloc(&d_buf, bytes);
        cudaMemset(d_buf, 0, bytes);

        // Warmup
        for (int i = 0; i < warmup; ++i) {
            rma_dispatch_allreduce(d_buf, tc.nelem_fp32, ncclFloat32, nccl_comm, stream, true);
            cudaStreamSynchronize(stream);
        }
        MPI_Barrier(MPI_COMM_WORLD);

        double t0 = MPI_Wtime();
        for (int i = 0; i < iters; ++i) {
            rma_dispatch_allreduce(d_buf, tc.nelem_fp32, ncclFloat32, nccl_comm, stream, true);
            cudaStreamSynchronize(stream);
        }
        MPI_Barrier(MPI_COMM_WORLD);
        double t1 = MPI_Wtime();

        double avg_sec = (t1 - t0) / iters;
        double lat_us = avg_sec * 1e6;
        double algbw = (double)bytes / (avg_sec * 1e9);
        double busbw = algbw * (2.0 * (world_size - 1) / (double)world_size);

        if (rank == 0) {
            printf("%s,%d,%s,%zu,%zu,%.2f,%.4f,%.4f\n",
                   mode_name, world_size, tc.layer_name, tc.nelem_fp32, bytes, lat_us, algbw, busbw);
        }
        cudaFree(d_buf);
    }

    rma_backend_free();
    ncclCommDestroy(nccl_comm);
    cudaStreamDestroy(stream);
    MPI_Finalize();
    return 0;
}