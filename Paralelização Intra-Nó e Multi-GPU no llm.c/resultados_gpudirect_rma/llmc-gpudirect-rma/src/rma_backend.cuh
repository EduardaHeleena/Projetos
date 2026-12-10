#ifndef LLMC_RMA_BACKEND_CUH
#define LLMC_RMA_BACKEND_CUH

#include <cuda_runtime.h>
#ifdef ENABLE_BF16
#include <cuda_bf16.h>
#endif
#include <mpi.h>
#include <nccl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

enum CommBackendMode {
    BACKEND_NCCL = 0,
    BACKEND_HOST_STAGED = 1,
    BACKEND_MPI_RMA_FENCE = 2,
    BACKEND_MPI_RMA_PASSIVE = 3,
    BACKEND_HYBRID = 4
};

struct RmaBackendState {
    CommBackendMode mode = BACKEND_NCCL;
    size_t hybrid_threshold_bytes = 65536; // 64 KiB padrao
    int rank = 0;
    int world_size = 1;
    bool initialized = false;
    bool profile_comm = false;
    double total_comm_ms = 0.0;

    // Janela MPI-3 RMA persistente na VRAM
    void* d_win_buf = nullptr;
    size_t win_capacity_bytes = 0;
    MPI_Win rma_win = MPI_WIN_NULL;

    // Buffer pinned na RAM para HOST_STAGED
    void* h_stage_buf = nullptr;
    size_t h_stage_capacity_bytes = 0;

    size_t count_rma_calls = 0;
    size_t count_nccl_calls = 0;
};

static RmaBackendState g_rma_state;

__device__ __forceinline__ float rma_to_float(float v) { return v; }
__device__ __forceinline__ float rma_from_float(float v, float*) { return v; }

#ifdef ENABLE_BF16
__device__ __forceinline__ float rma_to_float(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ __nv_bfloat16 rma_from_float(float v, __nv_bfloat16*) { return __float2bfloat16(v); }
#endif

template <typename T>
__global__ void rma_add_kernel(T* __restrict__ dst, const T* __restrict__ src, size_t n) {
    size_t idx = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (idx < n) {
        float sum = rma_to_float(dst[idx]) + rma_to_float(src[idx]);
        dst[idx] = rma_from_float(sum, (T*)nullptr);
    }
}

template <typename T>
__global__ void rma_scale_kernel(T* __restrict__ dst, float scale, size_t n) {
    size_t idx = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (idx < n) {
        float val = rma_to_float(dst[idx]) * scale;
        dst[idx] = rma_from_float(val, (T*)nullptr);
    }
}

static inline void rma_check_cuda(cudaError_t err, const char* file, int line) {
    if (err != cudaSuccess) {
        fprintf(stderr, "[RMA CUDA ERROR] %s:%d: %s\n", file, line, cudaGetErrorString(err));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}
#define RMA_CUDA_CHECK(x) rma_check_cuda((x), __FILE__, __LINE__)

static void rma_ensure_window_capacity(size_t needed_bytes) {
    if (needed_bytes <= g_rma_state.win_capacity_bytes && g_rma_state.d_win_buf != nullptr) {
        return;
    }
    if (g_rma_state.rma_win != MPI_WIN_NULL) {
        if (g_rma_state.mode == BACKEND_MPI_RMA_PASSIVE) {
            MPI_Win_unlock_all(g_rma_state.rma_win);
        }
        MPI_Win_free(&g_rma_state.rma_win);
        g_rma_state.rma_win = MPI_WIN_NULL;
    }
    if (g_rma_state.d_win_buf != nullptr) {
        RMA_CUDA_CHECK(cudaFree(g_rma_state.d_win_buf));
        g_rma_state.d_win_buf = nullptr;
    }

    size_t alloc_bytes = (needed_bytes < 16 * 1024 * 1024) ? (16 * 1024 * 1024) : needed_bytes;
    RMA_CUDA_CHECK(cudaMalloc(&g_rma_state.d_win_buf, alloc_bytes));
    RMA_CUDA_CHECK(cudaMemset(g_rma_state.d_win_buf, 0, alloc_bytes));
    RMA_CUDA_CHECK(cudaDeviceSynchronize());

    MPI_Win_create(g_rma_state.d_win_buf, (MPI_Aint)alloc_bytes, 1,
                   MPI_INFO_NULL, MPI_COMM_WORLD, &g_rma_state.rma_win);

    if (g_rma_state.mode == BACKEND_MPI_RMA_PASSIVE) {
        MPI_Win_lock_all(0, g_rma_state.rma_win);
    }
    g_rma_state.win_capacity_bytes = alloc_bytes;
}

static void rma_ensure_host_capacity(size_t needed_bytes) {
    if (needed_bytes <= g_rma_state.h_stage_capacity_bytes && g_rma_state.h_stage_buf != nullptr) {
        return;
    }
    if (g_rma_state.h_stage_buf != nullptr) {
        RMA_CUDA_CHECK(cudaFreeHost(g_rma_state.h_stage_buf));
    }
    RMA_CUDA_CHECK(cudaMallocHost(&g_rma_state.h_stage_buf, needed_bytes));
    g_rma_state.h_stage_capacity_bytes = needed_bytes;
}

static void rma_backend_init(int rank, int world_size, int local_device) {
    if (g_rma_state.initialized) return;
    g_rma_state.rank = rank;
    g_rma_state.world_size = world_size;

    const char* env_mode = getenv("LLMC_COMM_BACKEND");
    if (env_mode != nullptr) {
        if (strcmp(env_mode, "HOST_STAGED") == 0)          g_rma_state.mode = BACKEND_HOST_STAGED;
        else if (strcmp(env_mode, "MPI_RMA") == 0)         g_rma_state.mode = BACKEND_MPI_RMA_FENCE;
        else if (strcmp(env_mode, "MPI_RMA_PASSIVE") == 0) g_rma_state.mode = BACKEND_MPI_RMA_PASSIVE;
        else if (strcmp(env_mode, "HYBRID") == 0)          g_rma_state.mode = BACKEND_HYBRID;
        else                                               g_rma_state.mode = BACKEND_NCCL;
    }

    const char* env_thresh = getenv("LLMC_RMA_THRESHOLD");
    if (env_thresh != nullptr) {
        g_rma_state.hybrid_threshold_bytes = (size_t)atol(env_thresh);
    }

    const char* env_prof = getenv("LLMC_PROFILE_COMM");
    if (env_prof != nullptr && strcmp(env_prof, "1") == 0) {
        g_rma_state.profile_comm = true;
    }

    // Habilita acesso P2P quando suportado pelo hardware/hypervisor
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 1) {
        for (int peer = 0; peer < dev_count; ++peer) {
            if (peer == local_device) continue;
            int can_access = 0;
            cudaDeviceCanAccessPeer(&can_access, local_device, peer);
            if (can_access) {
                cudaError_t p2p_err = cudaDeviceEnablePeerAccess(peer, 0);
                if (p2p_err == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
            }
        }
    }

    if (world_size > 1 && (g_rma_state.mode == BACKEND_MPI_RMA_FENCE ||
                           g_rma_state.mode == BACKEND_MPI_RMA_PASSIVE ||
                           g_rma_state.mode == BACKEND_HYBRID)) {
        rma_ensure_window_capacity(80 * 1024 * 1024); // Pre-aloca 80 MB na janela VRAM
    }

    if (rank == 0) {
        const char* names[] = {"NCCL", "HOST_STAGED", "MPI_RMA_FENCE", "MPI_RMA_PASSIVE", "HYBRID"};
        printf("[RMA-BACKEND] Modo: %s | GPUs: %d | Threshold: %zu B | ProfileComm: %d\n",
               names[g_rma_state.mode], world_size, g_rma_state.hybrid_threshold_bytes,
               (int)g_rma_state.profile_comm);
    }
    g_rma_state.initialized = true;
}

static void rma_backend_free() {
    if (!g_rma_state.initialized) return;
    if (g_rma_state.rank == 0) {
        printf("[RMA-BACKEND] Chamadas RMA: %zu | Chamadas NCCL: %zu\n",
               g_rma_state.count_rma_calls, g_rma_state.count_nccl_calls);
        if (g_rma_state.profile_comm) {
            printf("[RMA-PROFILE] total_comm_ms=%.3f calls=%zu\n",
                   g_rma_state.total_comm_ms,
                   g_rma_state.count_rma_calls + g_rma_state.count_nccl_calls);
        }
    }
    if (g_rma_state.rma_win != MPI_WIN_NULL) {
        if (g_rma_state.mode == BACKEND_MPI_RMA_PASSIVE) {
            MPI_Win_unlock_all(g_rma_state.rma_win);
        }
        MPI_Win_free(&g_rma_state.rma_win);
        g_rma_state.rma_win = MPI_WIN_NULL;
    }
    if (g_rma_state.d_win_buf != nullptr) {
        cudaFree(g_rma_state.d_win_buf);
        g_rma_state.d_win_buf = nullptr;
    }
    if (g_rma_state.h_stage_buf != nullptr) {
        cudaFreeHost(g_rma_state.h_stage_buf);
        g_rma_state.h_stage_buf = nullptr;
    }
    g_rma_state.initialized = false;
}

static inline void rma_put_sync(const void* send_ptr, size_t nbytes, int target_rank, size_t target_disp_bytes) {
    if (g_rma_state.mode == BACKEND_MPI_RMA_PASSIVE) {
        MPI_Barrier(MPI_COMM_WORLD);
        MPI_Put(send_ptr, (int)nbytes, MPI_BYTE, target_rank,
                (MPI_Aint)target_disp_bytes, (int)nbytes, MPI_BYTE, g_rma_state.rma_win);
        MPI_Win_flush(target_rank, g_rma_state.rma_win);
        MPI_Barrier(MPI_COMM_WORLD);
    } else {
        MPI_Win_fence(MPI_MODE_NOPRECEDE, g_rma_state.rma_win);
        MPI_Put(send_ptr, (int)nbytes, MPI_BYTE, target_rank,
                (MPI_Aint)target_disp_bytes, (int)nbytes, MPI_BYTE, g_rma_state.rma_win);
        MPI_Win_fence(MPI_MODE_NOSUCCEED, g_rma_state.rma_win);
    }
}

template <typename T>
static void allreduce_host_staged(T* d_buf, size_t nelem, cudaStream_t stream, bool do_avg) {
    size_t nbytes = nelem * sizeof(T);
    rma_ensure_host_capacity(nbytes);
    RMA_CUDA_CHECK(cudaMemcpyAsync(g_rma_state.h_stage_buf, d_buf, nbytes, cudaMemcpyDeviceToHost, stream));
    RMA_CUDA_CHECK(cudaStreamSynchronize(stream));

    if constexpr (sizeof(T) == 4) {
        MPI_Allreduce(MPI_IN_PLACE, g_rma_state.h_stage_buf, (int)nelem, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
        if (do_avg) {
            float* ptr = (float*)g_rma_state.h_stage_buf;
            float inv_p = 1.0f / (float)g_rma_state.world_size;
            for (size_t i = 0; i < nelem; ++i) ptr[i] *= inv_p;
        }
    }
#ifdef ENABLE_BF16
    else {
        float* tmp = (float*)malloc(nelem * sizeof(float));
        __nv_bfloat16* h_bf = (__nv_bfloat16*)g_rma_state.h_stage_buf;
        for (size_t i = 0; i < nelem; ++i) tmp[i] = __bfloat162float(h_bf[i]);
        MPI_Allreduce(MPI_IN_PLACE, tmp, (int)nelem, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
        float inv_p = do_avg ? (1.0f / (float)g_rma_state.world_size) : 1.0f;
        for (size_t i = 0; i < nelem; ++i) h_bf[i] = __float2bfloat16(tmp[i] * inv_p);
        free(tmp);
    }
#endif

    RMA_CUDA_CHECK(cudaMemcpyAsync(d_buf, g_rma_state.h_stage_buf, nbytes, cudaMemcpyHostToDevice, stream));
    RMA_CUDA_CHECK(cudaStreamSynchronize(stream));
    g_rma_state.count_rma_calls++;
}

template <typename T>
static void allreduce_mpi_rma_ring(T* d_buf, size_t nelem, cudaStream_t stream, bool do_avg) {
    int P = g_rma_state.world_size;
    int r = g_rma_state.rank;
    if (P <= 1 || nelem == 0) return;

    RMA_CUDA_CHECK(cudaStreamSynchronize(stream));

    if (nelem < (size_t)P) {
        size_t nbytes = nelem * sizeof(T);
        rma_ensure_window_capacity(nbytes * P);
        T* win_t = (T*)g_rma_state.d_win_buf;
        rma_put_sync(d_buf, nbytes, 0, (size_t)r * nbytes);
        if (r == 0) {
            for (int src = 1; src < P; ++src) {
                rma_add_kernel<<<1, 32, 0, stream>>>(d_buf, win_t + (size_t)src * nelem, nelem);
            }
            if (do_avg) {
                rma_scale_kernel<<<1, 32, 0, stream>>>(d_buf, 1.0f / (float)P, nelem);
            }
            RMA_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        for (int dst = 1; dst < P; ++dst) {
            if (r == 0) {
                rma_put_sync(d_buf, nbytes, dst, 0);
            } else {
                // Participa da sincronizacao coletiva do passo
                if (g_rma_state.mode == BACKEND_MPI_RMA_PASSIVE) {
                    MPI_Barrier(MPI_COMM_WORLD);
                    MPI_Barrier(MPI_COMM_WORLD);
                } else {
                    MPI_Win_fence(MPI_MODE_NOPRECEDE, g_rma_state.rma_win);
                    MPI_Win_fence(MPI_MODE_NOSUCCEED, g_rma_state.rma_win);
                }
            }
        }
        if (r != 0) {
            RMA_CUDA_CHECK(cudaMemcpyAsync(d_buf, win_t, nbytes, cudaMemcpyDeviceToDevice, stream));
            RMA_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        g_rma_state.count_rma_calls++;
        return;
    }

    size_t base_chunk = nelem / (size_t)P;
    size_t rem = nelem % (size_t)P;
    auto chunk_offset = [&](int c) -> size_t {
        return (size_t)c * base_chunk + ((size_t)c < rem ? (size_t)c : rem);
    };
    auto chunk_len = [&](int c) -> size_t {
        return base_chunk + ((size_t)c < rem ? 1 : 0);
    };

    size_t max_chunk_bytes = (base_chunk + 1) * sizeof(T);
    rma_ensure_window_capacity(max_chunk_bytes);
    T* d_recv = (T*)g_rma_state.d_win_buf;
    int next_rank = (r + 1) % P;
    const int threads = 256;

    // FASE 1: Reduce-Scatter no anel (P - 1 passos)
    for (int s = 0; s < P - 1; ++s) {
        int send_c = (r - s + P) % P;
        int recv_c = (r - s - 1 + P) % P;
        size_t send_bytes = chunk_len(send_c) * sizeof(T);
        rma_put_sync(d_buf + chunk_offset(send_c), send_bytes, next_rank, 0);

        size_t rlen = chunk_len(recv_c);
        int blocks = (int)((rlen + threads - 1) / threads);
        rma_add_kernel<<<blocks, threads, 0, stream>>>(d_buf + chunk_offset(recv_c), d_recv, rlen);
        RMA_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // FASE 2: AllGather no anel (P - 1 passos)
    for (int s = 0; s < P - 1; ++s) {
        int send_c = (r - s + 1 + P) % P;
        int recv_c = (r - s + P) % P;
        size_t send_bytes = chunk_len(send_c) * sizeof(T);
        rma_put_sync(d_buf + chunk_offset(send_c), send_bytes, next_rank, 0);

        size_t rbytes = chunk_len(recv_c) * sizeof(T);
        RMA_CUDA_CHECK(cudaMemcpyAsync(d_buf + chunk_offset(recv_c), d_recv, rbytes, cudaMemcpyDeviceToDevice, stream));
        RMA_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    if (do_avg) {
        int blocks = (int)((nelem + threads - 1) / threads);
        rma_scale_kernel<<<blocks, threads, 0, stream>>>(d_buf, 1.0f / (float)P, nelem);
        RMA_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    g_rma_state.count_rma_calls++;
}

// Roteador para 1 tensor (usado pelo microbenchmark)
template <typename T>
static void rma_dispatch_allreduce(T* d_buf, size_t nelem, ncclDataType_t nccl_dtype,
                                   ncclComm_t nccl_comm, cudaStream_t stream, bool do_avg = true) {
    if (g_rma_state.world_size <= 1) return;
    size_t nbytes = nelem * sizeof(T);
    CommBackendMode active = g_rma_state.mode;
    if (active == BACKEND_HYBRID) {
        active = (nbytes <= g_rma_state.hybrid_threshold_bytes) ? BACKEND_MPI_RMA_FENCE : BACKEND_NCCL;
    }

    switch (active) {
        case BACKEND_HOST_STAGED:
            allreduce_host_staged(d_buf, nelem, stream, do_avg);
            break;
        case BACKEND_MPI_RMA_FENCE:
        case BACKEND_MPI_RMA_PASSIVE:
            allreduce_mpi_rma_ring(d_buf, nelem, stream, do_avg);
            break;
        case BACKEND_NCCL:
        default:
            ncclAllReduce(d_buf, d_buf, nelem, nccl_dtype, do_avg ? ncclAvg : ncclSum, nccl_comm, stream);
            g_rma_state.count_nccl_calls++;
            break;
    }
}

// Roteador em lote seguro para ncclGroupStart/End (usado pelo llmc/zero.cuh)
template <size_t N, typename T>
static void rma_dispatch_gradient_group(T* const (&pointers)[N],
                                        const size_t (&pointers_sizes)[N],
                                        ncclDataType_t nccl_dtype,
                                        ncclComm_t nccl_comm,
                                        cudaStream_t stream,
                                        bool do_avg = true) {
    if (g_rma_state.world_size <= 1) return;

    double t0 = 0.0;
    if (g_rma_state.profile_comm) {
        RMA_CUDA_CHECK(cudaStreamSynchronize(stream));
        t0 = MPI_Wtime();
    }

    // 1) Agrupa todos os tensores NCCL dentro de um unico ncclGroup
    bool has_nccl = false;
    for (size_t i = 0; i < N; ++i) {
        size_t nbytes = pointers_sizes[i] * sizeof(T);
        bool use_nccl = (g_rma_state.mode == BACKEND_NCCL) ||
                        (g_rma_state.mode == BACKEND_HYBRID && nbytes > g_rma_state.hybrid_threshold_bytes);
        if (use_nccl) {
            if (!has_nccl) {
                ncclGroupStart();
                has_nccl = true;
            }
            ncclAllReduce(pointers[i], pointers[i], pointers_sizes[i],
                          nccl_dtype, do_avg ? ncclAvg : ncclSum, nccl_comm, stream);
            g_rma_state.count_nccl_calls++;
        }
    }
    if (has_nccl) {
        ncclGroupEnd();
    }

    // 2) Executa tensores HOST_STAGED ou MPI_RMA fora do ncclGroup
    for (size_t i = 0; i < N; ++i) {
        size_t nbytes = pointers_sizes[i] * sizeof(T);
        CommBackendMode active = g_rma_state.mode;
        if (active == BACKEND_HYBRID) {
            if (nbytes > g_rma_state.hybrid_threshold_bytes) continue;
            active = BACKEND_MPI_RMA_FENCE;
        } else if (active == BACKEND_NCCL) {
            continue;
        }

        if (active == BACKEND_HOST_STAGED) {
            allreduce_host_staged(pointers[i], pointers_sizes[i], stream, do_avg);
        } else {
            allreduce_mpi_rma_ring(pointers[i], pointers_sizes[i], stream, do_avg);
        }
    }

    if (g_rma_state.profile_comm) {
        RMA_CUDA_CHECK(cudaStreamSynchronize(stream));
        g_rma_state.total_comm_ms += (MPI_Wtime() - t0) * 1000.0;
    }
}

#endif // LLMC_RMA_BACKEND_CUH
