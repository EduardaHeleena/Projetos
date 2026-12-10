#!/usr/bin/env bash
set -euo pipefail

NGPUS=${1:-2}
BATCH=4
SEQ=512

for MODE in HOST_STAGED MPI_RMA NCCL; do
    echo "=== Coletando trace Nsight Systems para ${MODE} ==="
    LLMC_COMM_BACKEND=${MODE} \
    nsys profile \
        --trace=cuda,nvtx,mpi,osrt \
        --mpi-impl=openmpi \
        --cuda-memory-usage=true \
        --force-overwrite=true \
        -o "results/profiles/gpt2_${NGPUS}gpu_${MODE}" \
        mpirun --allow-run-as-root -np ${NGPUS} \
            ./llm.c/train_gpt2cu \
            -i llm.c/dev/data/tinyshakespeare/tiny_shakespeare_train.bin \
            -j llm.c/dev/data/tinyshakespeare/tiny_shakespeare_val.bin \
            -b ${BATCH} -t ${SEQ} -d $((BATCH * SEQ * NGPUS)) -x 5 -v 250 -s 0 -z 0

    # Exporta estatisticas de chamadas CUDA/memcpy em texto para citar no artigo
    nsys stats --report cuda_gpu_mem_time_sum,cuda_gpu_kern_sum \
        "results/profiles/gpt2_${NGPUS}gpu_${MODE}.nsys-rep" \
        > "results/profiles/stats_${MODE}.txt"
done

echo "Abra os arquivos .nsys-rep no Nsight Systems GUI para tirar os prints da timeline."