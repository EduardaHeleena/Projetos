#!/usr/bin/env bash
set -euo pipefail

NGPUS=${1:-2}
PRECISION=${2:-FP32} # Use FP32 em GPUs T4; BF16 em A100/RTX30xx/40xx
STEPS=20
BATCH=4
SEQ=512

echo "=== Compilando Microbenchmark RMA ==="
nvcc -O3 -std=c++17 benchmarks/microbench_rma.cu \
    -I$(dirname $(which mpicxx))/../include \
    -L$(dirname $(which mpicxx))/../lib \
    -lmpi -lnccl -o benchmarks/microbench_rma

echo "=== Compilando llm.c (train_gpt2cu) com PRECISION=${PRECISION} ==="
make -C llm.c train_gpt2cu PRECISION=${PRECISION}

echo "=== Parte A: Rodando Microbenchmark de Tensores do GPT-2 ==="
MICRO_CSV="results/logs/microbench_${NGPUS}gpu.csv"
rm -f "${MICRO_CSV}"

for MODE in HOST_STAGED MPI_RMA MPI_RMA_PASSIVE NCCL HYBRID; do
    echo "-> Microbenchmark: ${MODE}"
    if [ ! -f "${MICRO_CSV}" ]; then
        LLMC_COMM_BACKEND=${MODE} mpirun --allow-run-as-root -np ${NGPUS} \
            ./benchmarks/microbench_rma | grep -v "^\[RMA" > "${MICRO_CSV}"
    else
        LLMC_COMM_BACKEND=${MODE} mpirun --allow-run-as-root -np ${NGPUS} \
            ./benchmarks/microbench_rma | grep -v "^\[RMA" | tail -n +2 >> "${MICRO_CSV}"
    fi
done

echo "=== Parte B: Rodando Treino Real GPT-2 124M (1 GPU Baseline) ==="
./llm.c/train_gpt2cu \
    -i llm.c/dev/data/tinyshakespeare/tiny_shakespeare_train.bin \
    -j llm.c/dev/data/tinyshakespeare/tiny_shakespeare_val.bin \
    -b ${BATCH} -t ${SEQ} -d $((BATCH * SEQ * NGPUS)) -x ${STEPS} -v 250 -s 0 -z 0 \
    > "results/logs/train_1gpu_baseline.log" 2>&1

echo "=== Parte C: Rodando Treino Real GPT-2 124M (${NGPUS} GPUs nos 5 modos) ==="
for MODE in HOST_STAGED MPI_RMA MPI_RMA_PASSIVE NCCL HYBRID; do
    echo "-> Treino GPT-2 (${NGPUS} GPUs): ${MODE}"
    LLMC_COMM_BACKEND=${MODE} LLMC_RMA_THRESHOLD=65536 \
    mpirun --allow-run-as-root -np ${NGPUS} \
        ./llm.c/train_gpt2cu \
        -i llm.c/dev/data/tinyshakespeare/tiny_shakespeare_train.bin \
        -j llm.c/dev/data/tinyshakespeare/tiny_shakespeare_val.bin \
        -b ${BATCH} -t ${SEQ} -d $((BATCH * SEQ * NGPUS)) -x ${STEPS} -v 250 -s 0 -z 0 \
        > "results/logs/train_${NGPUS}gpu_${MODE}.log" 2>&1
done

echo "=== Concluido! Rode: python3 scripts/analyze_and_plot.py ${NGPUS} ==="