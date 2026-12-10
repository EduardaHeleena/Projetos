#!/usr/bin/env bash
set -euo pipefail

echo "=== 1. Verificando GPUs e Topologia PCIe/NVLink ==="
nvidia-smi
nvidia-smi topo -m || true

echo "=== 2. Verificando CUDA-Aware MPI (OpenMPI / UCX) ==="
which mpirun nvcc
ompi_info --parsable --all 2>/dev/null | grep -E "mpi_built_with_cuda_support|opal_built_with_cuda_support" || echo "Aviso: verifique suporte CUDA-Aware manualmente."

echo "=== 3. Clonando karpathy/llm.c (se ainda nao existir) ==="
if [ ! -d "llm.c" ]; then
    git clone https://github.com/karpathy/llm.c.git llm.c
fi

echo "=== 4. Baixando dataset tinyshakespeare e pesos iniciais GPT-2 124M ==="
cd llm.c
python3 dev/data/tinyshakespeare.py
python3 train_gpt2.py --write_tensors 1 --num_iterations 0
cd ..

mkdir -p results/logs results/profiles results/figures
echo "=== Ambiente pronto! Aplique o patch descrito em src/zero_cuh_patch.md antes de rodar os benchmarks. ==="