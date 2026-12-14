# Paralelização Intra-Nó e Multi-GPU no `karpathy/llm.c`

Estudo prático e implementação de técnicas de **Programação Paralela e Distribuída (PPD)** aplicadas ao treinamento do modelo **GPT-2 124M** em C e CUDA puros sobre o repositório [`karpathy/llm.c`](https://github.com/karpathy/llm.c).

O projeto conecta toda a hierarquia de paralelismo em um único código-base real — da paralelização de laços na CPU e hierarquia de memória em 1 GPU até a implementação própria de comunicação direta entre VRAMs em múltiplas GPUs via **MPI-3 RMA GPU-Direct**.

---

## Visão Geral: As Duas Frentes do Projeto

| Frente | Nível de Paralelismo | Foco Técnico | Status |
| :--- | :--- | :--- | :--- |
| **Frente 1 — Intra-Nó (Computação)** | **CPU (OpenMP)** & **1 GPU (CUDA)** | Decomposição de laços e prevenção de *race conditions* em `train_gpt2.c` (`matmul_forward`/`matmul_backward`, `collapse(2)`); comparação das 4 estratégias CUDA em `dev/cuda/matmul_forward.cu` (kernel básico, `cuBLAS`, `cuBLASLt` com epílogo fusionado e *tiling* manual `16×16`/`128×128` em `__shared__` + `warpReduceSum`). | Em consolidação (benchmarks OpenMP e 1 GPU) |
| **Frente 2 — Multi-GPU (Comunicação)** | **2 GPUs (MPI-3 RMA GPU-Direct)** | Implementação de backend plugável (`src/rma_backend.cuh`) integrado ao `llmc/zero.cuh`, abrindo o `AllReduce` de gradientes com *Ring AllReduce* próprio (`MPI_Put` em janela persistente `MPI_Win` na VRAM + kernels CUDA de redução) e comparando 5 modos em hardware real. | **Concluída e validada em 2× NVIDIA Tesla T4** |

---

## Arquitetura da Frente 2 (`src/rma_backend.cuh`)

No `llm.c`, o treinamento distribuído via *Data Parallelism* (SPMD) sincroniza os **148 tensores de gradiente por iteração** ao final do *backward pass* dentro de `llmc/zero.cuh`. Nosso módulo intercepta o `AllReduce` (`zero_stage == 0`) em 4 pontos cirúrgicos, permitindo alternar em tempo de execução pela variável `LLMC_COMM_BACKEND`:

1. **`HOST_STAGED` (Piso de referência):** copia gradientes da VRAM para buffer *pinned* na RAM (`DtoH`), reduz na CPU com `MPI_Allreduce` e devolve para a GPU (`HtoD`).
2. **`MPI_RMA` (Ativo — `MPI_Win_fence`):** nossa implementação principal de *Ring AllReduce* (*Reduce-Scatter* + *AllGather*) sobre **CUDA-Aware MPI-3 RMA**, expondo uma janela persistente de **80 MB** direto na VRAM (`MPI_Win_create`), transferindo fatias unilateralmente via `MPI_Put` e reduzindo em paralelo na própria GPU com `rma_add_kernel` e `rma_scale_kernel`.
3. **`MPI_RMA_PASSIVE` (Passivo — `MPI_Win_lock_all` + `MPI_Win_flush`):** mesma lógica de anel, porém usando sincronização passiva com barreiras explícitas (`MPI_Barrier`) para comparar o custo de sincronização do padrão MPI-3.
4. **`NCCL` (Teto de referência):** coletivo nativo da NVIDIA usado originalmente pelo `llm.c` dentro de `ncclGroupStart/End`.
5. **`HYBRID` (Roteador por limiar):** separa chamadas NCCL (dentro de `ncclGroup`) das chamadas RMA (fora do grupo, evitando *deadlock*), despachando tensores `<= 64 KiB` via `MPI_RMA` e maiores via `NCCL`.

---

## Ambiente Experimental Validado (Frente 2)

* **Hardware:** Kaggle Notebooks com **2× NVIDIA Tesla T4** (`15.360 MiB` VRAM cada, arquitetura Turing `sm_75`, afinidade CPU `0–3`, nó NUMA `0`).
* **Interconexão:** **PCIe Gen3 x16** (pico teórico unidirecional de `15,75 GB/s`), topologia `PHB` (*PCIe Host Bridge*) verificada com `nvidia-smi topo -m` e acesso P2P direto confirmado via `cudaDeviceCanAccessPeer(GPU0 -> GPU1) = 1`.
* **Pilha de Software:** **CUDA 13.0** (`V13.0.88`), **OpenMPI 5.0.11** (CUDA-Aware com `opal_built_with_cuda_support=true` e `mca:osc:ucx`), **UCX 1.22.0**, **NCCL 2.32.7.1** (via `micromamba`) e **NVIDIA Nsight Systems** (`nsys`).
* **Workload:** GPT-2 124M (`124.475.904` parâmetros, `474 MiB` em `FP32`), dataset `tinyshakespeare`, `B = 4`, `T = 512`, lote global fixo `D = 4096` tokens (`grad_accum=2` em 1 GPU; `grad_accum=1` em 2 GPUs), 20 passos (`2.960` chamadas `AllReduce`).

---

## Resultados Experimentais (2× NVIDIA Tesla T4)

### 1. Corretude Numérica (Zero *Race Condition*)

Em todos os 20 passos do treinamento real do GPT-2 124M, os cinco backends produziram exatamente a mesma curva de *loss* até a sexta casa decimal (**`max |Loss - Loss_NCCL| = 0,000000e+00`**; ex.: Passo 1 = `4,459328`, Passo 10 = `3,653716`, Passo 20 = `3,853645`), comprovando equivalência numérica exata da sincronização.

### 2. Microbenchmark de Comunicação ($\alpha$-$\beta$ e *Bus Bandwidth*)

| Backend | $\alpha$ ($\mu$s) | $\beta$ (ns/B) | Banda Assintótica (GB/s) | Pico BusBW (GB/s) | % Pico PCIe |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `HOST_STAGED` | 44,10 | 0,8776 | 1,14 | 1,69 | 10,7% |
| **`MPI_RMA` (Ativo)** | **324,89** | **0,1600** | **6,25** | **4,49** | **28,5%** |
| `MPI_RMA_PASSIVE` | 324,31 | 0,0719 | 13,90 | 4,48 | 28,5% |
| `NCCL` | 43,54 | 0,4631 | 2,16 | 4,06 | 25,8% |
| `HYBRID` | 320,84 | 0,2450 | 4,08 | 4,06 | 25,8% |

### 3. Treinamento Fim-a-Fim, Escalabilidade e Telemetria

| Configuração | Tempo Médio $\pm$ DP (ms) | P95 (ms) | Throughput (tok/s) | Speedup vs. 1 GPU | Eficiência (%) | Uso GPU (%) | Pico VRAM (MB) | Eficiência (tok/J) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 GPU (Serial) | 991,07 $\pm$ 19,42 | 1013,38 | 4201,1 | 1,000× | 100,0% | — | — | — |
| `HOST_STAGED` | 843,76 $\pm$ 13,16 | 855,67 | 4882,8 | 1,175× | 58,7% | 67,5% | 4739 | 40,56 |
| **`MPI_RMA` (Ativo)** | **704,36 $\pm$ 11,88** | **721,03** | **5880,1** | **1,407×** | **70,4%** | **76,9%** | **4819** | **47,54** |
| `MPI_RMA_PASSIVE` | 770,52 $\pm$ 14,08 | 793,36 | 5376,4 | 1,286× | 64,3% | 75,1% | 4819 | 43,90 |
| `NCCL` (Nativo) | 664,92 $\pm$ 2,28 | 667,84 | 6158,7 | 1,491× | 74,5% | 83,4% | 4739 | 49,35 |
| `HYBRID` | 717,32 $\pm$ 9,39 | 730,66 | 5752,2 | 1,382× | 69,1% | 81,3% | 4819 | 46,38 |

### Principais Achados de PPD

* **Ganho direto de eliminar a CPU do caminho de dados:** o `MPI_RMA` (Ativo) entregou **+20,4% de vazão** sobre o `HOST_STAGED` (`5880,1` vs. `4882,8 tok/s`), elevou a eficiência paralela de `58,7%` para `70,4%`, alcançou **95,5% do desempenho do NCCL** e aumentou a eficiência energética em **+17,2%** (`47,54` vs. `40,56 tok/J`), pagando exatamente **+80 MB** de VRAM pela janela persistente `MPI_Win`.
* ***Data Path* vs. *Control Path* (achado central):** nos tensores grandes, o `MPI_RMA` alcançou **4,49 GB/s** (`2,66×` o `HOST_STAGED`), superando o pico do próprio `NCCL` (`4,06 GB/s`) na topologia `PHB`. Porém, nos tensores pequenos (`3–12 KiB`), a latência fixa do RMA (`~325 µs` vs. `43,5 µs` do `NCCL`) dominou porque a CPU ainda coordena `cudaStreamSynchronize()` e `MPI_Win_fence` — o que também impede sobreposição (*overlap*) de cálculo e envio.
* **Sincronização Ativa vs. Passiva e *Crossover* Híbrido:** o modo `MPI_RMA_PASSIVE` foi mais lento (`770,52 ms`) devido às barreiras extras (`2× MPI_Barrier` + `MPI_Win_flush`) por passo do anel. Já o modo `HYBRID` (`717,32 ms`) evidenciou um ponto de cruzamento inverso ao esperado: nessa topologia, o despacho ótimo é `NCCL` agrupado para tensores pequenos e `MPI_RMA` para tensores grandes.

---

## Visualizações Geradas (`results/figures/`)

| Validação Numérica (`fig4_corretude_loss.png`) | Throughput e Speedup (`fig3_throughput_speedup.png`) |
| :---: | :---: |
| ![Corretude da curva de loss](ambiente-kaggle-fase-2/results/figures/fig4_corretude_loss.png) | ![Throughput e Speedup](ambiente-kaggle-fase-2/results/figures/fig3_throughput_speedup.png) |

| Latência Log-Log (`fig1_latencia.png`) | Bus Bandwidth no PCIe (`fig2_busbw.png`) |
| :---: | :---: |
| ![Latência AllReduce](ambiente-kaggle-fase-2/results/figures/fig1_latencia.png) | ![Largura de Banda Efetiva](ambiente-kaggle-fase-2/results/figures/fig2_busbw.png) |

| Utilização das GPUs (`fig6a_gpu_util.png`) | Eficiência Energética (`fig6b_energia.png`) |
| :---: | :---: |
| ![Utilização média das GPUs](ambiente-kaggle-fase-2/results/figures/fig6a_gpu_util.png) | ![Eficiência Energética](ambiente-kaggle-fase-2/results/figures/fig6b_energia.png) |

*Estabilidade (*jitter*) por iteração disponível em [`results/figures/fig7_boxplot_jitter.png`](ambiente-kaggle-fase-2/results/figures/fig7_boxplot_jitter.png).*

---

## Estrutura do Projeto

```text
Paralelização Intra-Nó e Multi-GPU no llm.c/
├── README.md
├── ambiente-fase-1/                              # Frente 1: OpenMP (CPU) e 4 versões CUDA (1 GPU)
│   └── texto.txt                                 # Espaço reservado para os artefatos da Fase 1
├── ambiente-kaggle-fase-2/                       # Frente 2: MPI-3 RMA GPU-Direct (2× Tesla T4)
│   ├── ppd-notebook.ipynb                        # Pipeline reproduzível completo no Kaggle
│   ├── src/
│   │   └── rma_backend.cuh                       # Backend MPI-3 RMA, HOST_STAGED, NCCL e HYBRID
│   ├── benchmarks/
│   │   ├── test_cuda_rma.cu                      # Smoke test: P2P + MPI_Put direto VRAM->VRAM
│   │   └── microbench_rma.cu                     # Microbenchmark nos 9 tamanhos de tensores do GPT-2
│   ├── scripts/
│   │   └── collect_telemetry.py                  # Coletor paralelo de telemetria via nvidia-smi (200 ms)
│   └── results/
│       ├── figures/                              # 7 gráficos em 300 DPI (fig1, fig2, fig3, fig4, fig6a, fig6b, fig7)
│       └── logs/                                 # Logs de treino (.log), telemetria e tabelas consolidadas (.csv)
└── docs/
    ├── Paralelização Intra-Nó e Multi-GPU no llm.c.pptx
    ├── Proposta de Trabalho Unificada — Paralelização Intra-Nó e Multi-GPU no llm.c.pdf
    └── artigo/
        ├── Artigo_PPD.pdf                        # Artigo final compilado no padrão IEEE
        └── Artigo_PPD.zip                        # Fonte LaTeX (.tex) e figuras para compilação
```

---

## Como Reproduzir (Kaggle — 2× NVIDIA Tesla T4)

O fluxo oficial e validado está concentrado em **`ppd-notebook.ipynb`**:

1. Crie um notebook no Kaggle com **Accelerator: `GPU T4 x2`** e **Internet: `On`**.
2. Execute as células em ordem:
   * **Células 1–3:** diagnóstico PCIe (`nvidia-smi topo -m`), instalação isolada de `openmpi`, `ucx` e `nccl` via `micromamba` em `/tmp/rma_env` e *smoke test* `test_cuda_rma.cu` (esperado: `[PASSOU] GPU 1 recebeu 42.50 direto na VRAM via MPI-3 RMA!`).
   * **Células 4–6:** clone de `karpathy/llm.c`, download do *starter pack* (`gpt2_124M.bin` e `tinyshakespeare`), geração de `src/rma_backend.cuh` e aplicação automática do patch em `llm.c/llmc/zero.cuh`.
   * **Célula 7:** patch de compatibilidade para CUDA 13.0 (`cudaMemAdvise`), link de `libnvidia-ml.so` e compilação de `benchmarks/microbench_rma` e `llm.c/train_gpt2cu` (`-DMULTI_GPU -DUSE_MPI -DENABLE_FP32`, `sm_75`).
   * **Células 8–10:** execução do microbenchmark, treino real (1 GPU + 5 modos em 2 GPUs com telemetria) e profiling no Nsight Systems (`nsys`).
   * **Células 11–12:** regressão $\alpha$-$\beta$, geração das tabelas CSV, renderização dos gráficos em 300 DPI e compactação para download.

---

## Descrição dos Scripts e Artefatos Gerados

* **`benchmarks/test_cuda_rma.cu`:** teste rápido de sanidade que verifica `cudaDeviceCanAccessPeer(0, 1)` e valida se `MPI_Win_create` + `MPI_Put` transfere dados direto entre as VRAMs das duas GPUs.
* **`benchmarks/microbench_rma.cu`:** mede latência ($\mu$s), *Algorithmic Bandwidth* e *Bus Bandwidth* (GB/s) isoladamente nos 9 tamanhos reais de tensores do GPT-2 124M (de 3 KiB no *LayerNorm* até 147,2 MiB no *Token Embedding*).
* **`scripts/collect_telemetry.py`:** roda em paralelo ao `mpirun`, consultando `nvidia-smi` a cada 200 ms para gravar utilização de GPU (%), pico de VRAM (MB) e potência (W).
* **Tabelas CSV (`results/logs/`):** `table_alpha_beta.csv`, `table_summary_train.csv`, `table_breakdown.csv` e `table_telemetry_energy.csv`.
* **7 Figuras em 300 DPI (`results/figures/`):**
1. `fig1_latencia.png` — Latência ($\mu$s) por tamanho de tensor (log-log).
2. `fig2_busbw.png` — *Bus Bandwidth* (GB/s) vs. pico teórico do PCIe Gen3 x16.
3. `fig3_throughput_speedup.png` — Vazão (`tokens/s`) e *Speedup* no treino real do GPT-2.
4. `fig4_corretude_loss.png` — Sobreposição da curva de *train loss* (prova de corretude).
5. `fig5_breakdown.png` — Decomposição do passo: Computação vs. Comunicação.
6. `fig6a_gpu_util.png` e `fig6b_energia.png` — Perfil temporal de uso da GPU (%) e eficiência energética (`tokens/Joule`).
7. `fig7_boxplot_jitter.png` — Boxplot de estabilidade (*jitter*) por iteração.

---

## Solução de Problemas Comuns (Troubleshooting)

* **Erro de `cudaMemAdvise` no CUDA 13.0 (`no suitable constructor exists to convert from "int" to "cudaMemLocation"`):** o CUDA 13.0 substituiu `cudaCpuDeviceId` por `cudaMemLocation{cudaMemLocationTypeHost, 0}` em `llm.c/llmc/cuda_utils.cuh` (corrigido automaticamente na Célula 7 do notebook).
* **Erro `/usr/bin/ld: cannot find -lnvidia-ml` no Kaggle:** o ambiente fornece apenas `libnvidia-ml.so.1` em `/usr/local/nvidia/lib64/`; basta criar um symlink `libnvidia-ml.so` em um diretório temporário e passá-lo via `-L` ao `nvcc` (já automatizado na Célula 7).
* **`Segmentation Fault` no `MPI_Put`:** o binário foi linkado ao OpenMPI padrão do sistema (`/usr/lib/...`) em vez do OpenMPI CUDA-Aware em `/tmp/rma_env/lib`. Verifique com `ldd llm.c/train_gpt2cu | grep -E "libmpi|libnccl|libucp"`.
* **Compilação em GPUs Turing (`sm_75` / T4):** compile sempre com `-DENABLE_FP32` (sem `bfloat16` nativo).

---

## Licença

Código próprio sob licença MIT. O repositório base [`karpathy/llm.c`](https://github.com/karpathy/llm.c) mantém sua licença MIT original.
