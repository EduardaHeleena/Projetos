# GPU-Direct RMA no `karpathy/llm.c`

## Visão Geral do Projeto

No `llm.c`, o treinamento distribuído via *Data Parallelism* sincroniza os gradientes entre as GPUs ao final do *backward pass*, concentrando toda a comunicação no cabeçalho `llmc/zero.cuh` (originalmente via NCCL).

Neste projeto, criamos um módulo plugável (`src/rma_backend.cuh`) que intercepta o `AllReduce` de gradientes e permite alternar, em tempo de execução pela variável de ambiente `LLMC_COMM_BACKEND`, entre cinco modos:

1. **`HOST_STAGED` (Baseline pessimista):** copia os gradientes da VRAM para memória *pinned* na RAM (`DtoH`), reduz na CPU com `MPI_Allreduce` e copia o resultado de volta para a GPU (`HtoD`). Serve para medir o custo real de passar pela memória do host.
2. **`MPI_RMA` (Active Fence):** implementação própria de *Ring AllReduce* (*Reduce-Scatter* + *AllGather*) sobre **CUDA-Aware MPI-3 RMA**, expondo uma janela persistente direto na VRAM (`MPI_Win_create`), transferindo blocos unilateralmente com `MPI_Put` e sincronizando com `MPI_Win_fence` + kernels CUDA (`rma_add_kernel` e `rma_scale_kernel`).
3. **`MPI_RMA_PASSIVE` (Passive Target):** mesma lógica de anel do `MPI_RMA`, porém usando sincronização passiva (`MPI_Win_lock_all` + `MPI_Win_flush`) para comparar sobrecarga e estabilidade (*jitter*).
4. **`NCCL` (Baseline otimizado):** mantém a chamada nativa original do `llm.c`.
5. **`HYBRID` (Adaptativo por tamanho de tensor):** roteia tensores menores ou iguais ao limiar `LLMC_RMA_THRESHOLD` (padrão: 64 KiB) via MPI-3 RMA e tensores grandes via NCCL, agrupando chamadas NCCL com segurança fora do fluxo RMA.

---

## Estrutura do Repositório

```text
llmc-gpudirect-rma/
├── README.md                         # Esta documentação
├── .gitignore                        # Ignora clone local do llm.c, pesos .bin e binários compilados
├── docs/
│   ├── artigo_mestrado.md            # Artigo completo em formato acadêmico
│   └── slides_roteiro.md             # Roteiro completo dos 17 slides + falas
├── src/
│   ├── rma_backend.cuh               # Backend modular (Host-Staged, MPI-3 RMA, NCCL e Híbrido)
│   └── zero_cuh_patch.md             # Descrição das 4 alterações feitas em llm.c/llmc/zero.cuh
├── benchmarks/
│   ├── test_cuda_rma.cu              # Smoke test: valida MPI_Put direto entre VRAM da GPU 0 e GPU 1
│   └── microbench_rma.cu             # Microbenchmark nos 9 tamanhos reais de tensores do GPT-2 124M
├── scripts/
│   ├── setup_env.sh                  # Diagnóstico de hardware, clone do llm.c e download do dataset
│   ├── apply_patch.py                # Aplica automaticamente o patch limpo em llm.c/llmc/zero.cuh
│   ├── collect_telemetry.py          # Coleta utilização da GPU (%), VRAM e potência (W) a cada 200 ms
│   ├── run_benchmarks.sh             # Compila e executa microbenchmark, treino (1 e 2 GPUs) e breakdown
│   ├── run_nsys_profile.sh           # Coleta traces (.nsys-rep) e estatísticas no NVIDIA Nsight Systems
│   ├── analyze_and_plot.py           # Gera gráficos básicos (Corretude, Latência, BusBW, Throughput)
│   └── plot_advanced_metrics.py      # Regressão alpha-beta, Breakdown, Jitter, Telemetria e tokens/Joule
└── results/
    ├── logs/                         # Logs brutos (.log) e tabelas geradas (.csv)
    ├── profiles/                     # Traces .nsys-rep e saídas de nsys stats
    └── figures/                      # Gráficos prontos em 300 DPI (.png)
```

## Pré-requisitos

- 2 ou mais GPUs NVIDIA (testado com PCIe P2P; também compatível com NVLink/InfiniBand RDMA)
- CUDA Toolkit (`nvcc`)
- OpenMPI compilado com suporte **CUDA-Aware** (UCX)
- Biblioteca NCCL
- Python 3 (`pandas`, `matplotlib`, `numpy`) para gerar os gráficos
- NVIDIA Nsight Systems (`nsys`) para os traces de linha do tempo


### Modificações técnicas feitas para rodar sem erros no Kaggle (`T4 x2`)

1. **Instalação de OpenMPI CUDA-Aware + UCX + NCCL via `micromamba`:**
* O OpenMPI distribuído via `apt` não vem compilado com suporte CUDA-Aware (passar ponteiro de `cudaMalloc` para `MPI_Put` causa *Segmentation Fault*).
* Instalamos `openmpi`, `ucx` e `nccl` do canal `conda-forge` em `/tmp/rma_env` e registramos `/tmp/rma_env/lib` no `ldconfig` para o `Makefile` do `llm.c` detectar tudo automaticamente.


2. **Variáveis obrigatórias do UCX para MPI-3 RMA unilateral:**
```bash
export OMPI_MCA_opal_cuda_support=true
export OMPI_MCA_pml=ucx
export OMPI_MCA_osc=ucx                        # Ativa UCX para One-Sided (MPI_Put/Win)
export OMPI_MCA_btl="^openib,uct"
export UCX_TLS="self,sm,cuda_copy,cuda_ipc"    # Usa P2P direto (cuda_ipc) com fallback seguro
export UCX_MEMTYPE_CACHE=n
export OMPI_ALLOW_RUN_AS_ROOT=1
export OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1

```


3. **Compatibilidade com arquitetura Turing (`sm_75`) e precisão `FP32`:**
* A GPU T4 (`sm_75`) não possui suporte nativo a `bfloat16`. Compilamos o `llm.c` com `PRECISION=FP32 GPU_COMPUTE_CAPABILITY=75` e protegemos as funções de conversão `bfloat16` em `src/rma_backend.cuh` com `#ifdef ENABLE_BF16`.


4. **Isolamento do `ncclGroupStart/End` no `llmc/zero.cuh`:**
* O `llm.c` agrupa reduções dentro de `ncclGroupStart()` / `ncclGroupEnd()`. Criamos `rma_dispatch_gradient_group` para despachar tensores NCCL dentro de um grupo fechado e executar tensores `HOST_STAGED`/`MPI_RMA` fora do grupo, evitando *deadlocks* no modo `HYBRID`.


5. **Reuso persistente da janela VRAM (`MPI_Win`):**
* Pré-alocamos uma janela de 80 MB uma única vez na inicialização (`rma_backend_init`), eliminando o custo de registrar memória a cada passo.


6. **Comparação justa entre 1 GPU e 2 GPUs (`-d 4096`):**
* Ambos os testes usam micro-batch $B=4$, sequência $T=512$ e lote global fixo de 4096 tokens (`-d 4096`). Na execução serial de 1 GPU, o `llm.c` realiza automaticamente 2 passos de acumulação de gradiente, garantindo exatamente o mesmo trabalho matemático e a mesma curva de *loss*.


7. **Instrumentação sem poluir o benchmark de throughput:**
* A medição de tempo acumulado dentro do `AllReduce` só é ativada com `LLMC_PROFILE_COMM=1` (em uma rodada separada de 8 passos), evitando adicionar `cudaStreamSynchronize` extra ao NCCL durante a coleta de `tokens/s`.

---

## Como Rodar Passo a Passo

### A) No Kaggle Notebooks (`GPU T4 x2`) — Recomendado

1. **Crie o notebook:** Acesse `kaggle.com` $\rightarrow$ clique em **Create** $\rightarrow$ **New Notebook**.
2. **Ative as 2 GPUs (passo obrigatório):** No painel lateral direito (**Notebook Options**):
* Em **Accelerator**, selecione **`GPU T4 x2`** (não deixe em `None` nem `P100`).
* Em **Internet**, deixe **`On`** (necessário para baixar o `micromamba`, OpenMPI/UCX e o `llm.c`).
* *(Opcional)* Em **Persistence**, escolha **`Files only`**.


3. **Células 1 a 12** enviadas anteriormente:
* Células 1, 2, 3, 4, 5, 7, 8, 9, 10 e 12 começam com `%%bash`.
* Células 6 e 11 são código **Python puro** (sem `%%bash`).


4. **Execute uma por uma de cima para baixo** (`Shift + Enter`) conferindo os 3 sinais de que tudo deu certo:
* **Na Célula 1:** devem aparecer **GPU 0** e **GPU 1** (`Tesla T4`).
* **Na Célula 3:** deve imprimir `[PASSOU] GPU 1 recebeu 42.50 direto na VRAM via MPI-3 RMA!`. Anote o número de `cudaDeviceCanAccessPeer(GPU0 -> GPU1)` (`0` ou `1`) para colocar na metodologia.
* **Na Célula 6:** deve imprimir `=== PATCH APLICADO COM SUCESSO! DIFF: ===`.
* **Na Célula 7:** a compilação termina listando `libmpi`, `libnccl` e `libucp` no `ldd`.


5. **Acompanhe os experimentos (Células 8, 9 e 10):** A Célula 8 (microbenchmark) leva cerca de 1 a 2 minutos; a Célula 9 (treino 1 GPU + 2 GPUs nos 5 modos + breakdown) leva cerca de 5 a 10 minutos.
6. **Gere e baixe tudo (Células 11 e 12):**
* A Célula 11 imprime as 3 tabelas na tela e mostra todos os gráficos.
* A Célula 12 gera o arquivo `resultados_gpudirect_rma.zip`.
* No painel direito do Kaggle, abra a seção **Output** (`/kaggle/working/`), clique nos três pontinhos ao lado de `resultados_gpudirect_rma.zip` e clique em **Download**.




### B) Em Cluster Multi-GPU ou Máquina Local com Linux

Se o seu cluster já possui **CUDA-Aware OpenMPI** e **NCCL** carregados (por exemplo via `module load cuda openmpi nccl`):

```bash
chmod +x scripts/*.sh
./scripts/setup_env.sh
python3 scripts/apply_patch.py

# Use FP32 para GPUs Turing/Volta (T4/V100) ou BF16 para Ampere/Ada/Hopper (A100/RTX30xx/40xx)
./scripts/run_benchmarks.sh 2 BF16
python3 scripts/plot_advanced_metrics.py 2 15.75

```

---

## Variáveis de Ambiente Suportadas

| Variável | Valores / Exemplo | Descrição |
| --- | --- | --- |
| `LLMC_COMM_BACKEND` | `NCCL`, `HOST_STAGED`, `MPI_RMA`, `MPI_RMA_PASSIVE`, `HYBRID` | Seleciona o mecanismo de `AllReduce` em tempo de execução. |
| `LLMC_RMA_THRESHOLD` | Inteiro em bytes (padrão: `65536`) | Limiar de tamanho de tensor usado no modo `HYBRID` ($\le$ usa RMA; $>$ usa NCCL). |
| `LLMC_PROFILE_COMM` | `0` (padrão) ou `1` | Quando `1`, sincroniza e mede o tempo acumulado em comunicação (`[RMA-PROFILE]`) para gerar o gráfico de Breakdown. |

Exemplo de execução manual:

```bash
LLMC_COMM_BACKEND=MPI_RMA LLMC_PROFILE_COMM=0 \
mpirun -np 2 ./llm.c/train_gpt2cu \
  -e llm.c/gpt2_124M.bin \
  -i llm.c/dev/data/tinyshakespeare/tiny_shakespeare_train.bin \
  -j llm.c/dev/data/tinyshakespeare/tiny_shakespeare_val.bin \
  -b 4 -t 512 -d 4096 -x 20 -v 250 -s 0 -z 0

```

---

## Descrição dos Scripts e Artefatos Gerados

* **`benchmarks/test_cuda_rma.cu`:** teste rápido de sanidade que verifica `cudaDeviceCanAccessPeer(0, 1)` e valida se `MPI_Win_create` + `MPI_Put` transfere dados direto entre as VRAMs das duas GPUs.
* **`benchmarks/microbench_rma.cu`:** mede latência ($\mu$s), *Algorithmic Bandwidth* e *Bus Bandwidth* (GB/s) isoladamente nos 9 tamanhos reais de tensores do GPT-2 124M (de 3 KiB no *LayerNorm* até 147,2 MiB no *Token Embedding*).
* **`scripts/apply_patch.py`:** aplica de forma idempotente as 4 alterações cirúrgicas em `llm.c/llmc/zero.cuh` e exibe o `git diff`.
* **`scripts/collect_telemetry.py`:** roda em paralelo ao `mpirun`, consultando `nvidia-smi` a cada 200 ms para gravar utilização de GPU (%), pico de VRAM (MB) e potência (W).
* **`scripts/run_benchmarks.sh`:** compila o microbenchmark e o `train_gpt2cu`, executa o microbenchmark, o baseline serial de 1 GPU, o treino em 2 GPUs nos 5 modos (com telemetria) e a rodada de breakdown.
* **`scripts/run_nsys_profile.sh`:** gera os arquivos `.nsys-rep` e exporta `nsys stats` com o tempo total gasto em cópias `DtoH`/`HtoD` e kernels CUDA.
* **`scripts/plot_advanced_metrics.py`:** consolida todos os logs e produz automaticamente:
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

* **Erro de `Segmentation Fault` no `MPI_Put`:** o OpenMPI em uso não está com suporte CUDA-Aware ativo. Confirme `source env_rma.sh` e valide com `benchmarks/test_cuda_rma.cu` antes de rodar o `llm.c`.
* **Erro de `bfloat16` / `sm_80` ao compilar na T4:** passe explicitamente `PRECISION=FP32 GPU_COMPUTE_CAPABILITY=75` ao comando `make -C llm.c train_gpt2cu`.
* **Erro `mpirun has detected an attempt to run as root`:** garanta `export OMPI_ALLOW_RUN_AS_ROOT=1` e `export OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1` (ou passe `--allow-run-as-root`).
* **`cudaDeviceCanAccessPeer(0, 1) = 0` no Kaggle:** algumas VMs virtualizadas desabilitam o acesso P2P direto no PCIe; com `UCX_TLS="self,sm,cuda_copy,cuda_ipc"`, o UCX continua executando as operações MPI-3 RMA corretamente via `cuda_copy` — basta documentar esse dado na seção de ambiente experimental.

---

## Licença

Código próprio sob licença MIT. O repositório base `karpathy/llm.c` mantém sua licença MIT original.
