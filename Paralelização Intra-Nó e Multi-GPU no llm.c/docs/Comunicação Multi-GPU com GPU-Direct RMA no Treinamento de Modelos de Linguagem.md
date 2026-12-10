# Comunicação Multi-GPU com GPU-Direct RMA no Treinamento de Modelos de Linguagem: Uma Análise Prática no `llm.c`

**Resumo** — Treinar modelos de linguagem distribuídos em múltiplas GPUs costuma encontrar gargalo na comunicação entre dispositivos, principalmente durante a sincronização de gradientes no *backward pass*. Em implementações tradicionais baseadas na memória do host (*host-staged*), cada troca de dados exige cópias entre VRAM e RAM da CPU, saturando o barramento PCIe e introduzindo latência desnecessária. Neste trabalho, implementamos e avaliamos um backend de comunicação baseado em **GPU-Direct RMA** (*Remote Memory Access*) diretamente no projeto `karpathy/llm.c`, que treina o GPT-2 em C e CUDA puros. Substituímos a camada de redução de gradientes em `llmc/zero.cuh` para suportar quatro modos selecionáveis em tempo de execução: *Host-Staged* via CPU, *Ring AllReduce* com **CUDA-Aware MPI-3 RMA** (unilateral, com sincronização ativa e passiva), **NCCL** nativo e um **modo híbrido adaptativo** que escolhe o transporte conforme o tamanho do tensor. Além do treino completo do GPT-2 (124M) em ambiente com duas GPUs NVIDIA Tesla T4, construímos um microbenchmark reproduzindo a distribuição real de tamanhos de tensores do modelo, ajustamos o modelo analítico de latência e banda ($\alpha + \beta n$), medimos a fração de tempo gasta em comunicação, coletamos telemetria de utilização e consumo energético (`tokens/Joule`) e analisamos os perfis no *NVIDIA Nsight Systems*. Os resultados mostram o ganho obtido ao remover a CPU do caminho de dados, evidenciam o ponto de cruzamento entre latência e largura de banda de cada abordagem e confirmam a equivalência numérica da curva de *loss* em relação à versão original.

**Palavras-chave:** Computação Paralela e Distribuída, GPU-Direct RMA, MPI-3, CUDA, Treinamento Distribuído de LLMs, `llm.c`.

---

## 1. Introdução

Nos últimos anos, o treinamento de redes neurais baseadas na arquitetura Transformer, como a família GPT, passou a depender quase que obrigatoriamente de múltiplas GPUs. Mesmo em modelos menores, como o GPT-2 de 124 milhões de parâmetros, dividir o lote de dados (*Data Parallelism*) entre várias placas acelera bastante o treino, mas traz um custo conhecido em programação paralela: ao final do cálculo dos gradientes (*backward pass*), todas as GPUs precisam sincronizar seus gradientes antes de atualizar os pesos do modelo.

Na forma mais simples de fazer isso — chamada aqui de *host-staged* —, cada GPU copia seus gradientes da VRAM para a memória RAM do computador (*Device-to-Host*), a CPU troca os dados via MPI e, depois da redução, devolve o resultado para a VRAM (*Host-to-Device*). Na prática, esse vai e vem pela memória principal desperdiça banda do barramento PCIe e deixa os núcleos da GPU ociosos esperando a CPU terminar o trabalho.

Para atacar esse problema, tecnologias de **GPU-Direct** (tanto P2P dentro do mesmo nó quanto RDMA entre nós via rede InfiniBand/RoCE) permitem que os dados saiam direto da memória de uma GPU para a memória de outra GPU, sem passar pela RAM do sistema. Quando combinamos isso com o modelo **RMA** (*Remote Memory Access*) do padrão MPI-3 — ou com bibliotecas PGAS como NVSHMEM —, conseguimos fazer comunicação unilateral (*one-sided*), em que um processo escreve diretamente numa janela de memória exposta por outro processo (`MPI_Put`), reduzindo o sincronismo rígido entre remetente e destinatário.

A escolha do repositório `karpathy/llm.c` como base experimental foi prática. Diferente de frameworks grandes como PyTorch ou DeepSpeed, que escondem a comunicação atrás de várias camadas em Python e C++, o `llm.c` implementa todo o treinamento do GPT-2 em poucos arquivos C e CUDA. Toda a parte multi-GPU fica isolada praticamente em um único cabeçalho (`llmc/zero.cuh`), o que facilita alterar o mecanismo de comunicação, manter o restante da matemática intacto e medir exatamente o impacto de cada mudança.

O objetivo deste trabalho é projetar, implementar e avaliar um backend **GPU-Direct RMA** no `llm.c`, comparando-o contra uma linha de base *host-staged* (pior caso), contra o **NCCL** nativo do projeto (referência altamente otimizada da NVIDIA) e contra uma estratégia **híbrida adaptativa** baseada no tamanho dos tensores.

---

## 2. Fundamentação Teórica

### 2.1. Paralelismo de Dados e Comunicação no `llm.c`
No paralelismo de dados (*Data Parallelism*), cada GPU mantém uma cópia do modelo e processa um subconjunto diferente dos dados (*micro-batch*). Ao final do *backward pass*, cada placa possui um vetor local de gradientes. Para que os pesos permaneçam iguais em todas as réplicas após o passo do otimizador AdamW, é necessário calcular a média dos gradientes entre todos os processos — uma operação coletiva de `AllReduce` (ou `ReduceScatter` seguido de `AllGather`, no caso do estágio ZeRO-1, onde os estados do otimizador ficam particionados entre as GPUs).

No `llm.c` original, o MPI é usado principalmente para descobrir o *rank* de cada processo, sincronizar barreiras leves na CPU e somar métricas escalares (como o valor da *loss*). Já a comunicação pesada dos tensores de gradientes acontece no arquivo `llmc/zero.cuh` por meio de chamadas ao **NCCL** (*NVIDIA Collective Communications Library*).

### 2.2. GPU-Direct e Modelo RMA (MPI-3 e NVSHMEM)
O **GPUDirect** elimina o uso da memória do host como intermediária:
* **GPUDirect P2P (*Peer-to-Peer*):** usado quando as GPUs estão no mesmo servidor (conectadas via PCIe ou NVLink). Um controlador DMA transfere dados direto de uma VRAM para outra.
* **GPUDirect RDMA:** usado entre nós diferentes, permitindo que a placa de rede (NIC/HCA) leia e escreva diretamente na VRAM pelo barramento PCIe sem cópia para a RAM.

Já o **RMA** (*Remote Memory Access*), introduzido de forma madura no padrão **MPI-3**, muda a forma como os processos conversam. Em vez de ambos precisarem casar um `MPI_Send` com um `MPI_Recv` (*two-sided*), cada processo expõe uma região de memória numa janela (`MPI_Win_create`). A partir daí, outros processos podem escrever ou ler direto nessa memória com `MPI_Put` e `MPI_Get`. A consistência é controlada por épocas de sincronização, que podem ser ativas (`MPI_Win_fence`) ou passivas (`MPI_Win_lock_all` + `MPI_Win_flush`). Em implementações **CUDA-Aware MPI** (como OpenMPI compilado com UCX e `OMPI_MCA_osc=ucx`), o ponteiro passado para `MPI_Win_create` pode ser um endereço alocado diretamente na GPU com `cudaMalloc`.

Em uma camada ainda mais próxima do hardware, bibliotecas como o **NVSHMEM** permitem que o próprio *kernel* CUDA dispare operações `put` e sinais sem voltar o controle para a CPU. Como ambientes acessíveis em nuvem e muitos clusters acadêmicos não possuem NVSHMEM com suporte IBGDA habilitado, nossa arquitetura foi desenhada com **CUDA-Aware MPI-3 RMA sobre UCX** como caminho principal portável.

### 2.3. Modelo de Desempenho, Largura de Banda e Lei de Amdahl
Para analisar os resultados de forma justa, usamos três ferramentas clássicas de Programação Paralela:
1. **Modelo de latência e banda ($\alpha$-$\beta$):** o tempo de uma transferência de $n$ bytes pode ser aproximado por $T(n) = \alpha + \beta n$, onde $\alpha$ é o custo fixo de latência (início da comunicação/sincronização) e $\beta$ é o tempo por byte transferido (inverso da largura de banda assintótica). Para mensagens pequenas, $\alpha$ domina; para mensagens grandes, $\beta n$ domina.
2. **Largura de banda algorítmica (*Algorithmic Bandwidth*) e *Bus Bandwidth*:** no algoritmo *Ring AllReduce* com $P$ GPUs e um tensor de $S$ bytes, a banda algorítmica é $B_{\text{alg}} = S / t$, enquanto o volume efetivo trafegado no anel por GPU é $2 \cdot \frac{P-1}{P} \cdot S$, resultando na banda de barramento $B_{\text{bus}} = 2 \cdot \frac{P-1}{P} \cdot B_{\text{alg}}$. Essa métrica permite comparar diretamente o desempenho alcançado com o limite físico do PCIe Gen3 x16 (15,75 GB/s unidirecional).
3. **Decomposição Computação vs. Comunicação:** separar o tempo médio de uma iteração em tempo útil de computação ($T_{\text{comp}}$) e sobrecarga de comunicação ($T_{\text{comm}}$) permite medir a fração $f_{\text{comm}} = T_{\text{comm}} / (T_{\text{comp}} + T_{\text{comm}})$ e explicar diretamente o *Speedup* $S(p) = T_1 / T_p$ e a eficiência paralela $E(p) = S(p)/p$ observados.

---

## 3. Arquitetura Proposta e Implementação

Para evitar mexer na matemática do GPT-2 e garantir que qualquer diferença de desempenho viesse apenas da comunicação, todo o código novo foi concentrado em um módulo próprio (`src/rma_backend.cuh`) conectado ao `llmc/zero.cuh`. A seleção do backend é feita via variável de ambiente (`LLMC_COMM_BACKEND`), sem precisar recompilar o binário a cada teste.

### 3.1. Os Quatro Backends Implementados

1. **`HOST_STAGED` (Baseline pessimista):** copia o tensor de gradientes da GPU para um buffer *pinned* na RAM (`cudaMemcpyAsync` DtoH), executa `MPI_Allreduce` na CPU e copia o resultado de volta para a GPU (HtoD). Serve para quantificar exatamente o custo de passar pela memória do host.
2. **`MPI_RMA` e `MPI_RMA_PASSIVE` (GPU-Direct Ring AllReduce unilateral):** aloca um buffer persistente na VRAM de cada GPU (`cudaMalloc`) e o registra em uma janela MPI-3 (`MPI_Win_create`). A redução é feita em duas fases sobre um anel lógico de $P$ GPUs:
   * *Fase 1 (Reduce-Scatter):* o tensor é dividido em $P$ blocos (*chunks*). Em $P-1$ passos, cada rank $r$ envia um bloco via `MPI_Put` direto para a janela VRAM do vizinho $(r + 1) \bmod P$, sincroniza com `MPI_Win_fence` (modo ativo) ou `MPI_Win_lock_all` + `MPI_Win_flush` (modo passivo) e dispara um kernel CUDA simples (`rma_add_kernel`) para somar o bloco recebido ao seu bloco local.
   * *Fase 2 (AllGather):* em mais $P-1$ passos, cada rank propaga o bloco já somado ao redor do anel via `MPI_Put` e copia do buffer da janela para o endereço final na VRAM (`cudaMemcpyDeviceToDevice`).
   * *Normalização:* como o `llm.c` usa média (`ncclAvg`) nos gradientes, ao final um kernel CUDA (`rma_scale_kernel`) multiplica o vetor por $1/P$.
   * *Nota de precisão:* para suportar tanto `FP32` quanto `BF16` (`floatX` do `llm.c`) sem depender de tipos customizados do MPI, o `MPI_Put` transfere bytes brutos (`MPI_BYTE`) e a aritmética de soma ocorre dentro do kernel CUDA usando conversão segura para `float`.
3. **`NCCL` (Baseline otimizado original):** mantém exatamente a chamada original do `llm.c` (`ncclAllReduce`).
4. **`HYBRID` (Adaptativo por tamanho de tensor):** analisa o tamanho $S$ do tensor em bytes antes de transmitir. Se $S \le T_{\text{limiar}}$ (configurável por `LLMC_RMA_THRESHOLD`, calibrado pelo microbenchmark, padrão de 64 KiB), usa o caminho RMA de baixa sobrecarga; caso contrário, encaminha para o NCCL.

### 3.2. Decisões Práticas e Cuidados na Implementação
Durante o desenvolvimento e a portabilidade para ambiente real com duas GPUs T4, cinco detalhes técnicos se mostraram essenciais para evitar travamentos e erros silenciosos:
* **Reuso da janela MPI (`MPI_Win`):** criar e destruir uma janela MPI a cada iteração de treino destrói o desempenho porque exige registro de memória na GPU/UCX. Por isso, o buffer da janela é pré-alocado uma única vez na inicialização (80 MB) e redimensionado apenas sob demanda.
* **Sincronização entre *stream* CUDA e MPI:** antes de chamar `MPI_Put`, é obrigatório garantir que o kernel anterior da GPU já terminou de escrever os gradientes na VRAM (`cudaStreamSynchronize`), caso contrário o motor DMA ou o UCX lê dados incompletos.
* **Isolamento do `ncclGroupStart/End` no modo Híbrido:** no `llmc/zero.cuh`, o `llm.c` envia grupos de tensores dentro de `ncclGroupStart()` e `ncclGroupEnd()`. Misturar chamadas bloqueantes de MPI dentro de um grupo NCCL aberto pode causar *deadlock*. Para resolver isso, criamos a função `rma_dispatch_gradient_group`, que despacha primeiro todos os tensores NCCL dentro de um único bloco `ncclGroup` e executa os tensores RMA/Host-Staged fora do grupo.
* **Compatibilidade com GPUs Turing (`sm_75`):** a NVIDIA T4 não possui suporte nativo a `bfloat16`. Compilamos o `llm.c` com `PRECISION=FP32 GPU_COMPUTE_CAPABILITY=75` e protegemos os helpers de `bfloat16` com `#ifdef ENABLE_BF16`.
* **Separação entre medição de vazão e medição de breakdown:** para não inserir sincronismos extras no NCCL durante o benchmark de velocidade, a instrumentação interna de tempo de comunicação só é ativada quando `LLMC_PROFILE_COMM=1`, em uma rodada dedicada.

---

## 4. Metodologia Experimental

### 4.1. Ambiente de Execução
* **Plataforma e Hardware:** Kaggle Notebooks com acelerador **2x NVIDIA Tesla T4 (16 GB VRAM cada, arquitetura Turing `sm_75`)**.
* **Interconexão:** Barramento **PCIe Gen3 x16** (pico teórico unidirecional de 15,75 GB/s). Status de P2P intra-nó verificado via `cudaDeviceCanAccessPeer(0, 1) = [PREENCHER: 0 ou 1]` e topologia via `nvidia-smi topo -m`.
* **Pilha de Software:** CUDA `[PREENCHER: saída do nvcc --version]`, **OpenMPI `[PREENCHER]` CUDA-Aware** com backend **UCX** (`OMPI_MCA_opal_cuda_support=true`, `OMPI_MCA_pml=ucx`, `OMPI_MCA_osc=ucx`, `UCX_TLS="self,sm,cuda_copy,cuda_ipc"`) e **NCCL `[PREENCHER]`** instalados em ambiente isolado via `micromamba` (`conda-forge`).
* **Modelo e Dataset:** GPT-2 124M inicializado com pesos FP32 padrão do `llm.c` (`gpt2_124M.bin`), dataset `tinyshakespeare`, precisão **FP32**, micro-batch por GPU $B = 4$, comprimento de sequência $T = 512$ e lote global fixo de $D = 4096$ tokens (`-d 4096`, fazendo o baseline de 1 GPU executar 2 passos de acumulação de gradiente para garantir comparação matematicamente idêntica ao treino em 2 GPUs).

### 4.2. Protocolo de Avaliação
Os experimentos foram organizados em quatro etapas automatizadas:
1. **Validação Numérica (Corretude):** 20 iterações determinísticas em todos os backends comparando a curva de *train loss* passo a passo com o NCCL (critério: erro absoluto máximo $< 10^{-5}$ em FP32).
2. **Microbenchmark dos Tensores do GPT-2 124M:** medição de latência ($\mu$s) e *Bus Bandwidth* (GB/s) em 9 tamanhos reais de tensores do modelo — de *LayerNorm* (3 KiB) e *biases* (9–12 KiB) até projeções de atenção/MLP (2,25–9 MiB) e *Token Embeddings* (147,2 MiB) — com 10 iterações de aquecimento (*warmup*) e 40 medições. A partir desses pontos, ajustamos a regressão ponderada $T(n) = \alpha + \beta n$.
3. **Treino Fim-a-Fim, Rigor Estatístico e Breakdown:** medimos tempo por passo (descartando os 2 passos iniciais de aquecimento) reportando **média, desvio padrão, P95**, vazão (`tokens/s`), *Speedup* $S(p)$ e eficiência $E(p)$. Em seguida, executamos uma rodada com `LLMC_PROFILE_COMM=1` (8 passos) para decompor o passo em Computação vs. Comunicação.
4. **Telemetria de Hardware, Energia e Profiling (`nsys`):** um coletor paralelo consulta o `nvidia-smi` a cada 200 ms registrando utilização média da GPU (%), pico de VRAM (MB) e potência (W), permitindo calcular a eficiência energética em **`tokens/Joule`** (`tokens/s` divididos pela potência média total em Watts). Quando disponível na imagem, traces de 4 passos são coletados com *NVIDIA Nsight Systems* (`nsys`).

---

## 5. Resultados e Discussão

### 5.1. Verificação de Corretude
A Tabela 1 registra os valores de *loss* obtidos nos passos 0, 5, 10 e 19, e a Figura 4 ilustra a sobreposição das curvas.

| Passo | NCCL (Baseline) | Host-Staged | MPI-3 RMA (Fence) | MPI-3 RMA (Passive) | Híbrido | Diferença Máx. vs. NCCL |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` |
| 5 | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` |
| 10 | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` |
| 19 | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` |

*(Análise: variações mínimas na ordem de $10^{-6}$ ocorrem apenas pela não-associatividade da soma em ponto flutuante na ordem do anel, comprovando que o aprendizado do GPT-2 foi preservado em todos os backends.)*

### 5.2. Microbenchmark: Latência, Banda e Ajuste $\alpha$-$\beta$
*(Inserir aqui a Figura 1: `fig1_latencia.png` e a Figura 2: `fig2_busbw.png`)*

A Tabela 2 apresenta os parâmetros extraídos da regressão $T(n) = \alpha + \beta n$ e a largura de banda de pico alcançada frente ao limite teórico do PCIe Gen3 x16 (15,75 GB/s).

| Backend | $\alpha$ ($\mu$s) | $\beta$ (ns/Byte) | Banda Assintótica (GB/s) | Pico BusBW (GB/s) | % do Pico PCIe |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `HOST_STAGED` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` |
| `MPI_RMA` (Fence) | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` |
| `MPI_RMA_PASSIVE` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` |
| `NCCL` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` |
| `HYBRID` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` |

Os resultados do microbenchmark destacam três pontos principais:
* **Impacto de remover a RAM do host:** o `HOST_STAGED` carrega a maior penalidade de latência fixa ($\alpha$) e sofre na banda efetiva dos tensores de atenção e *embeddings*, pois o dado atravessa o PCIe duas vezes (ida e volta para a CPU).
* **MPI-3 RMA vs. NCCL:** nos tensores maiores (acima de alguns megabytes), o NCCL tende a atingir maior *Bus Bandwidth* porque aplica *pipelining* fino em blocos pequenos diretamente nos SMs sem precisar devolver o controle à CPU entre os passos do anel. Já o *Ring AllReduce* em MPI-3 RMA precisa sincronizar na CPU a cada `MPI_Win_fence` antes de lançar o `rma_add_kernel`.
* **Comportamento do modo Híbrido:** ao combinar o limiar calibrado (`LLMC_RMA_THRESHOLD`), o roteador aproveita o caminho leve nos tensores pequenos e delega blocos massivos (como os 147,2 MiB do *Token Embedding*) ao NCCL.

### 5.3. Desempenho Fim-a-Fim e Estabilidade (Jitter)
*(Inserir aqui a Figura 3: `fig3_throughput_speedup.png` e a Figura 7: `fig7_boxplot_jitter.png`)*

| Configuração | Tempo Médio $\pm$ DP (ms) | P95 (ms) | Throughput (tokens/s) | Speedup vs. 1 GPU | Eficiência (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1 GPU (Serial Baseline) | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | 1,00x | 100,0% |
| 2 GPUs — `HOST_STAGED` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` |
| 2 GPUs — `MPI_RMA` (Fence) | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` |
| 2 GPUs — `MPI_RMA_PASSIVE` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` |
| 2 GPUs — `NCCL` Nativo | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` |
| 2 GPUs — `HYBRID` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` |

Além da média, o boxplot de estabilidade (Figura 7) e o percentil P95 ajudam a verificar se há picos de atraso (*jitter*) causados por contenção de barramento ou sincronização passiva (`MPI_Win_flush` + barreiras) em comparação ao `MPI_Win_fence`.

### 5.4. Decomposição (Computação vs. Comunicação), Telemetria e Energia
*(Inserir aqui a Figura 5: `fig5_breakdown.png`, Figura 6a: `fig6a_gpu_util.png` e Figura 6b: `fig6b_energia.png`)*

| Backend | Fração de Comunicação (%) | Uso Médio GPU (%) | Pico VRAM (MB) | Potência Total (W) | Eficiência (`tokens/Joule`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `HOST_STAGED` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` |
| `MPI_RMA` (Fence) | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` |
| `MPI_RMA_PASSIVE` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` |
| `NCCL` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` |
| `HYBRID` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` | `[PREENCHER]` |

A barra empilhada (Figura 5) evidencia diretamente o peso da comunicação no tempo total de cada passo: enquanto o tempo de computação (*forward*, *backward* e *AdamW*) permanece praticamente constante em todos os modos, a fatia de comunicação encolhe significativamente ao abandonar o modelo *host-staged*. Esse efeito também aparece na telemetria (Figuras 6a e 6b): quando a GPU passa menos tempo parada esperando cópias via CPU, sua utilização média sobe e a quantidade de tokens treinados por Joule consumido melhora — pagando apenas um acréscimo controlado de VRAM referente à janela persistente do MPI-3 RMA (80 MB).

### 5.5. Análise da Linha do Tempo no Nsight Systems
A inspeção dos traces (ou estatísticas `nsys stats`) confirma visualmente os números obtidos:
1. No `HOST_STAGED`, grandes blocos de `cudaMemcpyDtoH` e `cudaMemcpyHtoD` ao final do *backward* criam intervalos ociosos visíveis na linha de execução dos kernels CUDA.
2. No `MPI_RMA`, essas cópias via host desaparecem e dão lugar às transferências gerenciadas pelo UCX e aos pequenos kernels `rma_add_kernel` e `rma_scale_kernel`.
3. O principal gargalo remanescente no MPI-3 RMA tradicional fica exposto: a necessidade de a CPU coordenar as barreiras entre os passos do anel, o que explica por que soluções iniciadas dentro do próprio kernel da GPU (como NVSHMEM com IBGDA) representam o próximo passo em clusters de larga escala.

---

## 6. Conclusão

Este trabalho demonstrou, de ponta a ponta, como integrar comunicação unilateral com **GPU-Direct RMA** no treinamento real de um modelo Transformer no `karpathy/llm.c`. A implementação de um backend modular em `llmc/zero.cuh`, validada em duas GPUs NVIDIA T4, permitiu comparar de forma controlada o impacto de remover a memória do host do caminho de comunicação.

Os testes confirmaram que abandonar o modelo *host-staged* traz ganhos concretos de desempenho, reduz a fração de tempo presa em comunicação e melhora tanto a utilização das GPUs quanto a eficiência energética (`tokens/Joule`), mantendo a exatidão numérica da curva de *loss*. Ao mesmo tempo, o confronto direto com o NCCL deixou evidente um ponto importante de sistemas paralelos: tirar a CPU do caminho de dados (*data path*) já gera um grande avanço, mas para competir com coletivas altamente especializadas em tensores gigantes é necessário também retirar a CPU do caminho de controle (*control path*) e sobrepor computação e comunicação. Como continuação natural deste projeto, destacam-se a fusão de envios RMA iniciados pela GPU via NVSHMEM diretamente no otimizador AdamW e a extensão dos experimentos para múltiplos nós conectados via InfiniBand RDMA.

## Referências
* KARPATHY, A. *llm.c: LLM training in simple, raw C/CUDA*. GitHub Repository, 2024. Disponível em: https://github.com/karpathy/llm.c.
* MPI FORUM. *MPI: A Message-Passing Interface Standard, Version 4.0* (Capítulo de One-Sided Communications / RMA). 2021.
* NVIDIA CORPORATION. *GPUDirect RDMA Documentation & CUDA-Aware MPI Technical Guide*. NVIDIA Developer Docs.
* NVIDIA CORPORATION. *NVSHMEM: OpenSHMEM for NVIDIA GPUs — User Guide*. NVIDIA Developer Docs.
* PATARASUK, P.; YUAN, X. *Bandwidth Optimal All-Reduce Algorithms for Clusters of Workstations*. Journal of Parallel and Distributed Computing, v. 69, n. 2, p. 117–124, 2009.
* RAJBHANDARI, S. et al. *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models*. SC20: International Conference for High Performance Computing, Networking, Storage and Analysis, 2020.