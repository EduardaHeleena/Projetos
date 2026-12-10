### Slide 1 — Capa
* **Na tela:**
  * Título: **GPU-Direct RMA no Treinamento Multi-GPU de LLMs**
  * Subtítulo: Implementação e Análise Comparativa no `karpathy/llm.c` (Host-Staged vs. MPI-3 RMA vs. NCCL vs. Híbrido)
  * Nome, Disciplina (Programação Paralela e Distribuída), Pós-Graduação em Ciência da Computação, Data.
* **Visual:** Fundo limpo com ícone simples de duas GPUs conectadas diretamente.
* **Fala:** "Boa tarde, pessoal. O trabalho que eu trouxe hoje é sobre comunicação entre GPUs usando GPU-Direct RMA, aplicado num problema bem concreto: o treinamento distribuído do GPT-2 usando o projeto `llm.c` do Andrej Karpathy."

---

### Slide 2 — O Problema: Por que a comunicação trava o treino?
* **Na tela:**
  * GPUs ficaram muito rápidas em conta matricial (Tensor Cores).
  * No *Data Parallelism*, toda iteração precisa sincronizar gradientes (`AllReduce`).
  * Modo tradicional (*Host-Staged*): `VRAM -> PCIe -> RAM (CPU) -> MPI -> RAM -> PCIe -> VRAM`.
  * Resultado: barramento saturado e GPU ociosa esperando a CPU.
* **Visual:** Esquema comparando caminho longo passando por CPU/RAM (vermelho) vs. caminho direto GPU-GPU (verde).
* **Fala:** "Quem já treinou uma rede neural grande em mais de uma GPU sabe que o gargalo muitas vezes não é a conta matricial, mas a hora de sincronizar os gradientes no fim do *backward*. Se fizermos isso passando pela memória do host, o mesmo dado atravessa o PCIe várias vezes e a GPU fica parada esperando a CPU."

---

### Slide 3 — Por que o `karpathy/llm.c`? (IA como carga real de PPD)
* **Na tela:**
  * O `llm.c` treina uma IA generativa real (**GPT-2 124M**) em C e CUDA puros — sem PyTorch.
  * Nosso foco não é alterar a IA, mas otimizar a comunicação paralela por trás dela.
  * Toda a lógica multi-GPU fica isolada em um único arquivo: `llmc/zero.cuh`.
  * Bônus: a curva de *loss* original serve como gabarito exato de corretude.
* **Visual:** Fluxo simples: `train_gpt2.cu` -> `llmc/zero.cuh` (destaque) -> `src/rma_backend.cuh` (novo módulo).
* **Fala:** "Eu escolhi o `llm.c` por um motivo bem prático. Ele treina o GPT-2 inteiro em C e CUDA puros, sem aquelas camadas enormes do PyTorch. A parte multi-GPU fica concentrada no `zero.cuh`, então eu consegui trocar só o motor de comunicação e usar a *loss* da IA como gabarito: se a *loss* bater com a original, o meu código paralelo está certo."

---

### Slide 4 — O que é GPU-Direct e o que muda com RMA?
* **Na tela:**
  * **GPU-Direct (P2P / RDMA):** transfere dados direto entre VRAMs (via PCIe, NVLink ou NIC InfiniBand), sem cópia na RAM do host.
  * **Two-Sided (`Send`/`Recv`):** exige coordenação dos dois lados.
  * **One-Sided (MPI-3 RMA):**
    * Cada GPU expõe uma janela direto na VRAM (`MPI_Win_create`).
    * O vizinho escreve direto lá dentro (`MPI_Put`).
    * Sincronização ativa (`MPI_Win_fence`) ou passiva (`MPI_Win_lock_all` + `MPI_Win_flush`).
* **Visual:** Diagrama GPUDirect (VRAM -> PCIe -> VRAM sem CPU) + esquema da janela `MPI_Win` na VRAM.
* **Fala:** "Aqui a gente junta duas ideias. Primeiro, o GPU-Direct tira a memória RAM do meio do caminho. Segundo, o modelo RMA do MPI-3 permite comunicação unilateral: cada GPU abre uma janela direto na própria VRAM com `MPI_Win_create`, e a outra GPU escreve direto ali com `MPI_Put`."

---

### Slide 5 — Objetivo e Arquitetura dos 4 Backends
* **Na tela:**
  * Módulo plugável (`src/rma_backend.cuh`) selecionado por variável de ambiente (`LLMC_COMM_BACKEND`), sem recompilar.
  * **1. `HOST_STAGED`:** piso de desempenho (`DtoH` -> `MPI_Allreduce` -> `HtoD`).
  * **2. `MPI_RMA` e `MPI_RMA_PASSIVE`:** *Ring AllReduce* próprio sobre CUDA-Aware MPI-3 RMA (ativo vs. passivo).
  * **3. `NCCL`:** teto de referência otimizado pela NVIDIA.
  * **4. `HYBRID`:** roteia por tamanho do tensor (RMA para pequenos $\le 64$ KiB, NCCL para grandes).
* **Visual:** Fluxograma do roteador `rma_dispatch_gradient_group` abrindo nos 4 caminhos.
* **Fala:** "Para a avaliação fazer sentido cientificamente, eu não implementei só o RMA solto. Criei um seletor com quatro modos: o *Host-Staged* como pior caso, o nosso RMA em anel nos modos ativo e passivo, o NCCL como referência superior e um modo híbrido que escolhe o melhor caminho pelo tamanho do tensor."

---

### Slide 6 — Como funciona o nosso Ring AllReduce via MPI-3 RMA
* **Na tela:**
  * Tensor de gradientes dividido em $P$ blocos (*chunks*).
  * **Fase 1 — Reduce-Scatter ($P-1$ passos):**
    * Rank $r$ faz `MPI_Put` do seu bloco direto na janela VRAM do rank $(r+1) \bmod P$.
    * Kernel CUDA `rma_add_kernel` soma o bloco recebido ao bloco local.
  * **Fase 2 — AllGather ($P-1$ passos):**
    * Propaga os blocos somados no anel via `MPI_Put` + cópia `DeviceToDevice`.
  * **Normalização:** `rma_scale_kernel` divide por $P$ (equivalente ao `ncclAvg`).
* **Visual:** Desenho em anel entre GPU 0 e GPU 1 mostrando Fase 1 (soma) e Fase 2 (propagação).
* **Fala:** "Por dentro, o nosso backend RMA faz um *Ring AllReduce* em duas etapas. Primeiro, cada GPU manda um pedaço do gradiente via `MPI_Put` para a janela da vizinha e chama um kernel CUDA para somar. Depois, os blocos já somados dão mais uma volta para todo mundo ficar com o vetor completo, e no final dividimos por $P$ para calcular a média."

---

### Slide 7 — Desafios Práticos de Engenharia (O que quebra se não cuidar)
* **Na tela:**
  * **OpenMPI CUDA-Aware real:** o OpenMPI do `apt` não suporta ponteiros da GPU -> ambiente isolado com `micromamba` (`openmpi + ucx + nccl`) e `OMPI_MCA_osc=ucx`.
  * **Reuso da janela (`MPI_Win`):** janela pré-alocada uma única vez na VRAM (80 MB) para evitar registro a cada passo.
  * **Sincronismo de Stream:** `cudaStreamSynchronize` obrigatório antes do `MPI_Put`.
  * **Isolamento do `ncclGroup`:** separar chamadas NCCL das chamadas RMA em `rma_dispatch_gradient_group` evita *deadlock* no modo `HYBRID`.
  * **Compatibilidade T4 (`sm_75`):** compilação em `PRECISION=FP32` com proteção `#ifdef ENABLE_BF16`.
* **Visual:** 5 cards curtos com ícones técnicos.
* **Fala:** "Na prática, fazer isso rodar de verdade dá alguns desafios bem interessantes de engenharia. O primeiro foi o próprio ambiente: o OpenMPI padrão do Linux não é CUDA-Aware, então montamos uma pilha com UCX configurada para RMA. No código, mantivemos a janela persistente na VRAM, sincronizamos a stream antes do `MPI_Put`, e separamos o `ncclGroup` no modo híbrido para não causar deadlock."

---

### Slide 8 — Ambiente Experimental (Kaggle `2x T4`) e Métricas
* **Na tela:**
  * **Por que Kaggle e não Colab Pro?** Colab Pro oferece apenas 1 GPU (sem comunicação real entre placas); Kaggle oferece **2x NVIDIA Tesla T4 (16 GB, PCIe Gen3 x16 — pico 15,75 GB/s)**.
  * **Workload:** GPT-2 124M (`FP32`), `tinyshakespeare`, $B=4$, $T=512$, lote global fixo de **4096 tokens** (`-d 4096`, 1 GPU faz acumulação de 2 micro-lotes para comparação justa).
  * **4 blocos de métricas:**
    1. Corretude (`loss` vs. NCCL).
    2. Microbenchmark: Latência ($\mu$s), *BusBW* e ajuste $T(n) = \alpha + \beta n$.
    3. Treino real: Média $\pm$ DP, P95 (*jitter*), `tokens/s`, Speedup $S(p)$ e Eficiência $E(p)$.
    4. Breakdown (Computação vs. Comunicação), Utilização GPU (%) e Energia (`tokens/Joule`).
* **Visual:** Tabela compacta do setup + fórmula da *Bus Bandwidth* $B_{\text{bus}} = 2 \cdot \frac{P-1}{P} \cdot \frac{S}{t}$.
* **Fala:** "Um ponto importante de infraestrutura: o Colab Pro dá só uma GPU, o que não serve para testar comunicação real entre placas. Então rodamos tudo no Kaggle com duas T4 físicas. Mantivemos o mesmo lote global de 4096 tokens tanto para 1 GPU quanto para 2 GPUs e coletamos quatro conjuntos de métricas, incluindo consumo energético e fração de comunicação."

---

### Slide 9 — Prova de Corretude (Validação Numérica)
* **Na tela:**
  * **Gráfico:** `results/figures/fig4_corretude_loss.png`.
  * **Erro absoluto máximo vs. NCCL:** `[PREENCHER: ex. 1.2e-6]`.
  * Todas as curvas de *loss* sobrepostas ao longo das 20 iterações.
* **Visual:** Gráfico `fig4_corretude_loss.png` em destaque + caixa lateral com o erro máximo.
* **Fala:** "Antes de olhar velocidade, precisava provar que o código não estava corrompendo o treino da IA. Como dá para ver no gráfico, as cinco curvas de *loss* ficam uma em cima da outra, com diferença máxima na casa de `[PREENCHER]`, que é só arredondamento normal de ponto flutuante."

---

### Slide 10 — Microbenchmark: Latência ($\mu$s) e Modelo $\alpha + \beta n$
* **Na tela:**
  * **Gráfico:** `results/figures/fig1_latencia.png` (escala log-log nos 9 tamanhos reais do GPT-2, de 3 KiB a 147 MiB).
  * **Mini-tabela $\alpha$-$\beta$:** colar `Alpha_us` e `BW_Asymp_GBs` da `table_alpha_beta.csv`.
  * `HOST_STAGED` paga penalidade fixa alta ($\alpha$) desde os menores *biases*.
* **Visual:** Gráfico à esquerda + mini-tabela do ajuste $T(n) = \alpha + \beta n$ à direita.
* **Fala:** "No microbenchmark de latência, dá para enxergar a fórmula $\alpha + \beta n$ funcionando na prática. Nos tensores pequenos de *LayerNorm* e *bias*, a latência fixa $\alpha$ domina, e o *Host-Staged* sofre muito por ter que ir e voltar na RAM da CPU. Com GPU-Direct RMA, esse custo fixo cai bastante."

---

### Slide 11 — Microbenchmark: Bus Bandwidth vs. Pico Teórico do PCIe
* **Na tela:**
  * **Gráfico:** `results/figures/fig2_busbw.png` (com linha pontilhada do pico PCIe Gen3 x16 = 15,75 GB/s).
  * Salto claro do `MPI_RMA` sobre o `HOST_STAGED` nos tensores de MBs.
  * Por que o `NCCL` lidera nos tensores gigantes: *pipelining* fino nos SMs sem voltar para a CPU entre passos do anel.
  * Ponto de cruzamento (*crossover*) que calibra o modo `HYBRID`.
* **Visual:** Gráfico `fig2_busbw.png` grande com seta apontando para o *crossover* e para a linha do PCIe.
* **Fala:** "Olhando a largura de banda efetiva em comparação ao teto físico do PCIe, o salto do RMA sobre o *Host-Staged* fica bem claro. Ao mesmo tempo, o gráfico explica por que o NCCL continua na frente nos tensores gigantes: ele faz *pipelining* fino dentro da própria GPU, enquanto o nosso anel MPI-3 volta na CPU a cada passo."

---

### Slide 12 — Treino Real GPT-2 124M: Throughput, Speedup e Jitter
* **Na tela:**
  * **Esquerda:** `results/figures/fig3_throughput_speedup.png` (Vazão `tokens/s` e Speedup).
  * **Direita:** `results/figures/fig7_boxplot_jitter.png` (Estabilidade/dispersão por passo).
  * Destaque numérico: ganho sobre `HOST_STAGED` = `[PREENCHER]%`, Eficiência = `[PREENCHER]%`, P95 = `[PREENCHER]` ms.
* **Visual:** Dois gráficos lado a lado + linha de destaque embaixo com os números da `table_summary_train.csv`.
* **Fala:** "Levando para o treino real do GPT-2, vemos o ganho direto em tokens por segundo na esquerda, e a estabilidade de cada iteração no boxplot da direita. Além de ser bem mais rápido que o *Host-Staged*, o boxplot ajuda a enxergar a diferença de estabilidade entre a sincronização ativa (`fence`) e a passiva (`lock_all/flush`)."

---

### Slide 13 — Decomposição do Passo: Computação vs. Comunicação
* **Na tela:**
  * **Gráfico:** `results/figures/fig5_breakdown.png` (barras empilhadas: azul = computação, vermelho = comunicação).
  * Tempo de computação (*Forward + Backward + AdamW*) é constante em todos os modos.
  * Fração de comunicação cai de `[X]%` (`HOST_STAGED`) para `[Y]%` (`MPI_RMA`) e `[Z]%` (`HYBRID`).
  * Ligação direta com a **Lei de Amdahl**: reduzir a parte serial/comunicação destrava o *Speedup*.
* **Visual:** Gráfico `fig5_breakdown.png` ocupando 70% do slide.
* **Fala:** "Esse gráfico é o que melhor mostra o efeito na perspectiva de Programação Paralela. A barra azul — que é a conta da IA em si — praticamente não muda. Toda a diferença de tempo vem da barra vermelha de comunicação, que encolhe drasticamente quando tiramos a CPU do caminho de dados."

---

### Slide 14 — Telemetria de Hardware e Eficiência Energética
* **Na tela:**
  * **Esquerda:** `results/figures/fig6a_gpu_util.png` (Utilização média das GPUs % ao longo do tempo).
  * **Direita:** `results/figures/fig6b_energia.png` (`tokens/Joule`).
  * `HOST_STAGED`: quedas de utilização (GPU ociosa esperando CPU) -> menos tokens por Watt.
  * `MPI_RMA` / `HYBRID`: utilização mais alta e melhor eficiência energética, com custo extra de apenas ~80 MB de VRAM para a janela RMA.
* **Visual:** Os dois gráficos lado a lado + badge com `+80 MB VRAM (janela persistente)`.
* **Fala:** "Coletamos também a telemetria real das placas a cada 200 milissegundos. No *Host-Staged*, a utilização da GPU cai toda hora porque ela fica parada esperando a CPU copiar memória. Quando usamos RMA ou o modo Híbrido, as GPUs trabalham mais cheias e entregam mais tokens treinados por Joule gasto."

---

### Slide 15 — O que o Nsight Systems (`nsys`) revela
* **Na tela:**
  * Comparação das estatísticas/timelines (`HOST_STAGED` vs. `MPI_RMA` vs. `NCCL`).
  * **`HOST_STAGED`:** blocos longos de `cudaMemcpy DtoH/HtoD` travando a linha de kernels.
  * **`MPI_RMA`:** cópias via host desaparecem; ficam transferências diretas/UCX + `rma_add_kernel`.
  * **Gargalo restante:** pequenas lacunas de controle da CPU nos `MPI_Win_fence`.
* **Visual:** Recortes do Nsight Systems (ou tabela de `nsys stats` de tempo de `memcpy`) comparando `HOST_STAGED` e `MPI_RMA`.
* **Fala:** "No perfil do Nsight Systems a gente enxerga o motivo físico de tudo isso: aquelas barras enormes de `DtoH` e `HtoD` do *Host-Staged* somem no nosso backend RMA, deixando visível apenas o custo de controle da CPU entre os passos do anel."

---

### Slide 16 — Lições Aprendidas e Trabalhos Futuros
* **Na tela:**
  * **Principal lição de sistemas:** MPI-3 RMA tira a CPU do **caminho de dados** (*data path*), mas ela ainda fica no **caminho de controle** (*control path*).
  * **Próximos passos:**
    * Comunicação iniciada de dentro do próprio kernel CUDA com **NVSHMEM** (IBGDA).
    * Sobreposição (*overlap*) assíncrona entre o *backward* da camada $L-1$ e o `put` RMA da camada $L$.
    * Escalabilidade multi-nó em cluster com **InfiniBand RDMA**.
* **Visual:** Escadinha evolutiva: `Host-Staged` (CPU em dados + controle) $\rightarrow$ `MPI-3 RMA` (CPU só no controle) $\rightarrow$ `NVSHMEM` (GPU faz tudo).
* **Fala:** "A maior lição técnica que eu tiro desse trabalho é diferenciar caminho de dados e caminho de controle. O MPI-3 RMA resolve muito bem o caminho de dados, mas a CPU ainda coordena o anel. O próximo passo natural é levar esse envio para dentro do próprio kernel CUDA com NVSHMEM e testar em múltiplos nós com InfiniBand."

---

### Slide 17 — Conclusão e Repositório
* **Na tela:**
  * Backend modular de **GPU-Direct RMA** implementado e validado no `karpathy/llm.c`.
  * Ganho consistente sobre *Host-Staged* comprovado em microbenchmark, treino real, breakdown, telemetria e energia.
  * Código, notebook Kaggle pronto para reproduzir, CSVs e gráficos em: `github.com/SEU-USUARIO/llmc-gpudirect-rma`.
  * **Obrigada! Perguntas?**
* **Visual:** QR Code apontando para o seu repositório GitHub.
* **Fala:** "Em resumo, conseguimos sair da teoria de GPU-Direct RMA e colocar a mão na massa num treinamento real de LLM em C/CUDA, medindo todos os ganhos e limitações no hardware real. Todo o código, os scripts de coleta e o notebook reproduzível do Kaggle estão abertos no GitHub. Obrigada pela atenção, fico à disposição para perguntas."