# Fase 1 — Paralelização Intra-Nó no llm.c

## Objetivo

Analisar e implementar estratégias de paralelização da função layernorm_forward do projeto llm.c, utilizando os conceitos de OpenMP e CUDA estudados na disciplina de Computação de Alto Desempenho.

## Código de referência

Repositório original: https://github.com/karpathy/llm.c

Arquivo analisado: train_gpt2.c

Função selecionada: layernorm_forward()

## Estratégias implementadas

### OpenMP

Paralelização dos laços externos utilizando:

```c
#pragma omp parallel for collapse(2) schedule(static)
```

A estratégia explora a independência existente entre os tokens, mantendo sequenciais as operações internas de acumulação.

### CUDA V1

Implementação de um kernel no qual cada thread é responsável pelo processamento de todos os canais de um token.

```cuda
int row = blockIdx.x * blockDim.x + threadIdx.x;
```

### CUDA V2

Reorganização da granularidade do paralelismo, atribuindo um bloco de 128 threads a cada token.

Foram utilizadas reduções paralelas em árvore, memória compartilhada e barreiras de sincronização para tratar as dependências existentes nos cálculos de média e variância.

## Ambiente experimental

- Google Colab
- Intel Xeon @ 2.00 GHz
- 2 processadores lógicos
- NVIDIA Tesla T4
- GCC 13.3.0
- CUDA 13.0

## Configuração dos experimentos

- Batch: 4
- Tokens por batch: 128
- Canais: 768
- Total de tokens: 512
- Total de elementos: 393216

## Resultados OpenMP

| Threads | Tempo (s) | Speedup |
|---|---:|---:|
| Sequencial | 0.001330 | 1.000 |
| 1 | 0.001360 | 0.978 |
| 2 | 0.000841 | 1.581 |
| 4 | 0.000842 | 1.580 |

## Resultados CUDA

| Implementação | Tempo mediano (ms) |
|---|---:|
| CUDA V1 | 0.323922 |
| CUDA V2 | 0.011519 |

Speedup da CUDA V2 sobre a V1: aproximadamente 28.12x.

As medições CUDA consideram os kernels, sem alocação e transferência de memória.

![Comparação CUDA](resultados/comparacao_cuda.png)

## Validação

As 15 comparações numéricas realizadas foram aprovadas.

A CUDA V2 apresentou pequenas diferenças decorrentes da alteração da ordem das operações de acumulação em ponto flutuante, permanecendo dentro da tolerância estabelecida.

## Reprodução

Abra o notebook Fase1_llmc.ipynb no Google Colab, habilite uma GPU e execute as células em sequência.

## Considerações finais

Os experimentos demonstram a importância da análise das dependências de dados, da granularidade do paralelismo e dos padrões de acesso à memória.

As implementações CUDA são versões didáticas desenvolvidas para o estudo da operação isolada, não uma substituição comprovadamente superior aos kernels otimizados do llm.c.

## Referências

- https://github.com/karpathy/llm.c
- https://www.openmp.org/specifications/
- https://docs.nvidia.com/cuda/cuda-c-programming-guide/