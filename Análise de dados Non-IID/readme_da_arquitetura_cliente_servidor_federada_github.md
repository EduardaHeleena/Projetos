# Distributed Federated NIDS: Real TCP/IP Client-Server Architecture & Latent Space Pattern Recognition (`CIC-IDS2017` + `CSE-CIC-IDS2018`)

Este módulo implementa a **Arquitetura Distribuída Cliente-Servidor Real via Sockets TCP/IP** (`fl_real_network_cluster.py`) para Detecção de Intrusão em Redes Federada sob condições severas de heterogeneidade estatística (**Não-IID**).

Diferentemente de simulações puramente em memória, cada **Cliente Federado** e o **Servidor Central de Agregação** operam como processos independentes de sistema operacional que se comunicam exclusivamente através de **streams TCP/IP** com serialização binária de tensores (`Length-Prefixed Binary Tensor Framing`), contabilizando o volume exato de tráfego de rede em Megabytes ($\text{MB}$) e a latência de sincronização por rodada.

---

## 1. Visão Geral da Arquitetura de Rede

```text
+-----------------------------------------------------------------------------------+
|                     SERVIDOR CENTRAL DE AGREGAÇÃO (TCP :9095)                     |
|  1. Escuta conexões TCP/IP dos K Clientes (SOCs / Sub-redes / Filiais)            |
|  2. Transmite o estado global w^(r) (Downlink Broadcast)                          |
|  3. Recebe atualizações locais w_k^(r,E) e agrega via FedAvg / FedProx            |
|  4. Extrai Deep Embeddings (R^64) e executa k-NN (Euclidiano / Mahalanobis-LW)    |
+-----------------------------------------+-----------------------------------------+
                                          |
                 Protocolo Binário TCP/IP | Cabeçalho 8-Bytes (uint64) + Payload PyTorch
        +---------------------------------+---------------------------------+
        |                                 |                                 |
        v                                 v                                 v
+-----------------------+       +-----------------------+       +-----------------------+
|   PROCESSO CLIENTE 0  |       |   PROCESSO CLIENTE 1  |       |  PROCESSO CLIENTE K-1 |
|  Silo Privado:        |       |  Silo Privado:        |       |  Silo Privado:        |
|  `client_0.pt`        |       |  `client_1.pt`        |       |  `client_{K-1}.pt`    |
|  Treino SGD + Proximal|       |  Treino SGD + Proximal|       |  Treino SGD + Proximal|
|  Zero Raw Data Leak   |       |  Zero Raw Data Leak   |       |  Zero Raw Data Leak   |
+-----------------------+       +-----------------------+       +-----------------------+
```

### Principais Características de Engenharia e Segurança
* **Isolamento Físico de Shards (Zero Data Leakage):** Os dados brutos de tráfego de cada cliente são particionados em arquivos independentes (`federated_shards/client_k.pt`). Nenhum processo cliente tem acesso aos arquivos dos demais clientes ou ao conjunto de teste do servidor.
* **Protocolo de Framing Binário sobre TCP (`send_framed_msg` / `recv_framed_msg`):** Como o protocolo TCP é orientado a *stream* (onde pacotes grandes de pesos neurais são fragmentados em múltiplos segmentos MTU), cada mensagem começa com um cabeçalho `uint64` *big-endian* de $8\text{ bytes}$ (`>Q`) indicando o tamanho exato do buffer serializado, garantindo reconstrução íntegra dos tensores.
* **Telemetria Real de Comunicação (`network_telemetry_log.csv`):** O servidor registra, a cada rodada $r \in \{1, \dots, R\}$, o tráfego de *Downlink* ($\text{MB}$ enviados do servidor aos clientes), *Uplink* ($\text{MB}$ enviados dos clientes ao servidor), tráfego acumulado e tempo de *Round-Trip* (latência de treinamento + rede).
* **Desacoplamento no Servidor (Motor Latente de Mahalanobis Ledoit-Wolf):** Ao final de cada rodada de agregação TCP, o servidor avalia tanto o cabeçalho `Softmax` global quanto os classificadores baseados em distância ($k$-NN Euclidiano e $k$-NN Mahalanobis regularizado por Ledoit-Wolf) sobre os *deep embeddings* ($\mathbb{R}^{64}$).

---

## 2. Estrutura de Arquivos do Repositório

```text
├── federated_ids_pattern_recognition-v2.py  # Pipeline base de harmonização 2017+2018 e avaliação
├── generate_deep_analysis_plots.py          # Parte 1: UMAP, Matrizes por Ataque, Calibração e Ablação
├── fl_real_network_cluster.py               # Parte 2: Servidor e Clientes TCP/IP Reais + Orquestrador
├── README.md                                # Documentação científica geral do projeto
├── README_CLIENT_SERVER.md                  # Documentação da arquitetura distribuída Cliente-Servidor
└── results_2017_2018/                       # Gráficos (300 DPI), logs de rede e tabelas LaTeX
```

---

## 3. Como Executar a Arquitetura Cliente-Servidor

O script `fl_real_network_cluster.py` suporta dois modos de operação: **Modo Orquestrador Automático (1 clique)** e **Modo Manual Multi-Terminal (ou Multi-Máquina)**.

### Opção A: Modo Orquestrador Automático (Ideal para Google Colab ou Teste Rápido Local)
Com um único comando, o orquestrador prepara os silos isolados, inicia o processo do **Servidor TCP** em *background*, dispara $K$ processos **Clientes** independentes no sistema operacional que conectam via socket em `127.0.0.1:9095`, executa todas as rodadas e gera os gráficos de telemetria:

```bash
python3 fl_real_network_cluster.py \
    --role cluster \
    --dir_2017 ./data/CIC-IDS2017 \
    --dir_2018 ./data/CSE-CIC-IDS2018 \
    --num_clients 6 \
    --alpha 0.1 \
    --rounds 10 \
    --local_epochs 2 \
    --mu_prox 0.05 \
    --port 9095 \
    --output_dir ./results_2017_2018
```

*(Para testar imediatamente sem precisar dos gigabytes de CSV, adicione a flag `--synthetic_demo`).*

---

### Opção B: Execução em Terminais Separados (ou Máquinas Diferentes na Rede)

Se você desejar demonstrar ao vivo em banca (ou no seu PC) o servidor esperando conexões e os clientes conectando a partir de janelas de terminal distintas:

**Passo 1 — Gerar os silos isolados de cada cliente em disco:**
```bash
python3 fl_real_network_cluster.py \
    --role prepare \
    --dir_2017 ./data/CIC-IDS2017 \
    --dir_2018 ./data/CSE-CIC-IDS2018 \
    --num_clients 4 \
    --alpha 0.1 \
    --shard_dir ./federated_shards
```

**Passo 2 — No Terminal 1, iniciar o Servidor Central TCP/IP:**
```bash
python3 fl_real_network_cluster.py \
    --role server \
    --host 0.0.0.0 \
    --port 9095 \
    --num_clients 4 \
    --rounds 5 \
    --mu_prox 0.05 \
    --shard_dir ./federated_shards \
    --output_dir ./results_2017_2018
```

**Passo 3 — Nos Terminais 2, 3, 4 e 5, iniciar cada Processo Cliente apontando para o IP do Servidor:**
```bash
# Terminal 2 (Cliente 0):
python3 fl_real_network_cluster.py --role client --client_id 0 --host 127.0.0.1 --port 9095 --rounds 5 --client_loop_rounds

# Terminal 3 (Cliente 1):
python3 fl_real_network_cluster.py --role client --client_id 1 --host 127.0.0.1 --port 9095 --rounds 5 --client_loop_rounds

# Terminal 4 (Cliente 2):
python3 fl_real_network_cluster.py --role client --client_id 2 --host 127.0.0.1 --port 9095 --rounds 5 --client_loop_rounds

# Terminal 5 (Cliente 3):
python3 fl_real_network_cluster.py --role client --client_id 3 --host 127.0.0.1 --port 9095 --rounds 5 --client_loop_rounds
```

---

## 4. Artefatos e Métricas Gerados pela Arquitetura Distribuída

Ao concluir a execução, o servidor exporta automaticamente na pasta `./results_2017_2018/`:
1. **`network_telemetry_log.csv` & `table_network_telemetry.tex`:** Registro rodada a rodada contendo `MB_Downlink_TX`, `MB_Uplink_RX`, `Cumulative_Traffic_MB`, `Round_Latency_Sec`, `Softmax_MacroF1`, `kNN_Euclidean_MacroF1`, `kNN_Mahalanobis_MacroF1` e `FDR`.
2. **`fig7_network_bandwidth_and_latency.png` ($300\text{ DPI}$):** Painel duplo exibindo a curva de eficiência de comunicação ($\text{Macro-F1}$ em função dos Megabytes transmitidos na rede TCP/IP) e o perfil de consumo de banda (*Uplink* vs. *Downlink*) e latência por rodada.