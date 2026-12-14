# Guia Passo a Passo: Como Configurar e Rodar a Parte 1 e a Parte 2 (No Google Colab e no Seu PC)

Este guia explica exatamente o que você precisa fazer para rodar os dois novos scripts que acabamos de criar sem perder nada do que você já fez no Google Colab.

---

## Visão Geral dos 3 Scripts Python do Seu Projeto

Agora a pasta do seu projeto terá **3 arquivos `.py`** que trabalham juntos:
1. **`federated_ids_pattern_recognition-v2.py` (O que você já rodou):** Faz a leitura e limpeza dos $17$ arquivos CSV de 2017 e 2018 ($601.393$ amostras) e gera a Tabela Principal (`table_results_2017_2018.tex`) e a Figura 1 (`fig1_latent_classifier_recovery.png`).
2. **`generate_deep_analysis_plots.py` (Parte 1 — Novo):** Importa automaticamente o arquivo acima e gera as **5 novas figuras científicas** (`fig2` a `fig6`: UMAP/t-SNE, Matriz de Confusão e F1 para cada um dos 7 ataques, Diagramas de Calibração, Curva de Escassez de Rótulos $1\%$ a $100\%$ e Curva de Convergência por Rodada) mais 2 novas tabelas LaTeX.
3. **`fl_real_network_cluster.py` (Parte 2 — Novo):** Cria o **Servidor TCP/IP Real** e os **Processos Clientes Independentes** que conversam via socket de rede na porta `9095`, medindo os Megabytes transmitidos e gerando a **Figura 7** (`fig7_network_bandwidth_and_latency.png`) e a tabela de telemetria de rede (`network_telemetry_log.csv`).

---

## Passo a Passo no Google Colab (Recomendado — Mais Rápido com GPU T4)

### Passo 1: Colocar os 2 novos arquivos `.py` na mesma pasta onde já está o seu `federated_ids_pattern_recognition-v2.py`
1. Baixe os arquivos **`generate_deep_analysis_plots.py`** e **`fl_real_network_cluster.py`** gerados aqui.
2. Suba ambos para a mesma pasta do seu Google Drive (ou para `/content/` no Colab) onde você colocou o `federated_ids_pattern_recognition-v2.py`.

### Passo 2: Instalar o pacote `umap-learn` no Colab
Abra uma célula no seu notebook do Google Colab e rode:

```python
# Instala a biblioteca oficial do UMAP para gerar a Figura 2 com projeção UMAP real
!pip install -q umap-learn
```

### Passo 3: Rodar a Parte 1 (Análise Profunda de Reconhecimento de Padrões — Figuras 2 a 6)
Na célula seguinte do Colab, execute o comando abaixo (usando os mesmos caminhos `--dir_2017` e `--dir_2018` que funcionaram na sua execução anterior):

```python
!python3 generate_deep_analysis_plots.py \
    --dir_2017 ./data/CIC-IDS2017 \
    --dir_2018 ./data/CSE-CIC-IDS2018 \
    --num_clients 10 \
    --rounds 10 \
    --local_epochs 2 \
    --max_rows_per_file 35000 \
    --output_dir ./results_2017_2018
```
* **Tempo estimado no Colab (GPU T4):** Cerca de $15$ a $20$ minutos.
* **O que vai aparecer na tela:** Ao final, ele vai imprimir no console a **Tabela A** (mostrando o F1 individual de `Benign`, `DoS`, `DDoS`, `BruteForce`, `WebAttack`, `Botnet` e `Infiltration_Recon`) e a **Tabela B** (mostrando o F1 com $1\%, 5\%, 10\%, 25\%, 50\%$ e $100\%$ de protótipos rotulados).

### Passo 4: Rodar a Parte 2 (Cluster Cliente-Servidor Real via Sockets TCP/IP — Figura 7)
Logo abaixo no Colab, crie outra célula e execute o cluster de rede real:

```python
!python3 fl_real_network_cluster.py \
    --role cluster \
    --dir_2017 ./data/CIC-IDS2017 \
    --dir_2018 ./data/CSE-CIC-IDS2018 \
    --num_clients 6 \
    --alpha 0.1 \
    --rounds 10 \
    --local_epochs 2 \
    --mu_prox 0.05 \
    --port 9095 \
    --max_rows_per_file 30000 \
    --output_dir ./results_2017_2018
```
* **O que acontece por trás dos panos aqui:** O script primeiro cria a pasta `./federated_shards/` com um arquivo separado para cada cliente (`client_0.pt` até `client_5.pt`). Depois, ele abre um Servidor TCP real na porta `9095` e dispara $6$ processos clientes reais do Linux que conectam via rede no servidor a cada rodada, enviam e recebem os pesos em pacotes binários e medem os Megabytes trafegados!

### Passo 5: Visualizar todas as Novas Figuras (Figuras 2 a 7) direto na tela do Colab
Rode esta célula no Colab para ver todos os gráficos gerados e as tabelas novas:

```python
import pandas as pd
from IPython.display import Image, display

print("=== TABELA POR CLASSE DE ATAQUE ===")
display(pd.read_csv("./results_2017_2018/table_per_class_attack_f1.csv"))

print("=== TABELA DE ESCASSEZ DE RÓTULOS (1% a 100%) ===")
display(pd.read_csv("./results_2017_2018/table_ablation_scarcity.csv"))

print("=== TELEMETRIA DE REDE TCP/IP (SERVIDOR E CLIENTES REAIS) ===")
display(pd.read_csv("./results_2017_2018/network_telemetry_log.csv"))

for fig_name in [
    "fig2_umap_tsne_latent_geometry.png",
    "fig3_per_class_f1_and_confusion_matrix.png",
    "fig4_reliability_diagrams_calibration.png",
    "fig5_ablation_label_scarcity_and_k_neighbors.png",
    "fig6_round_by_round_convergence.png",
    "fig7_network_bandwidth_and_latency.png",
]:
    print(f"\nExibindo: {fig_name}")
    display(Image(filename=f"./results_2017_2018/{fig_name}"))
```

---

## Como Rodar no Seu PC (Windows 10/11 — Core i7, 16 GB RAM)

Se você quiser testar ou demonstrar a **Parte 2 (Servidor e Clientes TCP/IP)** rodando ao vivo em janelas separadas do PowerShell no seu notebook Windows:

1. **Abra o PowerShell na pasta do projeto e instale as bibliotecas:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   pip install numpy pandas scikit-learn scipy torch matplotlib umap-learn
   ```
2. **Para testar imediatamente o Cluster Cliente-Servidor TCP/IP sem precisar esperar ler os GBs de CSV:**
   ```powershell
   python fl_real_network_cluster.py --role cluster --synthetic_demo --num_clients 4 --rounds 5
   ```
   Você verá na hora o Servidor abrindo a porta `127.0.0.1:9095` e os 4 processos Clientes conectando via rede, trocando cerca de $\sim 1,8\text{ MB}$ por rodada e salvando o gráfico na pasta `results_2017_2018`!