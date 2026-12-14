# Guia de Configuração e Execução — Ambiente Remoto (Google Colab) e Local

Este documento descreve o procedimento completo para configurar o ambiente e reproduzir os experimentos do projeto de **Reconhecimento de Padrões em Aprendizado Federado Não-IID (`CIC-IDS2017` + `CSE-CIC-IDS2018`)**, tanto em ambiente remoto (**Google Colab**) quanto em máquina local (**Windows/Linux**).

---

## 1. Visão Geral e Relação entre os Módulos

A estrutura do projeto é composta por três scripts Python principais que operam de forma modular:

1. **`federated_ids_pattern_recognition-v2.py` (Módulo Base):** Implementa a leitura, higienização e harmonização dos arquivos CSV do `CIC-IDS2017` e do `CSE-CIC-IDS2018` ($601.393$ amostras, $d = 68$ atributos ativos, $C = 7$ classes), além do treinamento centralizado e federado (`FedAvg` e `FedProx`). Gera a tabela principal (`table_results_2017_2018.tex`) e a **Figura 1**.
2. **`generate_deep_analysis_plots.py` (Parte 1 — Análise Profunda):** Importa dinamicamente as funções e classes do módulo base (`federated_ids_pattern_recognition-v2.py`) e executa análises complementares de Reconhecimento de Padrões, gerando as **Figuras 2 a 6** (projeção UMAP/t-SNE, matrizes de confusão e F1 por classe de ataque, diagramas de confiabilidade ECE, curvas de escassez de rótulos de $1\%$ a $100\%$ e convergência por rodada) e as tabelas detalhadas em CSV e LaTeX.
3. **`fl_real_network_cluster.py` (Parte 2 — Arquitetura Cliente-Servidor TCP/IP):** Também importa o módulo base e instancia um Servidor Central TCP/IP (porta `9095`) e processos Clientes independentes que trocam tensores serializados em rede real, gerando a **Figura 7** e os logs de telemetria de banda e latência (`network_telemetry_log.csv`).

> **Nota sobre independência de execução:** Os scripts da Parte 1 e da Parte 2 **não dependem dos arquivos de saída (CSVs)** gerados previamente pelo módulo base; eles exigem apenas que o arquivo `federated_ids_pattern_recognition-v2.py` esteja presente no mesmo diretório para importação das funções de carregamento e modelagem.

---

## 2. Organização dos Datasets e Observação sobre o GitHub

Para execução com dados reais, os arquivos CSV devem estar organizados em dois diretórios distintos:

```text
data/
├── CIC-IDS2017/
│   └── (*.csv do CIC-IDS2017)
└── CIC-IDS2018/
    └── (*.csv do CSE-CIC-IDS2018)
```

* **Limitação de tamanho no GitHub:** O GitHub impõe um limite rígido de $100\text{ MB}$ por arquivo individual. Caso o repositório contenha versões pré-amostradas/reduzidas dos CSVs dentro de `./data/`, o fluxo via `git clone` funcionará integralmente sem etapas adicionais. Caso os CSVs originais completos ultrapassem esse limite, recomenda-se manter apenas o código no GitHub e armazenar a pasta `data/` no Google Drive (para o Colab) ou no disco local.
* **Modo de demonstração sintética:** Todos os três scripts aceitam a flag `--synthetic_demo`, permitindo validar todo o pipeline sem a necessidade de baixar os arquivos CSV.

---

## 3. Execução Remota no Google Colab (Recomendado — GPU T4)

O repositório disponibiliza o notebook **`executar_experimentos_colab.ipynb`**, pronto para importação direta no Google Colab. O usuário também pode seguir o fluxo manual abaixo:

### Passo 1: Seleção do Acelerador de Hardware
No Google Colab, deve-se acessar **Ambiente de execução $\rightarrow$ Alterar o tipo de ambiente de execução** e selecionar **T4 GPU** (não utilizar TPU, pois os classificadores do `scikit-learn` e o código PyTorch padrão operam sobre CUDA/CPU).

### Passo 2: Clonagem do Repositório e Instalação das Dependências
Em uma célula do notebook, executa-se:

```python
!git clone https://github.com/stehmaria/Projetos.git /content/Projetos
%cd "/content/Projetos/Análise de dados Non-IID"
!pip install -q -r requirements.txt
```

### Passo 3: Definição do Caminho dos Datasets
* **Cenário A (Datasets presentes no repositório clonado):** Utilizar `./data/CIC-IDS2017` e `./data/CIC-IDS2018`.
* **Cenário B (Datasets armazenados no Google Drive):** Montar o Drive com `drive.mount('/content/drive')` e informar os caminhos absolutos correspondentes nos parâmetros `--dir_2017` e `--dir_2018`.

### Passo 4: Execução dos Experimentos
1. **Experimento Base (Opcional, caso ainda não tenha sido executado):**
   ```bash
   !python3 federated_ids_pattern_recognition-v2.py \
       --dir_2017 ./data/CIC-IDS2017 \
       --dir_2018 ./data/CIC-IDS2018 \
       --partition_mode both \
       --num_clients 10 \
       --alphas 1.0 0.1 \
       --rounds 10 \
       --local_epochs 2 \
       --max_rows_per_file 35000 \
       --output_dir ./results_2017_2018
   ```
2. **Parte 1 — Análise Profunda (Figuras 2 a 6 e Tabelas A e B):**
   ```bash
   !python3 generate_deep_analysis_plots.py \
       --dir_2017 ./data/CIC-IDS2017 \
       --dir_2018 ./data/CIC-IDS2018 \
       --num_clients 10 \
       --rounds 10 \
       --local_epochs 2 \
       --max_rows_per_file 35000 \
       --output_dir ./results_2017_2018
   ```
3. **Parte 2 — Cluster Cliente-Servidor Real via TCP/IP (Figura 7 e Telemetria):**
   ```bash
   !python3 fl_real_network_cluster.py \
       --role cluster \
       --dir_2017 ./data/CIC-IDS2017 \
       --dir_2018 ./data/CIC-IDS2018 \
       --num_clients 6 \
       --alpha 0.1 \
       --rounds 10 \
       --local_epochs 2 \
       --mu_prox 0.05 \
       --port 9095 \
       --max_rows_per_file 30000 \
       --output_dir ./results_2017_2018
   ```

### Passo 5: Persistência dos Artefatos
Ao término da execução, recomenda-se compactar a pasta `./results_2017_2018` (`!zip -r results_2017_2018.zip ./results_2017_2018`) para download ou copiar seu conteúdo para o Google Drive, evitando perda de dados ao encerrar a sessão do Colab.

---

## 4. Execução Local (Windows / Linux)

A execução local requer Python $3.10+$ e recomenda-se o mínimo de $16\text{ GB}$ de memória RAM para o carregamento dos datasets completos.

### Passo 1: Clonagem e Criação do Ambiente Virtual
```bash
git clone https://github.com/stehmaria/Projetos.git
cd "Projetos/Análise de dados Non-IID"
python -m venv venv
```

Ativação do ambiente virtual e instalação das bibliotecas:
* **Linux / macOS:**
  ```bash
  source venv/bin/activate
  pip install -r requirements.txt
  ```
* **Windows (PowerShell):**
  ```powershell
  .\venv\Scripts\Activate.ps1
  pip install -r requirements.txt
  ```

### Passo 2: Validação Rápida em Modo Sintético
Antes de processar os gigabytes de CSV, recomenda-se validar a instalação e a comunicação TCP/IP local com o modo sintético:

```bash
python generate_deep_analysis_plots.py --synthetic_demo --rounds 3 --output_dir ./results_demo
python fl_real_network_cluster.py --role cluster --synthetic_demo --num_clients 4 --rounds 3 --output_dir ./results_demo
```

### Passo 3: Execução com Dados Reais
Com os CSVs posicionados em `./data/CIC-IDS2017` e `./data/CIC-IDS2018`, executam-se exatamente os mesmos comandos descritos no Passo 4 da Seção 3 (omitindo o prefixo `!` do Colab). Para executar Servidor e Clientes em terminais separados na mesma máquina ou em máquinas distintas na rede, deve-se consultar o guia dedicado em `README_CLIENT_SERVER.md`.

---

## 5. Artefatos Gerados

Ao final do pipeline completo, o diretório `./results_2017_2018/` conterá:

* **Figuras em $300\text{ DPI}$:** `fig1_latent_classifier_recovery.png`, `fig2_umap_tsne_latent_geometry.png`, `fig3_per_class_f1_and_confusion_matrix.png`, `fig4_reliability_diagrams_calibration.png`, `fig5_ablation_label_scarcity_and_k_neighbors.png`, `fig6_round_by_round_convergence.png` e `fig7_network_bandwidth_and_latency.png`.
* **Tabelas Científicas (CSV e LaTeX):** `federated_2017_2018_experimental_results.csv`, `table_results_2017_2018.tex`, `table_per_class_attack_f1.csv/.tex`, `table_ablation_scarcity.csv/.tex`, `network_telemetry_log.csv` e `table_network_telemetry.tex`.