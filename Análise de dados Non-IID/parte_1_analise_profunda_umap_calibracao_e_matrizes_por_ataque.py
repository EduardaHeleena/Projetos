#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================
PARTE 1: ANÁLISE PROFUNDA DE RECONHECIMENTO DE PADRÕES (UPGRADE NÍVEL PUBLICAÇÃO)
Arquivo: generate_deep_analysis_plots.py
Escopo: CIC-IDS2017 + CSE-CIC-IDS2018 (Opção A)
=========================================================================================
Este script complementa o experimento principal gerando as 5 figuras analíticas e as
2 tabelas detalhadas que todo revisor de periódico (IEEE/Springer) e banca de mestrado
exigem em um artigo de Reconhecimento de Padrões:

  1. [Figura 2 - Tema DL 16 e Clássico 10] Projeção Topológica 2D (UMAP / t-SNE / PCA)
     dos Deep Embeddings (R^64) comparando Centralizado, FedAvg (alpha=0.1),
     FedProx (alpha=0.1) e Silos Naturais (2017+2018).
  2. [Figura 3 + Tabela A - Tema Clássico 7] Desempenho Individual por Classe de Ataque
     (Benign, DoS, DDoS, BruteForce, WebAttack, Botnet, Infiltration_Recon) e Matrizes
     de Confusão lado a lado (Softmax Federado vs. k-NN Mahalanobis Ledoit-Wolf).
  3. [Figura 4 - Tema DL 9] Diagramas de Confiabilidade (Reliability Diagrams) antes
     e após o Temperature Scaling (T*), visualizando a superconfiança Não-IID.
  4. [Figura 5 + Tabela B - Temas Clássicos 2, 6 e 8] Estudo de Ablação Duplo:
     (a) Curva de Escassez de Rótulos (1%, 5%, 10%, 25%, 50%, 100% dos protótipos);
     (b) Sensibilidade ao número de vizinhos k in {1, 3, 5, 7, 11, 15, 21, 31} para as
         métricas Euclidiana, Cosseno e Mahalanobis-LW.
  5. [Figura 6 - Dinâmica de Treinamento] Evolução Rodada a Rodada (r = 1..R) mostrando
     a divergência do cabeçalho Softmax vs. estabilidade geométrica dos Embeddings.
=========================================================================================
"""

import os
import copy
import argparse
import warnings
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import KNeighborsClassifier
from sklearn.covariance import LedoitWolf
from sklearn.metrics import (
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# Tenta importar UMAP caso esteja instalado no Colab; se não estiver, usa t-SNE automaticamente
try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False

# Importa as funções de leitura e treinamento do script principal v2
import importlib.util
import sys


def load_v2_module():
    """Carrega dinamicamente o arquivo federated_ids_pattern_recognition-v2.py."""
    candidates = [
        "federated_ids_pattern_recognition-v2.py",
        "federated_ids_pattern_recognition-v2_2.py",
        "federated_ids_pattern_recognition.py",
    ]
    for path in candidates:
        if os.path.exists(path):
            spec = importlib.util.spec_from_file_location("fed_v2", path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules["fed_v2"] = mod
            spec.loader.exec_module(mod)
            return mod
    raise FileNotFoundError(
        "Não foi possível encontrar 'federated_ids_pattern_recognition-v2.py' na pasta atual."
    )


# =========================================================================================
# 1. TREINAMENTO COM RASTREAMENTO RODADA A RODADA (CONVERGÊNCIA GEOMÉTRICA)
# =========================================================================================

def train_federated_with_history(
    mod,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    years_test: np.ndarray,
    client_partitions: Dict[int, np.ndarray],
    input_dim: int,
    num_classes: int,
    embedding_dim: int = 64,
    rounds: int = 12,
    local_epochs: int = 2,
    batch_size: int = 128,
    lr: float = 0.005,
    mu_prox: float = 0.0,
    device: str = "cpu",
    seed: int = 42,
) -> Tuple[nn.Module, List[Dict[str, float]]]:
    """
    Executa o treinamento federado salvando, ao final de cada rodada r=1..R:
      - Macro-F1 do cabeçalho Softmax nativo;
      - Macro-F1 do k-NN Mahalanobis-LW sobre os embeddings da rodada r;
      - Macro-F1 do k-NN Euclidiano sobre os embeddings da rodada r;
      - Razão Discriminante de Fisher (FDR) da rodada r.
    """
    global_model = mod.TabularPatternRecognitionNet(input_dim, embedding_dim, num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    total_samples = sum(len(idxs) for idxs in client_partitions.values())
    history: List[Dict[str, float]] = []

    rng = np.random.default_rng(seed)
    proto_idx = rng.choice(len(X_train), size=min(4000, len(X_train)), replace=False)
    eval_idx = rng.choice(len(X_test), size=min(4000, len(X_test)), replace=False)

    for r in range(1, rounds + 1):
        global_weights = copy.deepcopy(global_model.state_dict())
        global_params_list = [p.detach().clone() for p in global_model.parameters()]
        aggregated_weights = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in global_weights.items()}

        for _, idxs in client_partitions.items():
            if len(idxs) < 4:
                continue
            local_model = copy.deepcopy(global_model).to(device)
            local_model.train()
            optimizer = torch.optim.SGD(local_model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)

            c_dataset = TensorDataset(
                torch.tensor(X_train[idxs], dtype=torch.float32),
                torch.tensor(y_train[idxs], dtype=torch.long),
            )
            eff_bs = min(batch_size, max(4, len(idxs) // 2))
            c_loader = DataLoader(c_dataset, batch_size=eff_bs, shuffle=True, drop_last=len(idxs) > eff_bs)

            for _ in range(local_epochs):
                for bx, by in c_loader:
                    if len(bx) < 2:
                        continue
                    bx, by = bx.to(device), by.to(device)
                    optimizer.zero_grad()
                    logits, _ = local_model(bx)
                    ce_loss = criterion(logits, by)

                    if mu_prox > 0.0:
                        prox_term = 0.0
                        for lp, gp in zip(local_model.parameters(), global_params_list):
                            prox_term += torch.sum((lp - gp) ** 2)
                        loss = ce_loss + (mu_prox / 2.0) * prox_term
                    else:
                        loss = ce_loss

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(local_model.parameters(), max_norm=5.0)
                    optimizer.step()

            weight_factor = len(idxs) / float(total_samples)
            for k, v in local_model.state_dict().items():
                aggregated_weights[k] += v.to(torch.float32) * weight_factor

        global_model.load_state_dict(aggregated_weights)

        # Avaliação rápida ao final da rodada r
        _, _, Z_tr_r = mod.extract_embeddings_and_logits(global_model, X_train[proto_idx], device=device)
        _, probs_te_r, Z_te_r = mod.extract_embeddings_and_logits(global_model, X_test[eval_idx], device=device)

        y_tr_sub = y_train[proto_idx]
        y_te_sub = y_test[eval_idx]

        soft_f1 = float(f1_score(y_te_sub, np.argmax(probs_te_r, axis=1), average="macro"))
        geom_r = mod.compute_latent_geometry_metrics(Z_te_r, y_te_sub, years_test[eval_idx], seed=seed)

        scaler_z = StandardScaler()
        Z_tr_s = scaler_z.fit_transform(Z_tr_r)
        Z_te_s = scaler_z.transform(Z_te_r)

        # k-NN Euclidiano
        knn_e = KNeighborsClassifier(n_neighbors=7, metric="euclidean", weights="distance", n_jobs=-1)
        knn_e.fit(Z_tr_s, y_tr_sub)
        euc_f1 = float(f1_score(y_te_sub, knn_e.predict(Z_te_s), average="macro"))

        # k-NN Mahalanobis-LW
        lw = LedoitWolf().fit(Z_tr_s)
        eigvals, eigvecs = np.linalg.eigh(lw.precision_)
        eigvals = np.clip(eigvals, a_min=1e-8, a_max=None)
        W_lw = eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T
        knn_m = KNeighborsClassifier(n_neighbors=7, metric="euclidean", weights="distance", n_jobs=-1)
        knn_m.fit(Z_tr_s @ W_lw, y_tr_sub)
        maha_f1 = float(f1_score(y_te_sub, knn_m.predict(Z_te_s @ W_lw), average="macro"))

        history.append({
            "Round": r,
            "Softmax_MacroF1": soft_f1,
            "kNN_Euclidean_MacroF1": euc_f1,
            "kNN_Mahalanobis_MacroF1": maha_f1,
            "FDR": geom_r["FDR"],
            "Silhouette": geom_r["Silhouette"],
        })

    return global_model, history


# =========================================================================================
# 2. GERAÇÃO DAS 5 FIGURAS DE EXCELÊNCIA CIENTÍFICA (300 DPI)
# =========================================================================================

def plot_fig2_topological_projections(
    embeddings_dict: Dict[str, np.ndarray],
    y_test: np.ndarray,
    class_names: List[str],
    output_dir: str,
    max_points: int = 2200,
    seed: int = 42,
) -> None:
    """
    Gera a Figura 2: Projeção Topológica 2D (UMAP ou t-SNE) lado a lado para 4 modelos.
    """
    print("  -> Gerando Figura 2: Projeção Topológica 2D (UMAP / t-SNE) dos Deep Embeddings...")
    rng = np.random.default_rng(seed)
    if len(y_test) > max_points:
        # Amostragem estratificada para que classes raras apareçam nitidamente no gráfico
        sampled_indices = []
        for c in np.unique(y_test):
            idx_c = np.where(y_test == c)[0]
            take = min(len(idx_c), max(120, max_points // len(class_names)))
            sampled_indices.extend(rng.choice(idx_c, size=take, replace=False).tolist())
        idx_sub = np.array(sampled_indices, dtype=np.int64)
    else:
        idx_sub = np.arange(len(y_test))

    y_sub = y_test[idx_sub]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.6), dpi=300)
    cmap = plt.get_cmap("tab10")
    proj_name = "UMAP" if HAS_UMAP else "t-SNE"

    for ax, (title, Z_full) in zip(axes, embeddings_dict.items()):
        Z_sub = StandardScaler().fit_transform(Z_full[idx_sub])
        if HAS_UMAP:
            reducer = umap.UMAP(n_neighbors=15, min_dist=0.12, metric="euclidean", random_state=seed)
            coords = reducer.fit_transform(Z_sub)
        else:
            pca_init = PCA(n_components=min(15, Z_sub.shape[1]), random_state=seed).fit_transform(Z_sub)
            reducer = TSNE(n_components=2, perplexity=30, random_state=seed, init="pca", learning_rate="auto")
            coords = reducer.fit_transform(pca_init)

        for c_idx, c_name in enumerate(class_names):
            mask = y_sub == c_idx
            if np.any(mask):
                ax.scatter(
                    coords[mask, 0],
                    coords[mask, 1],
                    s=11,
                    alpha=0.75,
                    color=cmap(c_idx),
                    label=c_name,
                    edgecolors="none",
                )
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel(f"Dimensão {proj_name} 1", fontsize=9)
        ax.set_ylabel(f"Dimensão {proj_name} 2", fontsize=9)
        ax.grid(True, linestyle=":", alpha=0.4)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center",
        ncol=len(class_names),
        fontsize=9,
        frameon=True,
        bbox_to_anchor=(0.5, 1.04),
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(os.path.join(output_dir, "fig2_umap_tsne_latent_geometry.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_per_attack_and_confusion(
    y_test: np.ndarray,
    pred_softmax: np.ndarray,
    pred_knn_maha: np.ndarray,
    pred_knn_euc: np.ndarray,
    class_names: List[str],
    output_dir: str,
) -> pd.DataFrame:
    """
    Gera a Figura 3 (F1 por Classe de Ataque + Matrizes de Confusão Normalizadas)
    e salva a Tabela A (CSV e LaTeX) com os resultados individuais de cada ataque.
    """
    print("  -> Gerando Figura 3 e Tabela A: Desempenho por Classe de Ataque e Matrizes de Confusão...")
    f1_soft = f1_score(y_test, pred_softmax, average=None, labels=range(len(class_names)), zero_division=0)
    f1_maha = f1_score(y_test, pred_knn_maha, average=None, labels=range(len(class_names)), zero_division=0)
    f1_euc = f1_score(y_test, pred_knn_euc, average=None, labels=range(len(class_names)), zero_division=0)

    rows = []
    for i, cname in enumerate(class_names):
        count_i = int(np.sum(y_test == i))
        rows.append({
            "Attack_Class": cname,
            "Test_Samples": count_i,
            "Softmax_F1": float(f1_soft[i]),
            "kNN_Euclidean_F1": float(f1_euc[i]),
            "kNN_Mahalanobis_LW_F1": float(f1_maha[i]),
            "Absolute_Gain_Maha": float(f1_maha[i] - f1_soft[i]),
        })
    df_attack = pd.DataFrame(rows)
    df_attack.to_csv(os.path.join(output_dir, "table_per_class_attack_f1.csv"), index=False)
    with open(os.path.join(output_dir, "table_per_class_attack_f1.tex"), "w", encoding="utf-8") as f:
        f.write(df_attack.to_latex(index=False, float_format="%.4f"))

    fig = plt.figure(figsize=(16, 5.2), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.0, 1.0])

    # Painel A: Barras de F1 por Ataque
    ax0 = fig.add_subplot(gs[0])
    x = np.arange(len(class_names))
    w = 0.27
    ax0.bar(x - w, f1_soft, w, label="Softmax Federado (α=0.1)", color="#c44e52")
    ax0.bar(x, f1_euc, w, label="Embeddings + k-NN (Euclidiano)", color="#55a868")
    ax0.bar(x + w, f1_maha, w, label="Embeddings + k-NN (Mahalanobis-LW)", color="#4c72b0")
    ax0.set_xticks(x)
    ax0.set_xticklabels(class_names, rotation=28, ha="right", fontsize=8.5)
    ax0.set_ylim(0, 1.08)
    ax0.set_ylabel("F1-Score Individual por Classe", fontsize=10, fontweight="bold")
    ax0.set_title("(a) Recuperação das Classes Minoritárias (FedAvg α=0.1)", fontsize=10, fontweight="bold")
    ax0.grid(axis="y", linestyle="--", alpha=0.5)
    ax0.legend(fontsize=8, loc="upper right")

    # Painéis B e C: Matrizes de Confusão Normalizadas por Linha (Recall por classe)
    cm_soft = confusion_matrix(y_test, pred_softmax, labels=range(len(class_names)), normalize="true")
    cm_maha = confusion_matrix(y_test, pred_knn_maha, labels=range(len(class_names)), normalize="true")

    for ax_idx, (cm, title_cm, cmap_name) in enumerate([
        (cm_soft, "(b) Matriz de Confusão: Softmax Nativo", "Reds"),
        (cm_maha, "(c) Matriz de Confusão: k-NN Mahalanobis-LW", "Blues"),
    ], start=1):
        ax_cm = fig.add_subplot(gs[ax_idx])
        im = ax_cm.imshow(cm, interpolation="nearest", cmap=cmap_name, vmin=0.0, vmax=1.0)
        ax_cm.set_title(title_cm, fontsize=10, fontweight="bold")
        ax_cm.set_xticks(range(len(class_names)))
        ax_cm.set_yticks(range(len(class_names)))
        ax_cm.set_xticklabels(class_names, rotation=35, ha="right", fontsize=7.5)
        ax_cm.set_yticklabels(class_names if ax_idx == 1 else [], fontsize=7.5)
        ax_cm.set_xlabel("Classe Predita", fontsize=9)
        if ax_idx == 1:
            ax_cm.set_ylabel("Classe Verdadeira", fontsize=9)

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                val = cm[i, j]
                if val >= 0.05:
                    text_color = "white" if val > 0.52 else "black"
                    ax_cm.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=6.5)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig3_per_class_f1_and_confusion_matrix.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return df_attack


def plot_fig4_reliability_diagrams(
    mod,
    calib_models_data: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    output_dir: str,
) -> None:
    """
    Gera a Figura 4: Diagramas de Confiabilidade (Reliability Diagrams) pré e pós
    Temperature Scaling para comprovar visualmente o Tema DL 9.
    """
    print("  -> Gerando Figura 4: Diagramas de Confiabilidade (Calibração Probabilística)...")
    fig, axes = plt.subplots(1, len(calib_models_data), figsize=(17, 4.3), dpi=300)
    if len(calib_models_data) == 1:
        axes = [axes]

    n_bins = 12
    bin_centers = np.linspace(0.5 / n_bins, 1.0 - 0.5 / n_bins, n_bins)

    for ax, (title, (probs_pre, probs_post, y_true)) in zip(axes, calib_models_data.items()):
        ece_pre, _, _, accs_pre, confs_pre, counts_pre = mod.compute_calibration_metrics(probs_pre, y_true, n_bins=n_bins)
        ece_post, _, _, accs_post, confs_post, counts_post = mod.compute_calibration_metrics(probs_post, y_true, n_bins=n_bins)

        mask_pre = counts_pre > 10
        mask_post = counts_post > 10

        ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1.2, label="Calibração Ideal (y=x)")
        ax.plot(
            confs_pre[mask_pre], accs_pre[mask_pre],
            "-o", color="#c44e52", linewidth=2, markersize=5,
            label=f"Pré-Calibração (ECE={ece_pre:.3f})"
        )
        ax.plot(
            confs_post[mask_post], accs_post[mask_post],
            "-s", color="#4c72b0", linewidth=2, markersize=5,
            label=f"Pós-Temp. Scaling (ECE={ece_post:.3f})"
        )
        ax.fill_between(
            confs_pre[mask_pre],
            accs_pre[mask_pre],
            confs_pre[mask_pre],
            color="#c44e52",
            alpha=0.15,
        )
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Confiança Predita (Softmax)", fontsize=9)
        ax.set_ylabel("Acurácia Empírica Real", fontsize=9)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.02)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(fontsize=7.8, loc="upper left")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig4_reliability_diagrams_calibration.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig5_ablation_scarcity_and_k(
    Z_train: np.ndarray,
    y_train: np.ndarray,
    Z_test: np.ndarray,
    y_test: np.ndarray,
    softmax_baseline_f1: float,
    output_dir: str,
    max_pool: int = 8000,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Gera a Figura 5 (Estudo de Ablação exigido nos Temas Clássicos 2, 6 e 8):
      - Painel A: Variação da fração de protótipos rotulados (1%, 5%, 10%, 25%, 50%, 100%)
      - Painel B: Variação do hiperparâmetro de vizinhança k in {1, 3, 5, 7, 11, 15, 21, 31}
    """
    print("  -> Gerando Figura 5 e Tabela B: Curvas de Escassez de Rótulos (1% a 100%) e Sensibilidade a k...")
    rng = np.random.default_rng(seed)

    # Cria pool estratificado de até max_pool amostras de treino
    if len(Z_train) > max_pool:
        idx_pool = rng.choice(len(Z_train), size=max_pool, replace=False)
        Z_pool, y_pool = Z_train[idx_pool], y_train[idx_pool]
    else:
        Z_pool, y_pool = Z_train, y_train

    scaler = StandardScaler()
    Z_pool_s = scaler.fit_transform(Z_pool)
    Z_test_s = scaler.transform(Z_test)

    fractions = [0.01, 0.05, 0.10, 0.25, 0.50, 1.00]
    scarcity_rows = []

    for frac in fractions:
        n_take = max(len(np.unique(y_pool)) * 5, int(len(Z_pool_s) * frac))
        # Garante pelo menos 2 amostras de cada classe no subconjunto rotulado
        sub_indices = []
        for c in np.unique(y_pool):
            c_idxs = np.where(y_pool == c)[0]
            c_quota = max(2, int(n_take * (len(c_idxs) / len(y_pool))))
            sub_indices.extend(rng.choice(c_idxs, size=min(len(c_idxs), c_quota), replace=False).tolist())
        sub_indices = np.array(sub_indices, dtype=np.int64)

        Z_sub, y_sub = Z_pool_s[sub_indices], y_pool[sub_indices]

        # Euclidiana
        knn_e = KNeighborsClassifier(n_neighbors=min(7, len(Z_sub) // 2), metric="euclidean", weights="distance", n_jobs=-1)
        knn_e.fit(Z_sub, y_sub)
        f1_e = float(f1_score(y_test, knn_e.predict(Z_test_s), average="macro"))

        # Cosseno
        knn_c = KNeighborsClassifier(n_neighbors=min(7, len(Z_sub) // 2), metric="cosine", weights="distance", n_jobs=-1)
        knn_c.fit(Z_sub, y_sub)
        f1_c = float(f1_score(y_test, knn_c.predict(Z_test_s), average="macro"))

        # Mahalanobis-LW
        lw = LedoitWolf().fit(Z_sub)
        eigvals, eigvecs = np.linalg.eigh(lw.precision_)
        eigvals = np.clip(eigvals, a_min=1e-8, a_max=None)
        W_lw = eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T
        knn_m = KNeighborsClassifier(n_neighbors=min(7, len(Z_sub) // 2), metric="euclidean", weights="distance", n_jobs=-1)
        knn_m.fit(Z_sub @ W_lw, y_sub)
        f1_m = float(f1_score(y_test, knn_m.predict(Z_test_s @ W_lw), average="macro"))

        scarcity_rows.append({
            "Labeled_Fraction_Pct": frac * 100.0,
            "Num_Prototypes": len(sub_indices),
            "kNN_Euclidean_MacroF1": f1_e,
            "kNN_Cosine_MacroF1": f1_c,
            "kNN_Mahalanobis_LW_MacroF1": f1_m,
        })

    df_scarcity = pd.DataFrame(scarcity_rows)
    df_scarcity.to_csv(os.path.join(output_dir, "table_ablation_scarcity.csv"), index=False)
    with open(os.path.join(output_dir, "table_ablation_scarcity.tex"), "w", encoding="utf-8") as f:
        f.write(df_scarcity.to_latex(index=False, float_format="%.4f"))

    # Painel B: Variação de k in {1, 3, 5, 7, 11, 15, 21, 31}
    k_values = [1, 3, 5, 7, 11, 15, 21, 31]
    lw_full = LedoitWolf().fit(Z_pool_s)
    eigvals, eigvecs = np.linalg.eigh(lw_full.precision_)
    W_full = eigvecs @ np.diag(np.sqrt(np.clip(eigvals, 1e-8, None))) @ eigvecs.T
    Z_pool_maha = Z_pool_s @ W_full
    Z_test_maha = Z_test_s @ W_full

    k_euc_f1, k_cos_f1, k_maha_f1 = [], [], []
    for kv in k_values:
        ke = KNeighborsClassifier(n_neighbors=kv, metric="euclidean", weights="distance", n_jobs=-1).fit(Z_pool_s, y_pool)
        kc = KNeighborsClassifier(n_neighbors=kv, metric="cosine", weights="distance", n_jobs=-1).fit(Z_pool_s, y_pool)
        km = KNeighborsClassifier(n_neighbors=kv, metric="euclidean", weights="distance", n_jobs=-1).fit(Z_pool_maha, y_pool)
        k_euc_f1.append(float(f1_score(y_test, ke.predict(Z_test_s), average="macro")))
        k_cos_f1.append(float(f1_score(y_test, kc.predict(Z_test_s), average="macro")))
        k_maha_f1.append(float(f1_score(y_test, km.predict(Z_test_maha), average="macro")))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=300)

    # Plot A: Escassez de Rótulos
    pcts = df_scarcity["Labeled_Fraction_Pct"].values
    ax1.plot(pcts, df_scarcity["kNN_Euclidean_MacroF1"], "-o", linewidth=2, color="#55a868", label="k-NN (Euclidiana L2)")
    ax1.plot(pcts, df_scarcity["kNN_Cosine_MacroF1"], "-^", linewidth=2, color="#dd8452", label="k-NN (Cosseno)")
    ax1.plot(pcts, df_scarcity["kNN_Mahalanobis_LW_MacroF1"], "-s", linewidth=2, color="#4c72b0", label="k-NN (Mahalanobis-LW)")
    ax1.axhline(softmax_baseline_f1, linestyle="--", color="#c44e52", linewidth=1.8, label=f"Cabeçalho Softmax Nativo ({softmax_baseline_f1:.3f})")
    ax1.set_xscale("log")
    ax1.set_xticks(pcts)
    ax1.set_xticklabels([f"{p:g}%" for p in pcts])
    ax1.set_xlabel("Fração de Protótipos Rotulados no Espaço Latente (Escala Log)", fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Macro-F1 Score (Teste)", fontsize=9.5, fontweight="bold")
    ax1.set_title("(a) Sensibilidade à Escassez de Rótulos (Tema Clássico 6)", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0.15, 0.95)
    ax1.grid(True, which="both", linestyle=":", alpha=0.5)
    ax1.legend(fontsize=8.5, loc="lower right")

    # Plot B: Sensibilidade a k
    ax2.plot(k_values, k_euc_f1, "-o", linewidth=2, color="#55a868", label="Distância Euclidiana (L2)")
    ax2.plot(k_values, k_cos_f1, "-^", linewidth=2, color="#dd8452", label="Distância de Cosseno")
    ax2.plot(k_values, k_maha_f1, "-s", linewidth=2, color="#4c72b0", label="Distância de Mahalanobis (Ledoit-Wolf)")
    ax2.set_xticks(k_values)
    ax2.set_xlabel("Número de Vizinhos Mais Próximos (k)", fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Macro-F1 Score (Teste)", fontsize=9.5, fontweight="bold")
    ax2.set_title("(b) Estabilidade em Relação a k e Métrica (Tema Clássico 2)", fontsize=10.5, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(fontsize=8.5, loc="lower right")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig5_ablation_label_scarcity_and_k_neighbors.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return df_scarcity


def plot_fig6_round_convergence(
    history_fedavg: List[Dict[str, float]],
    history_fedprox: List[Dict[str, float]],
    output_dir: str,
) -> None:
    """
    Gera a Figura 6: Evolução rodada a rodada mostrando que os embeddings aprendem rápido
    e permanecem estáveis enquanto o cabeçalho Softmax oscila sob Não-IID (alpha=0.1).
    """
    print("  -> Gerando Figura 6: Curva de Convergência Rodada a Rodada (Softmax vs. Espaço Latente)...")
    df_avg = pd.DataFrame(history_fedavg)
    df_prox = pd.DataFrame(history_fedprox)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.6), dpi=300)

    # Painel A: Macro-F1 ao longo das rodadas
    ax1.plot(df_avg["Round"], df_avg["Softmax_MacroF1"], "--o", color="#c44e52", linewidth=1.8, label="FedAvg — Cabeçalho Softmax")
    ax1.plot(df_prox["Round"], df_prox["Softmax_MacroF1"], "-^", color="#dd8452", linewidth=1.8, label="FedProx — Cabeçalho Softmax")
    ax1.plot(df_avg["Round"], df_avg["kNN_Mahalanobis_MacroF1"], "--s", color="#4c72b0", linewidth=2.2, label="FedAvg — Embeddings + k-NN Mahalanobis")
    ax1.plot(df_prox["Round"], df_prox["kNN_Mahalanobis_MacroF1"], "-D", color="#2b5c8f", linewidth=2.2, label="FedProx — Embeddings + k-NN Mahalanobis")
    ax1.set_xlabel("Rodada de Comunicação Federada (r)", fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Macro-F1 Score (Teste)", fontsize=9.5, fontweight="bold")
    ax1.set_title("(a) Estabilidade dos Embeddings vs. Oscilação do Softmax (α=0.1)", fontsize=10, fontweight="bold")
    ax1.set_ylim(0.10, 0.95)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(fontsize=8, loc="center right")

    # Painel B: Evolução da Razão de Fisher (FDR) e Silhueta ao longo das rodadas
    ax2.plot(df_avg["Round"], df_avg["FDR"], "--o", color="#8172b2", linewidth=2, label="FedAvg — Razão de Fisher (FDR)")
    ax2.plot(df_prox["Round"], df_prox["FDR"], "-s", color="#55a868", linewidth=2, label="FedProx — Razão de Fisher (FDR)")
    ax2.set_xlabel("Rodada de Comunicação Federada (r)", fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Fisher Discriminant Ratio (FDR)", fontsize=9.5, fontweight="bold")
    ax2.set_title("(b) Evolução da Separabilidade Geométrica Latente por Rodada", fontsize=10, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(fontsize=8.5, loc="best")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig6_round_by_round_convergence.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


# =========================================================================================
# 3. ORQUESTRADOR PRINCIPAL DA PARTE 1
# =========================================================================================

def main():
    parser = argparse.ArgumentParser(description="Parte 1: Geração de Gráficos e Tabelas Profundas de Reconhecimento de Padrões")
    parser.add_argument("--dir_2017", type=str, default="./data/CIC-IDS2017")
    parser.add_argument("--dir_2018", type=str, default="./data/CSE-CIC-IDS2018")
    parser.add_argument("--output_dir", type=str, default="./results_2017_2018")
    parser.add_argument("--num_clients", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--local_epochs", type=int, default=2)
    parser.add_argument("--embedding_dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--max_rows_per_file", type=int, default=35000)
    parser.add_argument("--synthetic_demo", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    mod = load_v2_module()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=========================================================================")
    print(f" INICIANDO PARTE 1: ANÁLISE VISUAL E ABLAÇÃO PROFUNDA | Device: {device}")
    print("=========================================================================")

    X, y, years, silos, _ = mod.load_combined_2017_2018_dataset(
        dir_2017=args.dir_2017,
        dir_2018=args.dir_2018,
        max_rows_per_file=args.max_rows_per_file,
        synthetic_demo=args.synthetic_demo,
        seed=args.seed,
    )

    strat_key = [f"{y_i}_{yr_i}" for y_i, yr_i in zip(y, years)]
    idx_all = np.arange(len(X))
    idx_train, idx_temp = train_test_split(idx_all, test_size=0.30, stratify=strat_key, random_state=args.seed)
    strat_temp = [strat_key[i] for i in idx_temp]
    idx_val, idx_test = train_test_split(idx_temp, test_size=0.50, stratify=strat_temp, random_state=args.seed)

    scaler = RobustScaler()
    X_train = np.clip(scaler.fit_transform(X[idx_train]), -15.0, 15.0).astype(np.float32)
    X_val = np.clip(scaler.transform(X[idx_val]), -15.0, 15.0).astype(np.float32)
    X_test = np.clip(scaler.transform(X[idx_test]), -15.0, 15.0).astype(np.float32)

    y_train, y_val, y_test = y[idx_train], y[idx_val], y[idx_test]
    years_test = years[idx_test]
    silos_train = silos[idx_train]

    input_dim = X_train.shape[1]
    num_classes = len(mod.CANONICAL_CLASSES)

    # 1. Modelo Centralizado
    print("\n[Etapa 1/4] Extraindo representações do Modelo Centralizado...")
    central_model = mod.train_centralized_model(
        X_train, y_train, input_dim, num_classes,
        embedding_dim=args.embedding_dim, epochs=args.rounds, device=device
    )
    logits_val_c, _, _ = mod.extract_embeddings_and_logits(central_model, X_val, device=device)
    logits_te_c, probs_te_c, Z_te_c = mod.extract_embeddings_and_logits(central_model, X_test, device=device)
    t_c = mod.fit_temperature_scaling(logits_val_c, y_val)
    sh_c = (logits_te_c / t_c) - np.max(logits_te_c / t_c, axis=1, keepdims=True)
    probs_post_c = np.exp(sh_c) / np.sum(np.exp(sh_c), axis=1, keepdims=True)

    # 2. Cenário Crítico Dirichlet alpha = 0.1 (FedAvg e FedProx com histórico rodada a rodada)
    print("\n[Etapa 2/4] Treinando e rastreando convergência em Dirichlet alpha=0.1 (FedAvg & FedProx)...")
    parts_01 = mod.partition_dirichlet_non_iid(y_train, num_clients=args.num_clients, alpha=0.1, seed=args.seed)

    fedavg_01, hist_avg = train_federated_with_history(
        mod, X_train, y_train, X_test, y_test, years_test, parts_01,
        input_dim, num_classes, embedding_dim=args.embedding_dim,
        rounds=args.rounds, local_epochs=args.local_epochs, lr=args.lr,
        mu_prox=0.0, device=device, seed=args.seed
    )
    fedprox_01, hist_prox = train_federated_with_history(
        mod, X_train, y_train, X_test, y_test, years_test, parts_01,
        input_dim, num_classes, embedding_dim=args.embedding_dim,
        rounds=args.rounds, local_epochs=args.local_epochs, lr=args.lr,
        mu_prox=0.05, device=device, seed=args.seed
    )

    _, _, Z_tr_avg01 = mod.extract_embeddings_and_logits(fedavg_01, X_train, device=device)
    logits_val_avg01, _, _ = mod.extract_embeddings_and_logits(fedavg_01, X_val, device=device)
    logits_te_avg01, probs_te_avg01, Z_te_avg01 = mod.extract_embeddings_and_logits(fedavg_01, X_test, device=device)
    t_avg01 = mod.fit_temperature_scaling(logits_val_avg01, y_val)
    sh_avg01 = (logits_te_avg01 / t_avg01) - np.max(logits_te_avg01 / t_avg01, axis=1, keepdims=True)
    probs_post_avg01 = np.exp(sh_avg01) / np.sum(np.exp(sh_avg01), axis=1, keepdims=True)

    logits_val_prox01, _, _ = mod.extract_embeddings_and_logits(fedprox_01, X_val, device=device)
    logits_te_prox01, probs_te_prox01, Z_te_prox01 = mod.extract_embeddings_and_logits(fedprox_01, X_test, device=device)
    t_prox01 = mod.fit_temperature_scaling(logits_val_prox01, y_val)
    sh_prox01 = (logits_te_prox01 / t_prox01) - np.max(logits_te_prox01 / t_prox01, axis=1, keepdims=True)
    probs_post_prox01 = np.exp(sh_prox01) / np.sum(np.exp(sh_prox01), axis=1, keepdims=True)

    # 3. Cenário Silos Naturais 2017 + 2018
    print("\n[Etapa 3/4] Treinando modelo em Silos Naturais Cross-Year (2017 + 2018)...")
    parts_silos = mod.partition_natural_silos_2017_2018(silos_train, max_clients=args.num_clients)
    fedavg_silos = mod.train_federated_model(
        X_train, y_train, parts_silos, input_dim, num_classes,
        embedding_dim=args.embedding_dim, rounds=args.rounds,
        local_epochs=args.local_epochs, lr=args.lr, mu_prox=0.0, device=device
    )
    logits_val_silo, _, _ = mod.extract_embeddings_and_logits(fedavg_silos, X_val, device=device)
    logits_te_silo, probs_te_silo, Z_te_silo = mod.extract_embeddings_and_logits(fedavg_silos, X_test, device=device)
    t_silo = mod.fit_temperature_scaling(logits_val_silo, y_val)
    sh_silo = (logits_te_silo / t_silo) - np.max(logits_te_silo / t_silo, axis=1, keepdims=True)
    probs_post_silo = np.exp(sh_silo) / np.sum(np.exp(sh_silo), axis=1, keepdims=True)

    # Predições detalhadas no cenário extremo (FedAvg alpha=0.1) para a Figura 3
    rng = np.random.default_rng(args.seed)
    proto_sub = rng.choice(len(Z_tr_avg01), size=min(6000, len(Z_tr_avg01)), replace=False)
    scaler_z = StandardScaler()
    Z_tr_s = scaler_z.fit_transform(Z_tr_avg01[proto_sub])
    Z_te_s = scaler_z.transform(Z_te_avg01)
    y_tr_sub = y_train[proto_sub]

    knn_euc = KNeighborsClassifier(n_neighbors=7, metric="euclidean", weights="distance", n_jobs=-1).fit(Z_tr_s, y_tr_sub)
    pred_euc_01 = knn_euc.predict(Z_te_s)

    lw = LedoitWolf().fit(Z_tr_s)
    eigvals, eigvecs = np.linalg.eigh(lw.precision_)
    W_lw = eigvecs @ np.diag(np.sqrt(np.clip(eigvals, 1e-8, None))) @ eigvecs.T
    knn_maha = KNeighborsClassifier(n_neighbors=7, metric="euclidean", weights="distance", n_jobs=-1).fit(Z_tr_s @ W_lw, y_tr_sub)
    pred_maha_01 = knn_maha.predict(Z_te_s @ W_lw)
    pred_soft_01 = np.argmax(probs_te_avg01, axis=1)

    # 4. Geração de todas as figuras e tabelas
    print("\n[Etapa 4/4] Renderizando painéis visuais em 300 DPI e tabelas LaTeX...")
    plot_fig2_topological_projections(
        embeddings_dict={
            "(a) Centralizado (2017+2018)": Z_te_c,
            "(b) FedAvg (Dirichlet α=0.1)": Z_te_avg01,
            "(c) FedProx (Dirichlet α=0.1)": Z_te_prox01,
            "(d) Silos Naturais (2017↔2018)": Z_te_silo,
        },
        y_test=y_test,
        class_names=mod.CANONICAL_CLASSES,
        output_dir=args.output_dir,
        seed=args.seed,
    )

    df_attack = plot_fig3_per_attack_and_confusion(
        y_test=y_test,
        pred_softmax=pred_soft_01,
        pred_knn_maha=pred_maha_01,
        pred_knn_euc=pred_euc_01,
        class_names=mod.CANONICAL_CLASSES,
        output_dir=args.output_dir,
    )

    plot_fig4_reliability_diagrams(
        mod=mod,
        calib_models_data={
            "(a) Centralizado (ERM)": (probs_te_c, probs_post_c, y_test),
            "(b) FedAvg (Dirichlet α=0.1)": (probs_te_avg01, probs_post_avg01, y_test),
            "(c) FedProx (Dirichlet α=0.1)": (probs_te_prox01, probs_post_prox01, y_test),
            "(d) Silos Naturais (2017+2018)": (probs_te_silo, probs_post_silo, y_test),
        },
        output_dir=args.output_dir,
    )

    df_scarcity = plot_fig5_ablation_scarcity_and_k(
        Z_train=Z_tr_avg01,
        y_train=y_train,
        Z_test=Z_te_avg01,
        y_test=y_test,
        softmax_baseline_f1=float(f1_score(y_test, pred_soft_01, average="macro")),
        output_dir=args.output_dir,
        seed=args.seed,
    )

    plot_fig6_round_convergence(
        history_fedavg=hist_avg,
        history_fedprox=hist_prox,
        output_dir=args.output_dir,
    )

    print("\n==================== TABELA A: F1 POR CLASSE DE ATAQUE (α=0.1) ====================")
    print(df_attack.to_string(index=False))
    print("\n================ TABELA B: SENSIBILIDADE À ESCASSEZ DE RÓTULOS ====================")
    print(df_scarcity.to_string(index=False))
    print(f"\n[CONCLUÍDO PARTE 1] Todas as 5 novas figuras (Fig 2 a Fig 6) e tabelas salvas em: {args.output_dir}")


if __name__ == "__main__":
    main()