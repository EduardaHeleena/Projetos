import os
import re
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 300
})

NGPUS = int(sys.argv[1]) if len(sys.argv) > 1 else 2
PEAK_LINK_GBS = float(sys.argv[2]) if len(sys.argv) > 2 else 15.75  # PCIe Gen3 x16 ~15.75 GB/s
LOG_DIR = "results/logs"
FIG_DIR = "results/figures"
os.makedirs(FIG_DIR, exist_ok=True)

MODES = ["HOST_STAGED", "MPI_RMA", "MPI_RMA_PASSIVE", "NCCL", "HYBRID"]


def parse_train_log(path):
    step_pat = re.compile(
        r"step\s+(\d+)/\d+\s*\|\s*train loss\s+([\d\.]+).*?\|\s*([\d\.]+)\s*ms\s*\|\s*([\d\.]+)\s*tok/s"
    )
    comm_pat = re.compile(r"\[RMA-PROFILE\]\s*total_comm_ms=([\d\.]+)\s*calls=(\d+)")
    rows = []
    total_comm_ms = np.nan
    if not os.path.exists(path):
        return pd.DataFrame(), total_comm_ms
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = step_pat.search(line)
            if m:
                rows.append({
                    "step": int(m.group(1)),
                    "loss": float(m.group(2)),
                    "time_ms": float(m.group(3)),
                    "tok_s": float(m.group(4)),
                })
            cm = comm_pat.search(line)
            if cm:
                total_comm_ms = float(cm.group(1))
    return pd.DataFrame(rows), total_comm_ms


def fit_alpha_beta(df_micro):
    """Ajuste ponderado T(n) = alpha + beta * n para evitar dominancia de tensores gigantes."""
    print("\n=== MODELO ANALITICO T(n) = alpha + beta * n ===")
    rows = []
    for backend, grp in df_micro.groupby("backend"):
        x = grp["bytes"].values.astype(float)
        y = grp["latency_us"].values.astype(float)
        # Peso inversamente proporcional ao tamanho preserva precisao em alpha e beta
        weights = 1.0 / np.maximum(x, 1.0)
        beta_us_per_byte, alpha_us = np.polyfit(x, y, 1, w=weights)
        bw_asymptotic_gbs = (1.0 / (beta_us_per_byte * 1e-6)) / 1e9 if beta_us_per_byte > 0 else np.nan
        max_busbw = grp["busbw_gbs"].max()
        pct_peak = (max_busbw / PEAK_LINK_GBS) * 100.0
        rows.append({
            "Backend": backend,
            "Alpha_us": round(alpha_us, 2),
            "Beta_ns_per_B": round(beta_us_per_byte * 1e3, 4),
            "BW_Asymp_GBs": round(bw_asymptotic_gbs, 2),
            "Peak_BusBW_GBs": round(max_busbw, 2),
            "Link_Eff_pct": round(pct_peak, 1)
        })
    df_ab = pd.DataFrame(rows)
    print(df_ab.to_string(index=False))
    df_ab.to_csv(f"{LOG_DIR}/alpha_beta_fit.csv", index=False)


def main():
    # 1. Ajuste alpha-beta + linha de pico teorico no BusBW
    micro_path = f"{LOG_DIR}/microbench_{NGPUS}gpu.csv"
    if os.path.exists(micro_path):
        df_m = pd.read_csv(micro_path)
        fit_alpha_beta(df_m)

        fig, ax = plt.subplots(figsize=(8.2, 4.8))
        for backend, grp in df_m.groupby("backend"):
            grp = grp.sort_values("bytes")
            ax.plot(grp["bytes"] / 1024.0, grp["busbw_gbs"], marker="s", linewidth=2, label=backend)
        ax.axhline(PEAK_LINK_GBS, color="black", linestyle="--", linewidth=1.3,
                   label=f"Pico Teorico Link ({PEAK_LINK_GBS:.1f} GB/s)")
        ax.set_xscale("log")
        ax.set_xlabel("Tamanho do Tensor (KiB) — Escala Log")
        ax.set_ylabel("Bus Bandwidth (GB/s)")
        ax.set_title(f"Bus Bandwidth vs. Pico Teorico do Barramento ({NGPUS} GPUs)")
        ax.legend(fontsize=9)
        plt.tight_layout()
        plt.savefig(f"{FIG_DIR}/fig2b_busbw_vs_pico.png")
        plt.close()

    # 2. Decomposicao Computacao vs Comunicacao + Estatisticas de Jitter (Boxplot)
    breakdown_rows = []
    step_times_by_mode = {}
    stats_rows = []

    for mode in MODES:
        df, total_comm_ms = parse_train_log(f"{LOG_DIR}/train_{NGPUS}gpu_{mode}.log")
        if df.empty:
            continue
        steady = df.iloc[2:] if len(df) > 2 else df
        step_times_by_mode[mode] = steady["time_ms"].values

        mean_ms = steady["time_ms"].mean()
        std_ms = steady["time_ms"].std()
        p50_ms = np.percentile(steady["time_ms"], 50)
        p95_ms = np.percentile(steady["time_ms"], 95)
        mean_tok = steady["tok_s"].mean()

        stats_rows.append({
            "Backend": mode,
            "Mean_ms": round(mean_ms, 2),
            "Std_ms": round(std_ms, 2),
            "P50_ms": round(p50_ms, 2),
            "P95_ms": round(p95_ms, 2),
            "Tok_s": round(mean_tok, 1)
        })

        if not np.isnan(total_comm_ms) and len(df) > 0:
            comm_per_step = total_comm_ms / len(df)
            comp_per_step = max(mean_ms - comm_per_step, 0.0)
            frac_comm = (comm_per_step / mean_ms) * 100.0
            breakdown_rows.append({
                "Backend": mode,
                "Compute_ms": comp_per_step,
                "Comm_ms": comm_per_step,
                "Comm_pct": frac_comm
            })

    if stats_rows:
        df_st = pd.DataFrame(stats_rows)
        print("\n=== RIGOR ESTATISTICO POR PASSO (Media, Desvio, P50, P95) ===")
        print(df_st.to_string(index=False))
        df_st.to_csv(f"{LOG_DIR}/step_stats_{NGPUS}gpu.csv", index=False)

    # Grafico 5: Barra Empilhada (Computacao vs Comunicacao)
    if breakdown_rows:
        df_bk = pd.DataFrame(breakdown_rows)
        fig, ax = plt.subplots(figsize=(8.0, 4.8))
        x = np.arange(len(df_bk))
        ax.bar(x, df_bk["Compute_ms"], width=0.55, label="Computacao (Forward + Backward + AdamW)", color="#2b6cb0")
        ax.bar(x, df_bk["Comm_ms"], bottom=df_bk["Compute_ms"], width=0.55,
               label="Comunicacao (AllReduce)", color="#e53e3e")
        for i, row in df_bk.iterrows():
            total = row["Compute_ms"] + row["Comm_ms"]
            ax.text(i, total + 1.0, f"{row['Comm_pct']:.1f}% comm", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(df_bk["Backend"], rotation=12, ha="right")
        ax.set_ylabel("Tempo Medio por Iteracao (ms)")
        ax.set_title(f"Decomposicao do Passo: Computacao vs. Comunicacao ({NGPUS} GPUs)")
        ax.legend()
        plt.tight_layout()
        plt.savefig(f"{FIG_DIR}/fig5_breakdown_comp_vs_comm.png")
        plt.close()

    # Grafico 7: Boxplot de Estabilidade (Jitter)
    if step_times_by_mode:
        fig, ax = plt.subplots(figsize=(8.0, 4.6))
        labels = list(step_times_by_mode.keys())
        data = [step_times_by_mode[k] for k in labels]
        ax.boxplot(data, labels=labels, patch_artist=True,
                   boxprops=dict(facecolor="#90cdf4", color="#2b6cb0"),
                   medianprops=dict(color="#c53030", linewidth=2))
        ax.set_ylabel("Tempo por Iteracao (ms)")
        ax.set_title(f"Distribuicao e Estabilidade (Jitter) por Backend ({NGPUS} GPUs)")
        plt.xticks(rotation=12, ha="right")
        plt.tight_layout()
        plt.savefig(f"{FIG_DIR}/fig7_boxplot_estabilidade.png")
        plt.close()

    # 3. Grafico 6: Telemetria GPU (%) e Eficiencia Energetica (tokens/Joule)
    energy_rows = []
    fig_util, ax_util = plt.subplots(figsize=(8.5, 4.5))
    has_tel = False

    tok_map = {r["Backend"]: r["Tok_s"] for r in stats_rows}

    for mode in MODES:
        tel_path = f"{LOG_DIR}/telemetry_{NGPUS}gpu_{mode}.csv"
        if not os.path.exists(tel_path):
            continue
        df_t = pd.read_csv(tel_path)
        if df_t.empty:
            continue
        has_tel = True
        # Media da utilizacao entre as GPUs por instante
        by_t = df_t.groupby("elapsed_s").agg(
            util_mean=("gpu_util_pct", "mean"),
            power_sum=("power_w", "sum"),
            vram_max=("vram_used_mb", "max")
        ).reset_index()

        ax_util.plot(by_t["elapsed_s"], by_t["util_mean"], linewidth=1.6, label=mode)

        avg_power = by_t["power_sum"].mean()
        tok_s = tok_map.get(mode, np.nan)
        tok_per_joule = (tok_s / avg_power) if (avg_power > 0 and not np.isnan(tok_s)) else np.nan
        energy_rows.append({
            "Backend": mode,
            "Avg_GPU_Util_pct": round(by_t["util_mean"].mean(), 1),
            "Peak_VRAM_MB": round(by_t["vram_max"].max(), 1),
            "Total_Power_W": round(avg_power, 1),
            "Tokens_per_Joule": round(tok_per_joule, 2) if not np.isnan(tok_per_joule) else np.nan
        })

    if has_tel:
        ax_util.set_xlabel("Tempo de Execucao (s)")
        ax_util.set_ylabel("Utilizacao Media das GPUs (%)")
        ax_util.set_ylim(0, 105)
        ax_util.set_title(f"Perfil Temporal de Utilizacao da GPU ({NGPUS} GPUs)")
        ax_util.legend()
        plt.tight_layout()
        plt.savefig(f"{FIG_DIR}/fig6a_gpu_util_tempo.png")
        plt.close(fig_util)

        df_en = pd.DataFrame(energy_rows)
        print("\n=== TELEMETRIA DE HARDWARE E EFICIENCIA ENERGETICA ===")
        print(df_en.to_string(index=False))
        df_en.to_csv(f"{LOG_DIR}/telemetry_summary_{NGPUS}gpu.csv", index=False)

        if not df_en["Tokens_per_Joule"].isna().all():
            fig, ax = plt.subplots(figsize=(7.5, 4.5))
            ax.bar(df_en["Backend"], df_en["Tokens_per_Joule"], color="#2f855a", width=0.55)
            ax.set_ylabel("Eficiencia Energetica (tokens / Joule)")
            ax.set_title(f"Tokens Treinados por Joule Consumido ({NGPUS} GPUs)")
            plt.xticks(rotation=12, ha="right")
            plt.tight_layout()
            plt.savefig(f"{FIG_DIR}/fig6b_eficiencia_energetica.png")
            plt.close()
    else:
        plt.close(fig_util)

    print("\n[OK] Graficos avancados gerados em results/figures/.")


if __name__ == "__main__":
    main()