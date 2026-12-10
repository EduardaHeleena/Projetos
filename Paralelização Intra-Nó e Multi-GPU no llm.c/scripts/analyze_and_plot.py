import os
import re
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 300
})

NGPUS = int(sys.argv[1]) if len(sys.argv) > 1 else 2
LOG_DIR = "results/logs"
FIG_DIR = "results/figures"
os.makedirs(FIG_DIR, exist_ok=True)


def parse_llmc_log(path):
    """Extrai step, loss, tempo por iteracao (ms) e tokens/s do log padrao do llm.c."""
    pattern = re.compile(
        r"step\s+(\d+)/\d+\s*\|\s*train loss\s+([\d\.]+).*?\|\s*([\d\.]+)\s*ms\s*\|\s*([\d\.]+)\s*tok/s"
    )
    rows = []
    if not os.path.exists(path):
        return pd.DataFrame()
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = pattern.search(line)
            if m:
                rows.append({
                    "step": int(m.group(1)),
                    "loss": float(m.group(2)),
                    "time_ms": float(m.group(3)),
                    "tok_s": float(m.group(4)),
                })
    return pd.DataFrame(rows)


def main():
    # ---------------------------------------------------------
    # 1. Analise do Microbenchmark (Latencia e Bus Bandwidth)
    # ---------------------------------------------------------
    micro_path = f"{LOG_DIR}/microbench_{NGPUS}gpu.csv"
    if os.path.exists(micro_path):
        df_m = pd.read_csv(micro_path)
        df_m["size_kb"] = df_m["bytes"] / 1024.0

        # Grafico 1: Latencia (log-log)
        fig, ax = plt.subplots(figsize=(8, 4.8))
        for backend, grp in df_m.groupby("backend"):
            grp = grp.sort_values("bytes")
            ax.plot(grp["size_kb"], grp["latency_us"], marker="o", linewidth=2, label=backend)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Tamanho do Tensor (KiB) — Escala Log")
        ax.set_ylabel("Latencia Media (us) — Escala Log")
        ax.set_title(f"Latencia de AllReduce nos Tensores do GPT-2 124M ({NGPUS} GPUs)")
        ax.legend()
        plt.tight_layout()
        plt.savefig(f"{FIG_DIR}/fig1_latencia_tensores.png")
        plt.close()

        # Grafico 2: Bus Bandwidth (GB/s)
        fig, ax = plt.subplots(figsize=(8, 4.8))
        for backend, grp in df_m.groupby("backend"):
            grp = grp.sort_values("bytes")
            ax.plot(grp["size_kb"], grp["busbw_gbs"], marker="s", linewidth=2, label=backend)
        ax.set_xscale("log")
        ax.set_xlabel("Tamanho do Tensor (KiB) — Escala Log")
        ax.set_ylabel("Bus Bandwidth (GB/s)")
        ax.set_title(f"Largura de Banda Efetiva (BusBW) por Tamanho de Tensor ({NGPUS} GPUs)")
        ax.legend()
        plt.tight_layout()
        plt.savefig(f"{FIG_DIR}/fig2_busbw_tensores.png")
        plt.close()
        print("[OK] Graficos do microbenchmark salvos.")

    # ---------------------------------------------------------
    # 2. Analise do Treino Fim-a-Fim + Validacao de Corretude
    # ---------------------------------------------------------
    df_1gpu = parse_llmc_log(f"{LOG_DIR}/train_1gpu_baseline.log")
    t_serial = df_1gpu["time_ms"].iloc[2:].mean() if len(df_1gpu) > 2 else np.nan
    tok_serial = df_1gpu["tok_s"].iloc[2:].mean() if len(df_1gpu) > 2 else np.nan

    modes = ["HOST_STAGED", "MPI_RMA", "MPI_RMA_PASSIVE", "NCCL", "HYBRID"]
    summary = []
    loss_curves = {}

    if not df_1gpu.empty:
        summary.append({
            "Config": "1 GPU (Serial)",
            "Time_ms": t_serial,
            "Tok_s": tok_serial,
            "Speedup": 1.0,
            "Efficiency_pct": 100.0
        })

    for mode in modes:
        df = parse_llmc_log(f"{LOG_DIR}/train_{NGPUS}gpu_{mode}.log")
        if df.empty:
            continue
        loss_curves[mode] = df[["step", "loss"]]
        # Ignora os 2 primeiros passos (warmup)
        steady = df.iloc[2:] if len(df) > 2 else df
        mean_t = steady["time_ms"].mean()
        mean_tok = steady["tok_s"].mean()
        speedup = (t_serial / mean_t) if not np.isnan(t_serial) else np.nan
        eff = (speedup / NGPUS) * 100.0 if not np.isnan(speedup) else np.nan
        summary.append({
            "Config": mode,
            "Time_ms": mean_t,
            "Tok_s": mean_tok,
            "Speedup": speedup,
            "Efficiency_pct": eff
        })

    if summary:
        df_sum = pd.DataFrame(summary)
        df_sum.to_csv(f"{LOG_DIR}/summary_table.csv", index=False)
        print("\n=== TABELA RESUMO PARA O ARTIGO ===")
        print(df_sum.to_string(index=False))

        # Grafico 3: Throughput (tokens/s) e Speedup
        fig, ax1 = plt.subplots(figsize=(8.5, 4.8))
        x = np.arange(len(df_sum))
        bars = ax1.bar(x, df_sum["Tok_s"], color="#2b6cb0", alpha=0.85, width=0.55)
        ax1.set_xticks(x)
        ax1.set_xticklabels(df_sum["Config"], rotation=15, ha="right")
        ax1.set_ylabel("Vazao de Treino (tokens/s)")
        ax1.set_title(f"Desempenho no Treinamento GPT-2 124M ({NGPUS} GPUs)")
        for bar, sp in zip(bars, df_sum["Speedup"]):
            h = bar.get_height()
            label = f"{h:.0f}\n({sp:.2f}x)" if not np.isnan(sp) else f"{h:.0f}"
            ax1.text(bar.get_x() + bar.get_width() / 2, h, label,
                     ha="center", va="bottom", fontsize=9)
        plt.tight_layout()
        plt.savefig(f"{FIG_DIR}/fig3_throughput_speedup.png")
        plt.close()

    # Grafico 4: Curva de Loss (Prova de Corretude)
    if loss_curves:
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        styles = ["-", "--", "-.", ":", "-"]
        for (mode, df_l), st in zip(loss_curves.items(), styles):
            ax.plot(df_l["step"], df_l["loss"], linestyle=st, linewidth=2, label=mode)
        ax.set_xlabel("Passo de Treinamento (Step)")
        ax.set_ylabel("Train Loss")
        ax.set_title("Validacao Numerica: Sobreposicao da Curva de Loss")
        ax.legend()
        plt.tight_layout()
        plt.savefig(f"{FIG_DIR}/fig4_corretude_loss.png")
        plt.close()

        # Calcula erro maximo em relacao ao NCCL
        if "NCCL" in loss_curves:
            ref = loss_curves["NCCL"].set_index("step")["loss"]
            print("\n=== VALIDACAO NUMERICA (Erro Max. vs NCCL) ===")
            for mode, df_l in loss_curves.items():
                cur = df_l.set_index("step")["loss"]
                diff = (cur - ref).abs().max()
                print(f"  {mode:16s} -> max |diff| = {diff:.6e}")

    print("[OK] Analise concluida. Graficos salvos em results/figures/.")


if __name__ == "__main__":
    main()