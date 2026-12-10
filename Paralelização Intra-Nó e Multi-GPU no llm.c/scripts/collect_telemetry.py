import csv
import signal
import subprocess
import sys
import time

running = True

def handle_signal(signum, frame):
    global running
    running = False

signal.signal(signal.SIGINT, handle_signal)
signal.signal(signal.SIGTERM, handle_signal)

def main():
    if len(sys.argv) < 3:
        print("Uso: python3 scripts/collect_telemetry.py <nome_backend> <csv_saida> [intervalo_s]")
        sys.exit(1)

    backend = sys.argv[1]
    out_csv = sys.argv[2]
    interval = float(sys.argv[3]) if len(sys.argv) > 3 else 0.2

    query = "index,utilization.gpu,utilization.memory,memory.used,power.draw"
    cmd = [
        "nvidia-smi",
        f"--query-gpu={query}",
        "--format=csv,noheader,nounits"
    ]

    t_start = time.perf_counter()
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "backend", "elapsed_s", "gpu_id",
            "gpu_util_pct", "mem_util_pct", "vram_used_mb", "power_w"
        ])
        while running:
            t_now = time.perf_counter() - t_start
            try:
                out = subprocess.check_output(cmd, text=True).strip()
                for line in out.splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) == 5:
                        writer.writerow([backend, f"{t_now:.3f}"] + parts)
                f.flush()
            except Exception:
                pass
            time.sleep(interval)

if __name__ == "__main__":
    main()