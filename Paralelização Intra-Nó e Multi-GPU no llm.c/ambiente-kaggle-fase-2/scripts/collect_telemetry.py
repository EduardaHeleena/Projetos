import csv, signal, subprocess, sys, time

running = True
def handle_sig(s, f):
    global running
    running = False

signal.signal(signal.SIGINT, handle_sig)
signal.signal(signal.SIGTERM, handle_sig)

backend, out_csv = sys.argv[1], sys.argv[2]
interval = float(sys.argv[3]) if len(sys.argv) > 3 else 0.2
cmd = ["nvidia-smi", "--query-gpu=index,utilization.gpu,utilization.memory,memory.used,power.draw",
       "--format=csv,noheader,nounits"]

t0 = time.perf_counter()
with open(out_csv, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["backend", "elapsed_s", "gpu_id", "gpu_util_pct", "mem_util_pct", "vram_used_mb", "power_w"])
    while running:
        t_now = time.perf_counter() - t0
        try:
            out = subprocess.check_output(cmd, text=True).strip()
            for line in out.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) == 5:
                    w.writerow([backend, f"{t_now:.3f}"] + parts)
            f.flush()
        except Exception:
            pass
        time.sleep(interval)
