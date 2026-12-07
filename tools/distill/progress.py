"""Live progress for gen_distill_ds*.py. Run: python tools/distill/progress.py [--dir data/distill_v2]"""
import argparse, json, os, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--dir", type=Path, default=Path(__file__).resolve().parents[2] / "data" / "distill")
args = ap.parse_args()
D = args.dir
PRICE = {"cached": 0.003, "in": 0.15, "out": 0.60}  # USD per 1M tokens (unverified list price)


def bar(x, n, w=30):
    f = int(w * min(x / n, 1)) if n else 0
    return "█" * f + "░" * (w - f)


def running():
    return os.popen("pgrep -f gen_distill_ds").read().split()


while True:
    lines = [time.strftime("%H:%M:%S") + f"   running processes: {len(running())}", ""]
    total_cost = 0
    for t in ("sorting", "mapreader"):
        p = D / f"{t}_ds_stats.json"
        if not p.exists():
            lines.append(f"{t:10s} (not started)"); continue
        s = json.loads(p.read_text())
        q, n, el, c, u = s["qualified_total"], s["target"], s["elapsed_s"], s["status_counts"], s["usage"]
        att = s["this_run_attempts"] - c.get("duplicate", 0)
        rate = c.get("ok", 0) / el * 3600 if el else 0
        eta = (n - q) / rate * 60 if rate else float("nan")
        cost = ((u["in"] - u["cached"]) * PRICE["in"] + u["cached"] * PRICE["cached"] + u["out"] * PRICE["out"]) / 1e6
        total_cost += cost
        lines += [
            f"{t:10s} {bar(q, n)} {q:4d}/{n}  ({q / n:5.1%})",
            f"           pass rate {c.get('ok', 0)}/{att} | {rate:.0f} qualified/h | ETA {eta:.0f} min | "
            f"elapsed {el // 60} min",
            f"           status {c} | HTTP errors {u['http_errors']} | cost this run ≈ ${cost:.2f}",
            "",
        ]
    lines.append(f"total cost this run ≈ ${total_cost:.2f} (≈ ¥{total_cost * 7.2:.0f}, list price, peak hours ×2)")
    print("\033[2J\033[H" + "\n".join(lines), flush=True)
    time.sleep(5)
