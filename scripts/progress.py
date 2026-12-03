"""Live progress of a Mac Paper 1 run. Usage: python scripts/progress.py [run_name] [n_questions]"""
import json
import os
import sys
import time

run = sys.argv[1] if len(sys.argv) > 1 else "mac_p1"
nq = int(sys.argv[2]) if len(sys.argv) > 2 else 200
path = f"results/{run}/responses.jsonl"
levels = 4
total = nq * (1 + 2 * levels) + nq * levels  # phase 1 (B + C + G_all recite) + phase 2 (G_all answers)


def bar(frac, width=40):
    k = int(round(frac * width))
    return "█" * k + "░" * (width - k)


def fmt(sec):
    h, m = divmod(int(sec) // 60, 60)
    return f"{h}h {m:02d}m"


while True:
    rows = [json.loads(l) for l in open(path) if l.strip()] if os.path.exists(path) else []
    done_q = {r["qid"] for r in rows if r["condition"] == "G_all" and r["level"] == 8000 and r["step"] == "recite"}
    answers = sum(r["condition"] == "G_all" and r["step"] == "answer" for r in rows)
    frac = len(rows) / total
    elapsed = time.time() - os.path.getctime(f"results/{run}/manifest.json") if rows else 0
    eta = elapsed / frac * (1 - frac) if frac > 0.02 else None
    print("\033[2J\033[H", end="")
    print(f"Paper 1 run on the Mac  ({run})\n")
    print(f"  Questions (all 4 lengths) {bar(len(done_q) / nq)} {len(done_q):3d}/{nq}")
    print(f"  G_all answers (phase 2)   {bar(answers / (nq * levels))} {answers:3d}/{nq * levels}")
    print(f"  Overall                   {bar(frac)} {100 * frac:5.1f}%\n")
    print(f"  Elapsed {fmt(elapsed)}" + (f"   ·   about {fmt(eta)} left" if eta else ""))
    if len(rows) >= total:
        print("\n  Done.")
        break
    time.sleep(15)
