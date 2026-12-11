#!/usr/bin/env python3
"""
Summarise experiment CSVs from ar_platformer.py into a results table for the paper.

Usage:
  python analyze.py bg_a1.csv bg_a03.csv edge_a1.csv edge_a03.csv
Prints a Markdown table and saves results.csv.

Metrics:
  detect_ms   mean platform-extraction time per frame
  fps         1000 / mean total frame time
  flicker     mean fraction of mask pixels that change between consecutive frames
              (on a static scene this should be ~0; lower = more stable)
  ground_jit  std-dev of the player's feet y (px) while standing still on a platform
              -> how much the character "shakes" because platforms jitter
"""
import csv
import statistics as st
import sys


def summarise(path):
    rows = list(csv.DictReader(open(path)))
    rows = rows[5:]  # skip warm-up frames
    det = [float(r["detect_ms"]) for r in rows]
    tot = [float(r["total_ms"]) for r in rows]
    flk = [float(r["flicker"]) for r in rows]
    # jitter: consecutive on-ground frames, measure frame-to-frame |dy|
    dys = []
    for a, b in zip(rows, rows[1:]):
        if a["on_ground"] == "1" and b["on_ground"] == "1":
            dys.append(abs(float(b["player_y"]) - float(a["player_y"])))
    return {
        "run": path,
        "method": rows[0]["method"],
        "alpha": rows[0]["alpha"],
        "detect_ms": st.mean(det),
        "fps": 1000 / st.mean(tot),
        "flicker_%": 100 * st.mean(flk),
        "ground_jitter_px": st.mean(dys) if dys else float("nan"),
    }


def main():
    res = [summarise(p) for p in sys.argv[1:]]
    keys = list(res[0].keys())
    print("| " + " | ".join(keys) + " |")
    print("|" + "---|" * len(keys))
    for r in res:
        print("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v)
                                for v in r.values()) + " |")
    with open("results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(res)


if __name__ == "__main__":
    main()
