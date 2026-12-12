"""Paired comparisons of the zero-shot accuracies of the Q1 complete checkpoints (Table 13).

All models answer the same 1024 examples per task, so differences are tested per example:
exact McNemar test per task, and a paired bootstrap (examples resampled within each task)
for the per-task difference and the equal-weight three-task average.

    python paired_downstream_test.py [--md out.md]
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2] / "results"
RUNS = {
    "Original": R / "v100_final_downstream_20261012" / "no_compression_{t}.json",
    "ExCP": R / "v100_p84_archive_20261019" / "downstream2" / "excp_style_{t}.json",
    "Inshrinkerator": R / "v100_p84_archive_20261019" / "downstream3_ins_gain" / "inshrinkerator_style_{t}.json",
    "DACP-G": R / "v100_p84_tiered_20261019" / "downstream" / "iterative_ucb_disjoint_{t}.json",
}
TASKS = {"hellaswag": "acc_norm", "arc_easy": "acc_norm", "piqa": "acc"}
PAIRS = [("ExCP", "Original"), ("Inshrinkerator", "Original"), ("DACP-G", "Original"), ("DACP-G", "ExCP"),
         ("DACP-G", "Inshrinkerator")]


def correct(run, task):
    r = json.loads(Path(str(RUNS[run]).format(t=task)).read_text())
    s = sorted(r["samples"], key=lambda x: x["doc_id"])
    return np.array([x["doc_id"] for x in s]), np.array([x[TASKS[task]] for x in s], dtype=float)


def mcnemar_exact(b, c):
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md")
    ap.add_argument("--boot", type=int, default=10000)
    args = ap.parse_args()
    data = {}
    for run in RUNS:
        for t in TASKS:
            ids, y = correct(run, t)
            data[run, t] = (ids, y)
    for t in TASKS:
        assert all((data[r, t][0] == data["Original", t][0]).all() for r in RUNS), t
    rng = np.random.default_rng(0)
    idx = {t: rng.integers(0, len(data["Original", t][1]), size=(args.boot, len(data["Original", t][1]))) for t in TASKS}
    lines = ["| A vs B | task | A (%) | B (%) | diff (pp) | 95% CI (pp) | A only / B only | McNemar p |",
             "|---|---|---|---|---|---|---|---|"]
    for a, b in PAIRS:
        avg_boot = np.zeros(args.boot)
        avg = 0.0
        for t in TASKS:
            ya, yb = data[a, t][1], data[b, t][1]
            d = ya - yb
            boot = d[idx[t]].mean(1)
            avg_boot += boot / len(TASKS)
            avg += d.mean() / len(TASKS)
            only_a, only_b = int(((ya == 1) & (yb == 0)).sum()), int(((ya == 0) & (yb == 1)).sum())
            lo, hi = np.percentile(boot, [2.5, 97.5])
            lines.append(f"| {a} vs {b} | {t} | {100 * ya.mean():.2f} | {100 * yb.mean():.2f} | {100 * d.mean():+.2f} | "
                         f"[{100 * lo:+.2f}, {100 * hi:+.2f}] | {only_a} / {only_b} | {mcnemar_exact(only_a, only_b):.3f} |")
        lo, hi = np.percentile(avg_boot, [2.5, 97.5])
        lines.append(f"| {a} vs {b} | **avg** | | | {100 * avg:+.2f} | [{100 * lo:+.2f}, {100 * hi:+.2f}] | | |")
    out = "\n".join(lines)
    print(out)
    if args.md:
        Path(args.md).write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
