"""Summarize run_dacp_dist.py sweeps over scoring repetitions (results/<study>/<config>_rep<r>.json).

Damage is the held-out loss increase in millinats; dPPL is the perplexity increase in percent.
DACP-G_rho rows list each rho; 'G_rho (calib)' picks, per configuration and rate, the rho with
the lowest mean calibration loss (training-side batches), never the held-out loss.

    python summarize_a30_sweeps.py results/q2 [results/q2_layer ...] [--md out.md]
"""
import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path


def load(roots):
    """Records per configuration; files of one configuration and repetition in several roots
    (e.g. a later pass with more rules on the same checkpoint) are merged."""
    merged = {}
    for root in roots:
        for f in sorted(Path(root).glob("*_rep*.json")):
            cfg, rep = re.match(r"(.+)_rep(\d+)\.json", f.name).groups()
            rec = json.loads(f.read_text())
            key = (cfg, int(rep))
            if key in merged:  # a rule already in an earlier root for this checkpoint is not repeated
                seen = {(r["method"], r["rate"]) for r in merged[key]["results"]}
                merged[key]["results"] += [r for r in rec.get("results", []) if (r["method"], r["rate"]) not in seen]
            else:
                merged[key] = rec
    runs = defaultdict(list)
    for (cfg, rep), rec in sorted(merged.items()):
        runs[cfg].append((rep, rec))
    return runs


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def sd(xs):
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--md")
    args = ap.parse_args()
    lines = []
    for cfg, reps in load(args.roots).items():
        theta = reps[0][1]["loss_theta"]
        cell = defaultdict(lambda: defaultdict(list))  # method -> rate -> [(damage, calib, extra)]
        for rep, rec in reps:
            for r in rec.get("results", []):
                cell[r["method"]][r["rate"]].append((r["damage_millinats"], r.get("calib_loss"), r))
        rates = sorted({rt for m in cell.values() for rt in m})
        lines.append(f"\n## {cfg}  (loss_theta {theta:.4f}, reps {sorted(rep for rep, _ in reps)})\n")
        lines.append("| method | " + " | ".join(f"{100 * r:g}%" for r in rates) + " |")
        lines.append("|---|" + "---|" * len(rates))
        # candidates for rho: the magnitude-term variants and DACP-G itself (rho = 0) at the same K x B and kappa
        rho_methods = [m for m in cell if m.startswith("dacp-g-rho")]
        if rho_methods:
            base = "dacp-g:" + ":".join(rho_methods[0].split(":")[1:-1])
            if base in cell:
                rho_methods = [base] + rho_methods
        for m in cell:
            row = []
            for rt in rates:
                v = [x[0] for x in cell[m].get(rt, [])]
                row.append(f"{mean(v):.1f} ± {sd(v):.1f} (n={len(v)})" if v else "")
            lines.append(f"| {m} | " + " | ".join(row) + " |")
        if rho_methods:
            row = []
            for rt in rates:
                best = min(rho_methods, key=lambda m: mean([x[1] for x in cell[m].get(rt, [])]) if cell[m].get(rt) else 1e9)
                v = [x[0] for x in cell[best].get(rt, [])]
                tag = best.split(":")[-1] if best.startswith("dacp-g-rho") else "r0"
                row.append(f"{mean(v):.1f} [{tag}]" if v else "")
            lines.append("| G_rho (calib) | " + " | ".join(row) + " |")
        ex = cell.get("excp-official")
        if ex:
            info = []
            for rt in rates:
                if ex.get(rt):
                    r = ex[rt][0][2]
                    info.append(f"{100 * rt:g}%: alpha={r.get('alpha')}, uncapped={r.get('uncapped')}")
            r0 = next(iter(ex.values()))[0][2]
            lines.append(f"\nofficial ExCP: native rate at alpha={r0.get('native_alpha')}: {100 * r0.get('native_rate', 0):.1f}%, "
                         f"reach of the 2.5x median cap: {100 * r0.get('capped_reach', 0):.1f}%; " + "; ".join(info))
    out = "\n".join(lines)
    print(out)
    if args.md:
        Path(args.md).write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
