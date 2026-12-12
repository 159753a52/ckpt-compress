"""Mean and standard deviation over the three scoring repetitions behind Table 10 (98% deletion,
pretrained reference): ExCP rule, Inshrinkerator rule, one-shot DACP-H and progressive DACP-G
(16 x 16, kappa 1). Values in millinats from the small-model sweep records.

    python summarize_table10_std.py [--md out.md]
"""
import argparse
import glob
import json
import statistics as st
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "results"
ROWS = [("Pythia-160M / Alpaca", "small_sweep_pythia160m", "P160_R1"), ("GPT-2 124M / Alpaca", "small_sweep_gpt2", "G2_R1"),
        ("Pythia-410M / Alpaca", "small_sweep_pythia410m", "R1"), ("Qwen2.5-0.5B / Alpaca", "small_sweep_qwen05", "Q05_R1"),
        ("Pythia-1B / Alpaca", "small_sweep_pythia1b", "P1B_R1"), ("Pythia-410M / WikiText-2", "small_sweep_pythia410m_wikitext", "R1W"),
        ("GPT-2 124M / WikiText-2", "small_sweep_gpt2_wikitext", "G2W")]


def damages(pattern, tag, rate="0.98"):
    out = []
    for f in sorted(glob.glob(str(R / pattern))):
        r = json.loads(Path(f).read_text())
        e = r["evals"][tag].get(rate)
        if e:
            out.append(1000 * (e["val"] - r["uncompressed"]["val"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md")
    args = ap.parse_args()
    lines = ["| Model / dataset | ExCP | Inshr. | DACP-H (one-shot) | DACP-G (progressive) |", "|---|---|---|---|---|"]
    for name, d, reg in ROWS:
        cols = [damages(f"{d}/{reg}_seed*.json", t) for t in ("excp_style", "inshrinkerator_style", "dacp")]
        cols.append(damages(f"{d}/abl-best_{reg}_seed*.json", "iterative_ucb_K16_B16"))
        lines.append(f"| {name} | " + " | ".join(f"{st.mean(v):.1f} ± {st.stdev(v):.1f} (n={len(v)})" for v in cols) + " |")
    out = "\n".join(lines)
    print(out)
    if args.md:
        Path(args.md).write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
