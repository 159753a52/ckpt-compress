"""Complete Q1 checkpoints without deletion, as reference rows for the 84% archives.

Same checkpoint, validation batches and container as the Q1 archives (results/
v100_p84_archive_20261019): a torch.save payload with every parameter, buffer,
optimizer metadata and both Adam moments in BF16, compressed with zlib level 6.
Two encodings of the weights, neither deleting any entry:

  codes4   eligible residual matrices as 4-bit k-means codes (the codec of the ExCP
           and DACP-G rows, gain 1), other matrices as 8-bit codes, vectors lossless;
  bf16     every weight stored directly in BF16 (no reference needed).

    python run_a30_nodeletion_archive.py --checkpoint .../checkpoint_step_1000.pt \\
        --data-root .../data --out-dir results/q1_nodeletion
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

Q1_CHECKPOINT_SHA256 = "149023c9605d9997c9a4e4b7375f41dbb8293888737db1f485d399f0610f0338"
Q1_BASELINE_PPL = 5.391574307422667


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--keep-archives", action="store_true")
    args = ap.parse_args()
    os.environ.setdefault("DACP_DATA_ROOT", str(args.data_root))
    import torch
    from run_residual_sweep_small import REGIMES, load_regime
    from run_system_bytes_comparison import excp_dequant, excp_quant
    from experiments.lib.residual_runtime import evaluate_lm, sha256_file

    sha = sha256_file(args.checkpoint)
    if sha != Q1_CHECKPOINT_SHA256:
        raise RuntimeError(f"not the Q1 checkpoint: {sha}")
    REGIMES["R1"]["checkpoint"] = str(args.checkpoint.resolve())
    ctx = load_regime("R1", args.checkpoint.parent, args.data_root, "cuda:0")
    s = ctx["sweep"]
    base_ppl = ctx["uncompressed"]["ppl"]
    print("baseline validation ppl", base_ppl, "(Q1 record:", Q1_BASELINE_PPL, ")", flush=True)
    raw = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    current = raw["model_state_dict"]
    optimizer = raw["optimizer_state_dict"]
    model = s.model
    params = dict(model.named_parameters())
    names = list(params)
    from transformers import GPTNeoXForCausalLM
    pre = dict(GPTNeoXForCausalLM.from_pretrained(args.data_root / "models/pythia-410m", torch_dtype=torch.float32,
                                                  local_files_only=True).named_parameters())
    base = {n: pre[n].detach().float() for n in names}
    buffers = {n: x for n, x in current.items() if n not in params}
    metadata = {"param_groups": optimizer["param_groups"],
                "state": {i: {k: x for k, x in st.items() if k not in ("exp_avg", "exp_avg_sq")}
                          for i, st in optimizer["state"].items()}}
    eligible = set(s.names)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for codec in ("codes4", "bf16"):
        t0 = time.perf_counter()
        payload = {"model": {}, "exp_avg": {}, "exp_avg_sq": {}, "buffers": buffers, "optimizer_metadata": metadata,
                   "parameter_names": names, "step": raw["step"], "codec": f"nodeletion_{codec}_bf16mom"}
        for i, n in enumerate(names):
            if codec == "bf16":
                payload["model"][n] = {"raw": current[n].to(torch.bfloat16)}
            else:
                residual = (current[n].float() - base[n]).to("cuda:0")
                if residual.ndim < 2:
                    payload["model"][n] = {"raw": residual.cpu()}
                else:
                    payload["model"][n] = excp_quant(residual, 42 * 100003 + 3 * i, 4 if n in eligible else 8)
            for key in ("exp_avg", "exp_avg_sq"):
                payload[key][n] = {"raw": optimizer["state"][i][key].to(torch.bfloat16)}
        stream = io.BytesIO()
        torch.save(payload, stream)
        serialized = stream.tell()
        encoded = zlib.compress(stream.getvalue(), 6)
        del stream
        archive = args.out_dir / f"nodeletion_{codec}.zlib"
        archive.write_bytes(encoded)
        nbytes = len(encoded)
        del encoded, payload
        encode_s = time.perf_counter() - t0
        decoded = torch.load(io.BytesIO(zlib.decompress(archive.read_bytes())), map_location="cpu", weights_only=True)
        with torch.no_grad():
            for n in names:
                x = excp_dequant(decoded["model"][n], params[n].shape, "cuda:0").float()
                params[n].copy_(x if codec == "bf16" else base[n].to("cuda:0") + x)
        val = evaluate_lm(model, ctx["eval_batches"], "cuda:0")
        rec = {"codec": codec, "archive_bytes": nbytes, "archive_gib": nbytes / 2**30, "serialized_bytes": serialized,
               "original_checkpoint_bytes": args.checkpoint.stat().st_size,
               "byte_compression": args.checkpoint.stat().st_size / nbytes, "encode_seconds": encode_s,
               "validation": val, "baseline_validation": ctx["uncompressed"],
               "validation_ppl_change_percent": 100 * (val["perplexity"] / base_ppl - 1),
               "checkpoint_sha256": sha, "eval_batches": len(ctx["eval_batches"])}
        records.append(rec)
        print(json.dumps({k: rec[k] for k in ("codec", "archive_gib", "byte_compression",
                                              "validation_ppl_change_percent")}), flush=True)
        with torch.no_grad():
            for n in names:
                params[n].copy_(current[n].float().to("cuda:0"))
        if not args.keep_archives:
            archive.unlink()
    (args.out_dir / "nodeletion.json").write_text(json.dumps(records, indent=1))


if __name__ == "__main__":
    main()
