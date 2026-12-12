"""Convert a training checkpoint (.pt with model_state_dict and optimizer_state_dict) into a
Hugging Face directory for run_dacp_dist.py: config and tokenizer files copied from the
pretrained model, weights as model.safetensors, and vbar.json with the mean Adam second moment
of every parameter (the per-tensor statistic of the official ExCP rule).

    python convert_pt_checkpoint.py --pt ckpt/checkpoint_step_1000.pt --model models/pythia-410m --out ckpt/p410m
"""
import argparse
import json
import shutil
from pathlib import Path

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt", required=True)
    ap.add_argument("--model", required=True, help="pretrained HF directory (config, tokenizer, parameter order)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from safetensors.torch import save_file
    from transformers import AutoConfig, AutoModelForCausalLM
    ck = torch.load(args.pt, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"]
    cfg = AutoConfig.from_pretrained(args.model)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg)
    names = [n for n, _ in model.named_parameters()]  # optimizer order (tied weights once)
    shapes = {n: tuple(p.shape) for n, p in model.named_parameters()}
    st = ck["optimizer_state_dict"]["state"]
    assert len(st) == len(names), (len(st), len(names))
    vbar = {}
    for i, n in enumerate(names):
        v = st[i]["exp_avg_sq"]
        assert tuple(v.shape) == shapes[n], (n, v.shape, shapes[n])
        vbar[n] = float(v.double().mean())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    keep = {k: v.contiguous() for k, v in sd.items() if k in shapes}
    missing = [n for n in names if n not in keep]
    assert not missing, missing
    save_file(keep, str(out / "model.safetensors"))
    for f in Path(args.model).iterdir():
        if f.suffix in (".json", ".txt", ".model") and f.name not in ("model.safetensors.index.json",):
            shutil.copy(f, out / f.name)
    (out / "vbar.json").write_text(json.dumps(vbar))
    (out / "source.json").write_text(json.dumps({"pt": str(args.pt), "step": ck.get("step"),
                                                  "train_loss": ck.get("loss")}))
    print("wrote", out, len(keep), "tensors; step", ck.get("step"))


if __name__ == "__main__":
    main()
