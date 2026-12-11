"""Progressive DACP on a sharded training job (FSDP2 full sharding or HSDP).

One launch does, in order (each phase optional):
  1. build the model on the meta device, shard it with FSDP2 and load each
     rank's own slices of the weights straight from safetensors;
  2. fine-tune ``--train-steps`` updates with AdamW, so the residual against the
     pretrained reference is a real one (or load ``--checkpoint``);
  3. for every rate and selection rule (DACP-G, DACP-H, ExCP, Inshrinkerator),
     select the deleted entries on the shards, restore, and measure held-out
     damage; DACP-H uses the FP32 forward-difference HVP;
  4. optionally resume training from the restored model (``--resume-steps``).

Every phase is timed; rank 0 writes one JSON with timings, collectives, peak
memory, DACP state bytes, damages and a digest of each deleted set.

Example (2 nodes x 8 GPUs):
  torchrun --nnodes 2 --nproc-per-node 8 --rdzv-backend c10d --rdzv-endpoint $MASTER:29500 \\
      experiments/scripts/run_dacp_dist.py --model /models/Qwen2.5-7B --tokens data/fineweb_qwen.bin \\
      --train-steps 1000 --rates 0.9,0.98 --methods dacp-g,excp,inshrinkerator --out results/q7b.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.lib.dacp_dist import Comm, DACPSelector, RoundStats, local  # noqa: E402


def log(*a):
    if not dist.is_initialized() or dist.get_rank() == 0:
        print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ data
class Tokens:
    """Contiguous windows from a uint32 token file; train, scoring and held-out ranges are disjoint."""

    def __init__(self, path, seq_len):
        self.a = np.memmap(path, dtype=np.uint32, mode="r")
        self.T = seq_len
        n = len(self.a) - seq_len - 1
        self.ranges = {"train": (0, int(n * 0.90)), "score": (int(n * 0.90), int(n * 0.95)),
                       "heldout": (int(n * 0.95), n)}

    def batch(self, split, step, rank, mb, seed=0):
        lo, hi = self.ranges[split]
        g = np.random.default_rng([seed, {"train": 1, "score": 2, "heldout": 3}[split], step])
        starts = g.integers(lo, hi, size=(dist.get_world_size() * mb,))[rank * mb:(rank + 1) * mb]
        x = np.stack([self.a[s:s + self.T + 1] for s in starts]).astype(np.int64)
        return torch.from_numpy(x).cuda(non_blocking=True)


# ------------------------------------------------------------------ model
def decoder_layers(model):
    n = model.config.num_hidden_layers
    for m in model.modules():
        if isinstance(m, torch.nn.ModuleList) and len(m) == n:
            return m
    raise RuntimeError("decoder layer list not found")


class SafeReader:
    def __init__(self, path):
        from safetensors import safe_open
        path = Path(path)
        idx = path / "model.safetensors.index.json"
        if idx.exists():
            wm = json.loads(idx.read_text())["weight_map"]
        else:
            wm = None
        self.files, self.map = {}, {}
        for f in sorted(path.glob("*.safetensors")):
            h = safe_open(str(f), framework="pt", device="cpu")
            self.files[f.name] = h
            for k in h.keys():
                self.map[k] = f.name
        if wm:
            self.map.update(wm)

    def has(self, name):
        return name in self.map

    def get(self, name, slices=None):
        h = self.files[self.map[name]]
        if slices is None:
            return h.get_tensor(name)
        return h.get_slice(name)[slices]


def resolve(reader, name, tie_to=None):
    if reader.has(name):
        return name
    for cand in (name.replace("model.", "", 1), "model." + name):
        if reader.has(cand):
            return cand
    if tie_to and reader.has(tie_to):
        return tie_to
    raise KeyError(name)


@torch.no_grad()
def load_local(model, path, tie_name=None):
    """Copy each rank's own block of every parameter from safetensors into the sharded model."""
    rd = SafeReader(path)
    for name, p in model.named_parameters():
        key = resolve(rd, name, tie_name if name.endswith("lm_head.weight") else None)
        lp = local(p)
        if hasattr(p, "device_mesh"):
            from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
            shape, off = compute_local_shape_and_global_offset(p.shape, p.device_mesh, p.placements)
            sl = tuple(slice(o, o + s) for o, s in zip(off, shape))
        else:
            sl = None
        lp.copy_(rd.get(key, sl).to(lp.dtype))
    return rd


@torch.no_grad()
def init_buffers(model):
    """Recreate non-persistent buffers lost on the meta device (rotary frequencies)."""
    for m in model.modules():
        if hasattr(m, "rope_init_fn") and hasattr(m, "inv_freq"):
            inv, scale = m.rope_init_fn(m.config, torch.device("cuda"))
            m.register_buffer("inv_freq", inv, persistent=False)
            m.original_inv_freq = inv
            m.attention_scaling = scale


def build(args):
    from transformers import AutoConfig, AutoModelForCausalLM
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    cfg = AutoConfig.from_pretrained(args.model)
    cfg.use_cache = False
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.float32, attn_implementation="sdpa")
    if args.act_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    world = dist.get_world_size()
    if args.shard == "hybrid":
        per_node = int(os.environ.get("LOCAL_WORLD_SIZE", torch.cuda.device_count()))
        mesh = init_device_mesh("cuda", (world // per_node, per_node), mesh_dim_names=("replicate", "shard"))
        count_group = mesh["shard"].get_group()
    else:
        mesh = init_device_mesh("cuda", (world,))
        count_group = None
    mp = MixedPrecisionPolicy(param_dtype={"bf16": torch.bfloat16, "fp32": torch.float32}[args.param_dtype],
                              reduce_dtype=torch.float32)
    for layer in decoder_layers(model):
        fully_shard(layer, mesh=mesh, mp_policy=mp)
    fully_shard(model, mesh=mesh, mp_policy=mp)
    model.to_empty(device="cuda")
    init_buffers(model)
    tie = None
    if getattr(cfg, "tie_word_embeddings", False):
        tie = next(n for n, _ in model.named_parameters() if "embed" in n and n.endswith("weight"))
    load_local(model, args.checkpoint or args.model, tie)
    return model, count_group, tie


def loss_fn(model):
    def f(ids):
        logits = model(input_ids=ids[:, :-1]).logits
        return F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1))
    return f


@torch.no_grad()
def heldout(model, data, args):
    model.eval()
    tot = torch.zeros(1, device="cuda", dtype=torch.float64)
    for i in range(args.eval_batches):
        tot += loss_fn(model)(data.batch("heldout", i, dist.get_rank(), args.micro_batch, seed=7)).double()
    dist.all_reduce(tot)
    model.train()
    return float(tot.item()) / (args.eval_batches * dist.get_world_size())


def train(model, data, steps, args, start=0, tag="train"):
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    model.train()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for s in range(steps):
        lr = args.lr * min(1.0, (s + 1) / max(1, args.warmup))
        for g in opt.param_groups:
            g["lr"] = lr
        loss = loss_fn(model)(data.batch("train", start + s, dist.get_rank(), args.micro_batch))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if (s + 1) % max(1, steps // 10) == 0:
            log(f"{tag} step {s + 1}/{steps} loss {loss.item():.4f}")
    torch.cuda.synchronize()
    sec = time.perf_counter() - t0
    tokens = steps * dist.get_world_size() * args.micro_batch * args.seq_len
    return opt, {"steps": steps, "seconds": sec, "tokens_per_second": tokens / max(sec, 1e-9),
                 "seconds_per_step": sec / max(steps, 1)}


def max_over_ranks(x):
    t = torch.tensor([float(x)], device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())


@torch.no_grad()
def grad_mean(sel, model, data, nb):
    acc = [torch.zeros_like(s.d) for s in sel.shards]
    for j in range(nb):
        with torch.enable_grad():
            model.zero_grad(set_to_none=True)
            loss_fn(model)(data.batch("score", 10_000 + j, dist.get_rank(), args_global.micro_batch)).backward()
        for a, g in zip(acc, sel._local_grads()):
            a.add_(g)
    model.zero_grad(set_to_none=True)
    return [a / nb for a in acc]


def run_method(sel, model, data, method, rate, args):
    for s in sel.shards:
        s.keep.fill_(True)
    sel.restore()
    sync = torch.cuda.synchronize
    sync()
    calls0, csec0 = sel.comm.calls, sel.comm.seconds
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    rounds = []
    if method in ("dacp-g", "dacp-h"):
        K, B = args.rounds, args.batches
        batches = [[data.batch("score", (k if not args.shared_batches else 0) * B + j, dist.get_rank(),
                               args.micro_batch) for j in range(B)] for k in range(K)]
        rounds = sel.run(loss_fn(model), batches, rate, args.kappa, "H" if method == "dacp-h" else "G",
                         args.eta, sync)
    else:
        target = int(math.floor(rate * sel.n_total))
        st = RoundStats(round=1, target_deleted=target)
        if method == "excp":
            scores = [s.d.abs() for s in sel.shards]
        else:  # inshrinkerator: |mean gradient * weight| on eight scoring batches
            gm = grad_mean(sel, model, data, 8)
            scores = [(g * (s.b.float() + s.d)).abs() for g, s in zip(gm, sel.shards)]
        sel.select(scores, target, st)
        sel.restore()
        rounds = [st]
    sync()
    sec = time.perf_counter() - t0
    peak = max_over_ranks(torch.cuda.max_memory_allocated())
    loss = heldout(model, data, args)
    fp = sel.fingerprint()
    return {"method": method, "rate": rate, "selection_seconds": sec, "heldout_loss": loss,
            "collectives": sel.comm.calls - calls0, "collective_seconds_rank0": sel.comm.seconds - csec0,
            "peak_memory_bytes": peak, "fingerprint": fp,
            "rounds": [r.__dict__ for r in rounds]}


def save_theta(model, out):
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
    from safetensors.torch import save_file
    sd = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if dist.get_rank() == 0:
        Path(out).mkdir(parents=True, exist_ok=True)
        save_file({k: v.contiguous() for k, v in sd.items()}, str(Path(out) / "model.safetensors"))
    dist.barrier()


@torch.no_grad()
def save_masks(sel, out):
    from torch.distributed.tensor import DTensor
    bits = []
    for s in sel.shards:
        k = s.keep
        if isinstance(s.param, DTensor):
            k = DTensor.from_local(k.to(torch.uint8), s.param.device_mesh, s.param.placements,
                                   shape=s.param.shape, stride=s.param.stride()).full_tensor()
        if dist.get_rank() == 0:
            bits.append(np.packbits(k.flatten().bool().cpu().numpy()))
    if dist.get_rank() == 0:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        np.save(out, np.concatenate(bits))


def main():
    global args_global
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HF directory of the pretrained model (also the reference b)")
    ap.add_argument("--checkpoint", help="HF directory of the checkpoint theta; default: fine-tune from --model")
    ap.add_argument("--tokens", required=True, help="uint32 token file (prepare_tokens.py)")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--micro-batch", type=int, default=1, help="sequences per rank per step")
    ap.add_argument("--train-steps", type=int, default=0)
    ap.add_argument("--resume-steps", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--rates", default="0.9")
    ap.add_argument("--methods", default="dacp-g,excp,inshrinkerator")
    ap.add_argument("--rounds", type=int, default=16)
    ap.add_argument("--batches", type=int, default=16, help="global steps per round")
    ap.add_argument("--shared-batches", action="store_true", help="rescore the same batches in every round")
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--eta", type=float, default=0.1)
    ap.add_argument("--eval-batches", type=int, default=16, help="held-out steps (each rank evaluates micro-batch sequences)")
    ap.add_argument("--shard", choices=("full", "hybrid"), default="full")
    ap.add_argument("--param-dtype", choices=("bf16", "fp32"), default="bf16")
    ap.add_argument("--ref-dtype", choices=("bf16", "fp32"), default="bf16")
    ap.add_argument("--act-ckpt", action="store_true")
    ap.add_argument("--drop-optimizer", action="store_true", help="free Adam states before selection")
    ap.add_argument("--deterministic", action="store_true", help="deterministic kernels (math SDPA, no atomics)")
    ap.add_argument("--save-theta", help="directory to save the trained checkpoint theta (safetensors)")
    ap.add_argument("--save-masks", help="directory for the gathered deleted sets (packed bits, first rate only)")
    ap.add_argument("--out", required=True)
    args = args_global = ap.parse_args()

    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
    dist.init_process_group("nccl")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    torch.manual_seed(0)
    t_start = time.perf_counter()
    model, count_group, tie = build(args)
    data = Tokens(args.tokens, args.seq_len)
    rec = {"args": vars(args), "world": dist.get_world_size(), "gpu": torch.cuda.get_device_name(),
           "torch": torch.__version__, "build_seconds": time.perf_counter() - t_start}
    log("built", rec["world"], "ranks;", rec["gpu"])

    opt = None
    if args.train_steps:
        opt, rec["train"] = train(model, data, args.train_steps, args)
    if args.save_theta:
        save_theta(model, args.save_theta)
    rec["loss_theta"] = heldout(model, data, args)
    if opt is not None and args.drop_optimizer:
        del opt
        opt = None
        torch.cuda.empty_cache()

    ref_reader = SafeReader(args.model)

    def ref_block(name, slices):
        key = resolve(ref_reader, name, tie if name.endswith("lm_head.weight") else None)
        return ref_reader.get(key, slices)

    t0 = time.perf_counter()
    sel = DACPSelector(model, ref_block, Comm(count_group=count_group),
                       ref_dtype={"bf16": torch.bfloat16, "fp32": torch.float32}[args.ref_dtype])
    rec["selector_init_seconds"] = time.perf_counter() - t0
    rec["eligible_entries"] = sel.n_total
    rec["dacp_state_bytes_per_rank"] = max_over_ranks(sel.state_bytes())
    log(f"eligible entries {sel.n_total:,}; theta loss {rec['loss_theta']:.4f}")

    rec["results"] = []
    for rate in [float(x) for x in args.rates.split(",")]:
        for method in args.methods.split(","):
            r = run_method(sel, model, data, method, rate, args)
            r["damage_millinats"] = 1000 * (r["heldout_loss"] - rec["loss_theta"])
            log(f"{method} @ {rate:.2%}: damage {r['damage_millinats']:.1f} mnat, "
                f"{r['selection_seconds']:.1f} s, {r['collectives']} collectives")
            if args.resume_steps:
                _, r["resume"] = train(model, data, args.resume_steps, args, start=10**6, tag=f"resume-{method}")
                r["resume"]["heldout_loss"] = heldout(model, data, args)  # next method restores theta = b + d
            if args.save_masks:
                save_masks(sel, Path(args.save_masks) / f"{method}_{rate:.4f}.npy")
            rec["results"].append(r)
            if dist.get_rank() == 0:
                Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                Path(args.out).write_text(json.dumps(rec, indent=1))
    for s in sel.shards:
        s.keep.fill_(True)
    sel.restore()
    rec["total_seconds"] = time.perf_counter() - t_start
    if dist.get_rank() == 0:
        Path(args.out).write_text(json.dumps(rec, indent=1))
    log("done", args.out)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
