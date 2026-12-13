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
from experiments.lib.dacp_dist import Comm, DACPSelector, RoundStats, local, no_dropout  # noqa: E402


REPLICA_GROUP = None


def log(*a):
    if not dist.is_initialized() or dist.get_rank() == 0:
        print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ data
class Tokens:
    """Contiguous windows from a uint32 token file; train, scoring and held-out ranges are disjoint.

    With a separate held-out file (e.g. a validation split), training and scoring windows come
    from the first 90% and the last 10% of the main file, and held-out windows tile the held-out
    file without overlap."""

    def __init__(self, path, seq_len, heldout_path=None):
        self.a = np.memmap(path, dtype=np.uint32, mode="r")
        self.T = seq_len
        n = len(self.a) - seq_len - 1
        self.h = None
        if heldout_path:
            self.h = np.memmap(heldout_path, dtype=np.uint32, mode="r")
            self.ranges = {"train": (0, int(n * 0.90)), "score": (int(n * 0.90), n)}
        else:
            self.ranges = {"train": (0, int(n * 0.90)), "score": (int(n * 0.90), int(n * 0.95)),
                           "heldout": (int(n * 0.95), n)}

    def heldout_batches(self, mb):
        """Number of held-out steps that tile the held-out file (each rank reads mb windows per step)."""
        return ((len(self.h) - 1) // self.T) // (dist.get_world_size() * mb)

    def batch(self, split, step, rank, mb, seed=0, group_world=None):
        world = dist.get_world_size() if group_world is None else group_world
        if split == "heldout" and self.h is not None:
            first = (step * world + rank) * mb
            x = np.stack([self.h[w * self.T:(w + 1) * self.T + 1] for w in range(first, first + mb)])
            return torch.from_numpy(x.astype(np.int64)).cuda(non_blocking=True)
        lo, hi = self.ranges[split]
        g = np.random.default_rng([seed, {"train": 1, "score": 2, "heldout": 3}[split], step])
        starts = g.integers(lo, hi, size=(world * mb,))[rank * mb:(rank + 1) * mb]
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
    for cand in (name.replace("model.", "", 1), "model." + name, name.replace("transformer.", "", 1)):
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
    """Recreate non-persistent buffers lost on the meta device (rotary frequencies, GPT-2 causal mask)."""
    for m in model.modules():
        if type(m).__name__ == "GPT2Attention":
            n = m.config.max_position_embeddings
            m.register_buffer("bias", torch.tril(torch.ones((n, n), dtype=torch.bool, device="cuda")).view(1, 1, n, n),
                              persistent=False)
            m.register_buffer("masked_bias", torch.tensor(-1e4, device="cuda"), persistent=False)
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
        # FSDP within the model group (one node); replicas are synchronized by hand so that
        # scoring steps keep per-replica attributions (Algorithm 2 of the paper)
        per_group = args.model_group or int(os.environ.get("LOCAL_WORLD_SIZE", torch.cuda.device_count()))
        mesh2 = init_device_mesh("cuda", (world // per_group, per_group), mesh_dim_names=("replicate", "shard"))
        mesh = mesh2["shard"]
        count_group, replica_group = mesh.get_group(), mesh2["replicate"].get_group()
    else:
        mesh = init_device_mesh("cuda", (world,))
        count_group = replica_group = None
    # "bf16": FSDP casts the gathered parameters (training, scoring and evaluation in BF16);
    # "bf16-autocast": FP32 parameters, training under BF16 autocast, scoring and evaluation in FP32
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16 if args.param_dtype == "bf16" else torch.float32,
                              reduce_dtype=torch.float32)
    for layer in decoder_layers(model):
        fully_shard(layer, mesh=mesh, mp_policy=mp)
    fully_shard(model, mesh=mesh, mp_policy=mp)
    model.to_empty(device="cuda")
    init_buffers(model)
    tie = None
    if getattr(cfg, "tie_word_embeddings", False):
        tie = next(n for n, _ in model.named_parameters()
                   if ("embed" in n or n.endswith("wte.weight")) and n.endswith("weight"))
    load_local(model, args.checkpoint or args.model, tie)
    return model, count_group, replica_group, tie


def sync_replicas(model, replica_group):
    """Average gradient shards over replicas (the HSDP all-reduce, done by hand)."""
    if replica_group is None:
        return
    gs = [local(p.grad) for p in model.parameters() if p.grad is not None]
    flat = torch.cat([g.flatten() for g in gs])
    dist.all_reduce(flat, op=dist.ReduceOp.AVG, group=replica_group)
    o = 0
    for g in gs:
        g.copy_(flat[o:o + g.numel()].view_as(g))
        o += g.numel()


def loss_fn(model):
    def f(ids):
        logits = model(input_ids=ids[:, :-1]).logits
        return F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1))
    return f


def train_autocast():
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=args_global.param_dtype == "bf16-autocast")


def scoring_loss(model, method):
    """Loss of the scoring passes. Under bf16-autocast, DACP-H scores in FP32 (its finite-difference
    HVP needs FP32 products); the first-order scores follow --score-dtype."""
    f = loss_fn(model)
    bf16 = args_global.param_dtype == "bf16-autocast" and method != "dacp-h" and args_global.score_dtype == "auto"

    def g(ids):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            return f(ids)
    return g


def scoring_kernels(method="dacp-h"):
    """Attention kernel for scoring passes (forward and backward). In 'auto' mode, only DACP-H
    uses SDPBackend.MATH (clean FP32 curvature); first-order rules use the fast default SDPA."""
    import contextlib
    use_math = args_global.score_attn == "math" or (args_global.score_attn == "auto" and method == "dacp-h")
    if not use_math:
        return contextlib.nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel
    return sdpa_kernel(SDPBackend.MATH)


def eval_autocast(args):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=getattr(args, "eval_dtype", "fp32") == "bf16")


@torch.no_grad()
def heldout(model, data, args):
    model.eval()
    tot = torch.zeros(1, device="cuda", dtype=torch.float64)
    nb = args.eval_batches or data.heldout_batches(args.micro_batch)
    with eval_autocast(args):
        for i in range(nb):
            tot += loss_fn(model)(data.batch("heldout", i, dist.get_rank(), args.micro_batch, seed=7)).double()
    dist.all_reduce(tot)
    model.train()
    reshard_all(model)
    return float(tot.item()) / (nb * dist.get_world_size())


@torch.no_grad()
def calib_loss(model, data, args):
    """Loss on calibration batches drawn from the training-side scoring range (never the held-out
    data), for choosing settings such as rho."""
    model.eval()
    tot = torch.zeros(1, device="cuda", dtype=torch.float64)
    with eval_autocast(args):
        for i in range(args.calib_batches):
            tot += loss_fn(model)(data.batch("score", 900_000 + i, dist.get_rank(), args.micro_batch, seed=11)).double()
    dist.all_reduce(tot)
    model.train()
    reshard_all(model)
    return float(tot.item()) / (args.calib_batches * dist.get_world_size())


def reshard_all(model):
    """FSDP2 keeps the root module unsharded after a forward without backward; while it is, the
    module's parameters are plain unsharded tensors, so an optimizer built then (or copies into
    the shards) would miss them. Reshard so that parameters are always the sharded DTensors."""
    from torch.distributed.fsdp import FSDPModule
    for m in model.modules():
        if isinstance(m, FSDPModule):
            m.reshard()
    from torch.distributed.tensor import DTensor
    assert all(isinstance(p, DTensor) for p in model.parameters()), "unsharded parameters remain"


def make_opt(model, args):
    reshard_all(model)
    return torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)


def scheduled_lr(step, total_steps, args):
    if step < args.warmup:
        return args.lr * (step + 1) / max(1, args.warmup)
    if args.lr_schedule == "cosine":
        prog = (step + 1 - args.warmup) / max(1, total_steps - args.warmup)
        c = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))
        return args.lr * (args.min_lr_ratio + (1.0 - args.min_lr_ratio) * c)
    return args.lr


def train(model, data, steps, args, start=0, tag="train", opt=None, hook=None, total_steps=None):
    """Steps start..start+steps-1 of one schedule (linear warmup, then constant or cosine LR).

    hook(step) runs after each update and returns the seconds to exclude from the timing."""
    opt = opt or make_opt(model, args)
    horizon = total_steps or args.total_steps or (start + steps)
    model.train()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    excluded = 0.0
    losses = []
    for s in range(start, start + steps):
        lr = scheduled_lr(s, horizon, args)
        for g in opt.param_groups:
            g["lr"] = lr
        with train_autocast():
            loss = loss_fn(model)(data.batch("train", s + args.data_offset, dist.get_rank(), args.micro_batch))
        loss.backward()
        sync_replicas(model, REPLICA_GROUP)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if (s + 1) % args.log_every == 0:
            lv = loss.detach().clone()
            dist.all_reduce(lv, op=dist.ReduceOp.AVG)
            losses.append((s + 1, float(lv)))
            log(f"{tag} step {s + 1} loss {losses[-1][1]:.4f}")
        if hook is not None:
            excluded += hook(s + 1) or 0.0
    torch.cuda.synchronize()
    sec = time.perf_counter() - t0 - excluded
    tokens = steps * dist.get_world_size() * args.micro_batch * args.seq_len
    return opt, {"steps": steps, "seconds": sec, "tokens_per_second": tokens / max(sec, 1e-9),
                 "seconds_per_step": sec / max(steps, 1), "train_loss": losses}


def max_over_ranks(x):
    t = torch.tensor([float(x)], device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())


def _score_batch_coords(sel):
    """(group_rank, group_world, replica_id, n_replicas) so HSDP replicas draw disjoint, parity-aligned
    model-group batches identical to 1-replica FSDP or single-GPU runs."""
    if sel.comm.replica_group is None:
        return dist.get_rank(), dist.get_world_size(), 0, 1
    return (dist.get_rank(sel.comm.count_group), dist.get_world_size(sel.comm.count_group),
            dist.get_rank(sel.comm.replica_group), dist.get_world_size(sel.comm.replica_group))


@torch.no_grad()
def grad_mean(sel, model, data, nb, offset=0, lf=None):
    g_rank, g_world, r_id, n_rep = _score_batch_coords(sel)
    nb_local = max(1, nb // n_rep)
    acc = [torch.zeros_like(s.d) for s in sel.shards]
    with no_dropout(model):
        for j in range(nb_local):
            with torch.enable_grad():
                model.zero_grad(set_to_none=True)
                step = offset + 10_000 + j * n_rep + r_id
                (lf or loss_fn(model))(data.batch("score", step, g_rank,
                                                  args_global.micro_batch, group_world=g_world)).backward()
            for a, s in zip(acc, sel.shards):
                if s.param.grad is not None:
                    a.add_(local(s.param.grad).detach().float())
                    s.param.grad = None
    model.zero_grad(set_to_none=True)
    r = sel.comm.replica_sum(acc)
    return [a / (nb_local * r) for a in acc]


def parse_method(spec, args):
    """'name[:KxB[s]][:k<kappa>][:r<rho>][:e<eta>][:plan|:mf|:pool[<beta>[m]]]'; suffix 's' rescores
    the same B batches in every round, k/r/e override --kappa/--rho/--eta, and plan/mf/pool select
    DACP-H's HVP direction."""
    name, *opts = spec.split(":")
    cfg = {"K": args.rounds, "B": args.batches, "shared": args.shared_batches, "kappa": args.kappa, "rho": args.rho,
           "eta": args.eta, "h_dir": "survivors"}
    for o in opts:
        if o in ("plan", "mf") or o.startswith("pool"):
            cfg["h_dir"] = o
        elif o[0] == "k":
            cfg["kappa"] = float(o[1:])
        elif o[0] == "r":
            cfg["rho"] = float(o[1:])
        elif o[0] == "e":
            cfg["eta"] = float(o[1:])
        else:
            cfg["shared"] = o.endswith("s")
            cfg["K"], cfg["B"] = (int(x) for x in o.rstrip("s").split("x"))
    return name, cfg


@torch.no_grad()
def adam_vbar(model, opt, count_group=None):
    """Mean Adam second moment of every eligible parameter (the per-tensor statistic of ExCP)."""
    from experiments.lib.dacp_dist import default_eligible
    if count_group is not None and hasattr(count_group, "comm"):
        count_group = count_group.comm.count_group
    names, sums, nums = [], [], []
    for n, p in model.named_parameters():
        if not default_eligible(n, p):
            continue
        v = opt.state.get(p, {}).get("exp_avg_sq")
        names.append(n)
        sums.append(float(local(v).double().sum()) if v is not None else 0.0)
        nums.append(p.numel())
    t = torch.tensor(sums, dtype=torch.float64, device="cuda")
    dist.all_reduce(t, group=count_group)
    return {n: float(x) / k for n, x, k in zip(names, t.tolist(), nums)}


def _comm_snap(comm):
    return (comm.calls, comm.seconds, comm.scalar_bytes,
            comm.replica_calls, comm.replica_seconds, comm.replica_bytes)


def _comm_diff(before, after):
    return {
        "collectives": after[0] - before[0],
        "collective_seconds_rank0": after[1] - before[1],
        "scalar_bytes_per_rank": after[2] - before[2],
        "replica_collectives": after[3] - before[3],
        "replica_seconds_rank0": after[4] - before[4],
        "replica_bytes_per_rank": after[5] - before[5],
    }


def _build_scoring_batches(sel, data, K, B, shared, offset, micro_batch):
    g_rank, g_world, r_id, n_rep = _score_batch_coords(sel)
    return [[data.batch("score", offset + (k if not shared else 0) * (B * n_rep) + j * n_rep + r_id,
                        g_rank, micro_batch, group_world=g_world) for j in range(B)] for k in range(K)]


def run_method(sel, model, data, method, rate, args, offset=0, vbar=None):
    spec = method
    method, cfg = parse_method(spec, args)
    K, B, shared = cfg["K"], cfg["B"], cfg["shared"]
    for s in sel.shards:
        s.keep.fill_(True)
    sel.restore()
    sync = torch.cuda.synchronize
    sync()
    c0 = _comm_snap(sel.comm)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    rounds = []
    extra = {}
    if method in ("dacp-g", "dacp-h", "dacp-g-rho"):
        batches = _build_scoring_batches(sel, data, K, B, shared, offset, args.micro_batch)
        with scoring_kernels(method):
            rounds = sel.run(scoring_loss(model, method), batches, rate, cfg["kappa"], "H" if method == "dacp-h" else "G",
                             cfg["eta"], sync, rho=cfg["rho"] if method == "dacp-g-rho" else 0.0,
                             h_dir=cfg["h_dir"])
        extra = {"K": K, "B": B, "shared": shared, "kappa": cfg["kappa"]}
        if method == "dacp-h":
            extra.update(eta=cfg["eta"], hvp_direction=cfg["h_dir"])
        if method == "dacp-g-rho":
            extra["rho"] = cfg["rho"]
    else:
        target = int(math.floor(rate * sel.n_total))
        st = RoundStats(round=1, target_deleted=target)
        if method == "excp":
            scores = [s.d.abs() for s in sel.shards]
        elif method == "excp-layer":  # magnitude, the same deletion rate in every tensor
            scores = sel.excp_layer_scores(rate)
        elif method == "excp-official":
            assert vbar is not None, "excp-official needs the Adam second moments (train here or vbar.json)"
            scores, extra = sel.excp_official_scores([vbar[s.name] for s in sel.shards], target)
        elif method == "inshrinkerator":  # |mean gradient * weight| on eight scoring batches
            with scoring_kernels(method):
                gm = grad_mean(sel, model, data, 8, offset, scoring_loss(model, method))
            scores = [(g * (s.b.float() + s.d)).abs() for g, s in zip(gm, sel.shards)]
            del gm
        sel.select(scores, target, st)
        del scores
        sel.restore()
        rounds = [st]
    sync()
    sec = time.perf_counter() - t0
    c1 = _comm_snap(sel.comm)
    peak = max_over_ranks(torch.cuda.max_memory_allocated())
    loss = heldout(model, data, args)
    if args.calib_batches:
        extra["calib_loss"] = calib_loss(model, data, args)
    fp = sel.fingerprint()
    return {"method": spec, "rule": method, **extra, "rate": rate, "selection_seconds": sec, "heldout_loss": loss,
            **_comm_diff(c0, c1), "peak_memory_bytes": peak, "fingerprint": fp,
            "rounds": [r.__dict__ for r in rounds]}


def run_frontier(sel, model, data, spec, rates, args, offset=0):
    """Evaluate all target rates in one progressive pass whose schedule is the union of a geometric
    grid up to max(rates) and the requested rates (matches the paper's 32B frontier protocol)."""
    method, cfg = parse_method(spec, args)
    assert method in ("dacp-g", "dacp-g-rho"), f"--frontier requires dacp-g or dacp-g-rho, got {spec}"
    req = sorted({float(r) for r in rates})
    rmax = req[-1]
    base_k = max(cfg["K"], 8)
    grid = [1.0 - (1.0 - rmax) ** (k / base_k) for k in range(1, base_k + 1)]
    # Merge geometric grid with requested rates, deduplicating points within 1e-4
    schedule = []
    for r in sorted(grid + req):
        if not schedule or r - schedule[-1] > 1e-4:
            schedule.append(r)
        elif any(abs(r - q) <= 1e-6 for q in req):
            schedule[-1] = r
    req_set = {r for r in schedule if any(abs(r - q) <= 1e-6 for q in req)}
    for s in sel.shards:
        s.keep.fill_(True)
    sel.restore()
    sync = torch.cuda.synchronize
    sync()
    c0 = _comm_snap(sel.comm)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    batches = _build_scoring_batches(sel, data, len(schedule), cfg["B"], cfg["shared"], offset, args.micro_batch)
    out = []
    seen_rounds = []

    def on_round(r_k, st):
        seen_rounds.append(st.__dict__)
        if r_k not in req_set:
            return
        sync()
        sec = time.perf_counter() - t0
        c1 = _comm_snap(sel.comm)
        peak = max_over_ranks(torch.cuda.max_memory_allocated())
        loss = heldout(model, data, args)
        extra = {"K": len(seen_rounds), "B": cfg["B"], "shared": cfg["shared"], "kappa": cfg["kappa"], "frontier": True}
        if method == "dacp-g-rho":
            extra["rho"] = cfg["rho"]
        if args.calib_batches:
            extra["calib_loss"] = calib_loss(model, data, args)
        fp = sel.fingerprint()
        out.append({"method": spec, "rule": method, **extra, "rate": r_k, "selection_seconds": sec,
                    "heldout_loss": loss, **_comm_diff(c0, c1), "peak_memory_bytes": peak,
                    "fingerprint": fp, "rounds": list(seen_rounds)})

    with scoring_kernels(method):
        sel.run(scoring_loss(model, method), batches, rmax, cfg["kappa"], "G", cfg["eta"], sync,
                rho=cfg["rho"] if method == "dacp-g-rho" else 0.0, schedule=schedule, on_round=on_round)
    return out


def save_theta(model, out, config_src=None, save_dtype="fp32"):
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
    from safetensors.torch import save_file
    import gc, shutil
    sd = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if dist.get_rank() == 0:
        Path(out).mkdir(parents=True, exist_ok=True)
        dt = torch.bfloat16 if save_dtype == "bf16" else None
        for k in list(sd.keys()):
            v = sd[k]
            if dt is not None and v.is_floating_point():
                v = v.to(dt)
            sd[k] = v.contiguous()
        save_file(sd, str(Path(out) / "model.safetensors"))
        if config_src and (Path(config_src) / "config.json").exists():
            shutil.copy2(Path(config_src) / "config.json", Path(out) / "config.json")
    del sd
    gc.collect()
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


def _write_json_atomic(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, p)


@torch.no_grad()
def _pack_table4_eligible(s):
    keep = s.keep.flatten()
    mask = torch.from_numpy(np.packbits(keep.cpu().numpy()))
    vals = s.d.flatten()[keep]
    if vals.numel() == 0:
        return {"mask": mask, "q4": torch.empty(0, dtype=torch.uint8), "lo": 0.0, "scale": 1.0, "n": 0}
    lo = vals.min()
    hi = vals.max()
    scale = (hi - lo).clamp_min(1e-12) / 15.0
    q = ((vals - lo) / scale).round().clamp(0, 15).to(torch.uint8)
    n = int(q.numel())
    if n & 1:
        q = F.pad(q, (0, 1))
    packed = (q[0::2] | (q[1::2] << 4)).cpu()
    return {"mask": mask, "q4": packed, "lo": float(lo), "scale": float(scale), "n": n}


@torch.no_grad()
def _pack_table4_other(p):
    w = local(p).detach()
    if w.dim() >= 2:
        wf = w.float()
        scale = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 127.0
        q8 = (wf / scale).round().clamp(-127, 127).to(torch.int8).cpu()
        return {"q8": q8, "scale": scale.half().cpu()}
    return w.cpu()


@torch.no_grad()
def write_ckpt(sel, model, out_dir, compressed, opt=None, fmt="raw"):
    """Write this rank's checkpoint shard and time both packing (D2H + bitpack/quantize) and
    storage I/O (torch.save + flush + fsync); under HSDP only replica 0 writes so exactly one
    model copy is stored. Returns dict with byte counts and pack/io/total seconds."""
    is_writer = sel.comm.replica_group is None or dist.get_rank(sel.comm.replica_group) == 0
    weights_obj, opt_obj = {}, {}
    path = Path(out_dir) / ("compressed" if compressed else "full") / f"rank{dist.get_rank():05d}.pt"
    opt_path = Path(out_dir) / ("compressed" if compressed else "full") / f"rank{dist.get_rank():05d}_opt.pt"
    dist.barrier()
    torch.cuda.synchronize()
    t_pack0 = time.perf_counter()
    if is_writer:
        own = {id(s.param) for s in sel.shards}
        for s in sel.shards:
            if compressed:
                if fmt == "table4":
                    weights_obj[s.name] = _pack_table4_eligible(s)
                else:
                    keep = s.keep.flatten()
                    weights_obj[s.name] = {"mask": torch.from_numpy(np.packbits(keep.cpu().numpy())),
                                           "values": s.d.flatten()[keep].cpu()}
            else:
                weights_obj[s.name] = local(s.param).detach().cpu()
        for name, p in model.named_parameters():
            if id(p) not in own:
                weights_obj[name] = _pack_table4_other(p) if (compressed and fmt == "table4") else local(p).detach().cpu()
        if opt is not None and fmt == "table4":
            for name, p in model.named_parameters():
                st = opt.state.get(p)
                if not st:
                    continue
                m_t, v_t = st.get("exp_avg"), st.get("exp_avg_sq")
                if m_t is not None and v_t is not None:
                    ml, vl = local(m_t).detach(), local(v_t).detach()
                    if compressed:
                        opt_obj[name] = (ml.to(torch.bfloat16).cpu(), vl.to(torch.bfloat16).cpu())
                    else:
                        opt_obj[name] = (ml.float().cpu(), vl.float().cpu())
        path.parent.mkdir(parents=True, exist_ok=True)
    torch.cuda.synchronize()
    pack_sec = time.perf_counter() - t_pack0 if is_writer else 0.0
    dist.barrier()
    io_sec = 0.0
    w_bytes = 0
    o_bytes = 0
    if is_writer:
        t0 = time.perf_counter()
        with open(path, "wb") as f:
            torch.save(weights_obj, f)
            f.flush()
            os.fsync(f.fileno())
        w_bytes = path.stat().st_size
        path.unlink()
        if opt_obj:
            with open(opt_path, "wb") as f:
                torch.save(opt_obj, f)
                f.flush()
                os.fsync(f.fileno())
            o_bytes = opt_path.stat().st_size
            opt_path.unlink()
        io_sec = time.perf_counter() - t0
    sizes = torch.tensor([w_bytes, o_bytes], dtype=torch.int64, device="cuda")
    dist.all_reduce(sizes)
    bw, bo = int(sizes[0].item()), int(sizes[1].item())
    psec = max_over_ranks(pack_sec)
    isec = max_over_ranks(io_sec)
    return {"bytes": bw + bo, "bytes_weights": bw, "bytes_optimizer": bo,
            "pack_seconds": psec, "write_seconds": isec, "total_seconds": psec + isec}


@torch.no_grad()
def save_train_state(model, opt, sel, step, traj, state_dir):
    """Save per-rank FSDP2/HSDP sharded training state for crash resumption or shared-prefix forking."""
    out = Path(state_dir) / f"step_{step}"
    out.mkdir(parents=True, exist_ok=True)
    params = {n: local(p).detach().cpu() for n, p in model.named_parameters()}
    opt_state = {}
    for n, p in model.named_parameters():
        st = opt.state.get(p)
        if not st:
            continue
        rec_st = {}
        for k, v in st.items():
            if isinstance(v, torch.Tensor):
                rec_st[k] = local(v).detach().cpu()
            else:
                rec_st[k] = v
        opt_state[n] = rec_st
    ref_b = {s.name: s.b.detach().cpu() for s in sel.shards} if sel is not None else None
    payload = {"step": step, "params": params, "opt": opt_state, "ref_b": ref_b,
               "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state()}
    p = out / f"rank{dist.get_rank():05d}.pt"
    tmp = p.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, p)
    if dist.get_rank() == 0:
        _write_json_atomic(out / "meta.json", {"step": step, "traj": traj})
    dist.barrier()
    log(f"saved sharded training state to {out}")


@torch.no_grad()
def load_train_state(model, opt, sel, state_dir):
    """Load per-rank sharded training state saved by save_train_state(); returns (step, traj)."""
    from torch.distributed.tensor import DTensor
    src = Path(state_dir)
    payload = torch.load(src / f"rank{dist.get_rank():05d}.pt", map_location="cpu", weights_only=False)
    for n, p in model.named_parameters():
        local(p).copy_(payload["params"][n].to(local(p).device, local(p).dtype))
    opt.state.clear()
    for n, p in model.named_parameters():
        st = payload["opt"].get(n)
        if not st:
            continue
        dst = {}
        for k, v in st.items():
            if isinstance(v, torch.Tensor):
                if k == "step" or v.ndim == 0:
                    dst[k] = v.clone()
                else:
                    t = v.to(local(p).device)
                    if isinstance(p, DTensor) and t.shape == local(p).shape:
                        dst[k] = DTensor.from_local(t, p.device_mesh, p.placements, shape=p.shape, stride=p.stride())
                    else:
                        dst[k] = t
            else:
                dst[k] = v
        opt.state[p] = dst
    if sel is not None and payload.get("ref_b") is not None:
        for s in sel.shards:
            if s.name in payload["ref_b"]:
                s.b.copy_(payload["ref_b"][s.name].to(s.b.device, s.b.dtype))
    if "rng_cpu" in payload:
        torch.set_rng_state(payload["rng_cpu"])
    if "rng_cuda" in payload:
        torch.cuda.set_rng_state(payload["rng_cuda"])
    meta = json.loads((src / "meta.json").read_text())
    dist.barrier()
    log(f"resumed sharded training state from {src} (step {meta['step']})")
    return int(meta["step"]), meta["traj"]


def make_selector(model, args, count_group, replica_group, tie):
    # "previous": the first failure is restored against the checkpoint the trajectory started from
    ref_reader = SafeReader((args.checkpoint or args.model) if args.reference == "previous" else args.model)

    def ref_block(name, slices):
        key = resolve(ref_reader, name, tie if name.endswith("lm_head.weight") else None)
        return ref_reader.get(key, slices)

    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[args.ref_dtype]
    if args.reference == "previous":
        dtype = torch.float32  # restored checkpoints are FP32 master weights
    return DACPSelector(model, ref_block, Comm(count_group=count_group, replica_group=replica_group),
                        ref_dtype=dtype)


def long_run(model, data, args, count_group, replica_group, tie, rec):
    """One trajectory per method: train, and at every failure step restore from the
    checkpoint written at that step (lossless for method 'none'). Supports incremental JSON
    saves, shared pre-failure prefix resumption, and periodic sharded state checkpoints."""
    failures = {int(x) for x in args.failures.split(",") if x}
    save_steps = {int(x) for x in args.save_state_steps.split(",") if x}
    rate = float(args.rates.split(",")[0])
    rec["trajectories"] = []
    for method in args.methods.split(","):
        load_local(model, args.checkpoint or args.model, tie)
        torch.manual_seed(0)
        sel = make_selector(model, args, count_group, replica_group, tie) if method != "none" else None
        opt = make_opt(model, args)
        traj = {"method": method, "rate": rate, "reference": args.reference, "eval": [], "restorations": []}
        start_step = 0
        if args.resume_state:
            start_step, prev_traj = load_train_state(model, opt, sel, args.resume_state)
            traj["eval"] = list(prev_traj.get("eval", []))
            traj["restorations"] = list(prev_traj.get("restorations", []))
            traj["resumed_from_step"] = start_step
        rec["trajectories"].append(traj)

        def flush_out():
            if dist.get_rank() == 0:
                _write_json_atomic(args.out, rec)

        def hook(step):
            t0 = time.perf_counter()
            restored_loss = None
            if step in failures and method != "none":
                before = heldout(model, data, args)
                sel.refresh()
                r = run_method(sel, model, data, method, rate, args, offset=100_000 * step,
                               vbar=adam_vbar(model, opt, sel) if method.startswith("excp-official") else None)
                restored_loss = r["heldout_loss"]
                r.update(step=step, loss_before=before, damage_millinats=1000 * (restored_loss - before))
                if args.write_dir:
                    ck_c = write_ckpt(sel, model, args.write_dir, True, opt=opt, fmt=args.ckpt_format)
                    ck_f = write_ckpt(sel, model, args.write_dir, False, opt=opt, fmt=args.ckpt_format)
                    r["bytes_compressed"], r["write_seconds_compressed"] = ck_c["bytes"], ck_c["write_seconds"]
                    r["bytes_full"], r["write_seconds_full"] = ck_f["bytes"], ck_f["write_seconds"]
                    r["ckpt_compressed"], r["ckpt_full"] = ck_c, ck_f
                if args.reference == "previous":
                    sel.rebase()
                traj["restorations"].append(r)
                log(f"[{method}] failure at step {step}: damage {r['damage_millinats']:.1f} mnat, "
                    f"selection {r['selection_seconds']:.1f} s")
                flush_out()
            if step % args.eval_every == 0 or step == args.train_steps:
                ev = restored_loss if restored_loss is not None else heldout(model, data, args)
                traj["eval"].append((step, ev))
                log(f"[{method}] step {step} held-out {ev:.4f}")
                flush_out()
            if args.save_state_dir and step in save_steps:
                save_train_state(model, opt, sel, step, traj, args.save_state_dir)
            return time.perf_counter() - t0

        if start_step == 0:
            traj["eval"].append((0, heldout(model, data, args)))
            flush_out()
        rem = args.train_steps - start_step
        if rem > 0:
            traj["train"] = train(model, data, rem, args, start=start_step, tag=method, opt=opt,
                                  hook=hook, total_steps=args.train_steps)[1]
        flush_out()
        del sel, opt
        torch.cuda.empty_cache()


def main():
    global args_global, REPLICA_GROUP
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HF directory of the pretrained model (also the reference b, except "
                                                  "for --reference previous)")
    ap.add_argument("--checkpoint", help="HF directory of the checkpoint theta; default: fine-tune from --model")
    ap.add_argument("--tokens", required=True, help="uint32 token file (prepare_tokens.py)")
    ap.add_argument("--heldout-tokens", help="separate uint32 held-out file (e.g. the validation split); "
                                             "with --eval-batches 0 it is evaluated in full")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--micro-batch", type=int, default=1, help="sequences per rank per step")
    ap.add_argument("--train-steps", type=int, default=0)
    ap.add_argument("--resume-steps", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--total-steps", type=int, default=0, help="cosine horizon (default: train-steps)")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--rates", default="0.9")
    ap.add_argument("--frontier", action="store_true",
                    help="evaluate dacp-g/dacp-g-rho across all --rates in one progressive pass")
    ap.add_argument("--methods", default="dacp-g,excp,inshrinkerator",
                    help="dacp-g, dacp-h, dacp-g-rho, excp (global |d|), excp-layer (|d|, one rate per tensor), "
                         "excp-official (official per-tensor rule, count matched), inshrinkerator; "
                         "'none' (lossless) in long runs")
    ap.add_argument("--rounds", type=int, default=16)
    ap.add_argument("--batches", type=int, default=16, help="model-group steps per round (per replica)")
    ap.add_argument("--shared-batches", action="store_true", help="rescore the same batches in every round")
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--eta", type=float, default=0.1)
    ap.add_argument("--rho", type=float, default=4.0, help="weight of the magnitude term of dacp-g-rho")
    ap.add_argument("--score-offset", type=int, default=0, help="first scoring batch (a scoring repetition)")
    ap.add_argument("--calib-batches", type=int, default=0,
                    help="also report the loss on this many calibration batches (training side) per result")
    ap.add_argument("--eval-batches", type=int, default=16, help="held-out steps (each rank evaluates micro-batch sequences)")
    ap.add_argument("--shard", choices=("full", "hybrid"), default="full")
    ap.add_argument("--model-group", type=int, default=0, help="GPUs per model group for --shard hybrid (default: one node)")
    ap.add_argument("--param-dtype", choices=("bf16", "bf16-autocast", "fp32"), default="bf16",
                    help="bf16: FSDP mixed precision everywhere; bf16-autocast: FP32 parameters, BF16 autocast "
                         "for training only (scoring and evaluation in FP32, needed by DACP-H); fp32")
    ap.add_argument("--score-dtype", choices=("auto", "fp32"), default="auto",
                    help="bf16-autocast only: auto scores DACP-H in FP32 and the first-order scores in BF16; "
                         "fp32 scores every method in FP32")
    ap.add_argument("--score-attn", choices=("auto", "math", "default"), default="auto",
                    help="SDPA kernel for scoring passes (auto: math for DACP-H, default fast SDPA for first-order)")
    ap.add_argument("--eval-dtype", choices=("fp32", "bf16"), default="fp32",
                    help="precision for held-out/calibration forward passes (CE loss stays FP32/FP64)")
    ap.add_argument("--ref-dtype", choices=("bf16", "fp32"), default="bf16")
    ap.add_argument("--save-dtype", choices=("fp32", "bf16"), default="fp32",
                    help="dtype when writing --save-theta safetensors")
    ap.add_argument("--ckpt-format", choices=("raw", "table4"), default="raw",
                    help="write_ckpt format (table4: 1-bit mask + 4-bit residuals + INT8 embed/head + BF16 Adam)")
    ap.add_argument("--act-ckpt", action="store_true")
    ap.add_argument("--drop-optimizer", action="store_true", help="free Adam states before selection")
    ap.add_argument("--deterministic", action="store_true", help="deterministic kernels (math SDPA, no atomics)")
    ap.add_argument("--failures", default="", help="long run: comma-separated steps at which training restores "
                                                    "from the checkpoint written at that step")
    ap.add_argument("--reference", choices=("pretrained", "previous"), default="pretrained",
                    help="long run: reference of each residual checkpoint")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--write-dir", help="time writing each full and compressed checkpoint here (files are removed)")
    ap.add_argument("--save-state-dir", help="long run: directory for sharded training-state checkpoints")
    ap.add_argument("--save-state-steps", default="", help="long run: comma-separated steps to save sharded state")
    ap.add_argument("--resume-state", help="long run: directory step_<N> to resume sharded state from")
    ap.add_argument("--data-offset", type=int, default=0,
                    help="added to the training batch index (e.g. the updates of an earlier stage, so batches are not reused)")
    ap.add_argument("--save-theta", help="directory to save the trained checkpoint theta (safetensors)")
    ap.add_argument("--save-masks", help="directory for the gathered deleted sets (packed bits)")
    ap.add_argument("--out", required=True)
    args = args_global = ap.parse_args()
    if any(m.startswith("dacp-h") for m in args.methods.split(",")) and args.param_dtype == "bf16":
        print("warning: DACP-H under --param-dtype bf16 differences two BF16 gradients; "
              "use bf16-autocast or fp32 for its scoring passes", file=sys.stderr, flush=True)
    torch.backends.cuda.matmul.allow_tf32 = False  # the HVP difference needs full FP32 products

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
    model, count_group, replica_group, tie = build(args)
    REPLICA_GROUP = replica_group
    data = Tokens(args.tokens, args.seq_len, args.heldout_tokens)
    rec = {"args": vars(args), "world": dist.get_world_size(), "gpu": torch.cuda.get_device_name(),
           "torch": torch.__version__, "build_seconds": time.perf_counter() - t_start}
    log("built", rec["world"], "ranks;", rec["gpu"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    if args.failures:
        long_run(model, data, args, count_group, replica_group, tie, rec)
    else:
        sweep(model, data, args, count_group, replica_group, tie, rec)
    rec["total_seconds"] = time.perf_counter() - t_start
    if dist.get_rank() == 0:
        _write_json_atomic(args.out, rec)
    log("done", args.out)
    dist.destroy_process_group()


def sweep(model, data, args, count_group, replica_group, tie, rec):
    """One checkpoint, every rate and method; optionally resume training after each restoration."""
    opt = None
    if args.train_steps:
        rec["loss_init"] = heldout(model, data, args)
        log(f"initial held-out loss {rec['loss_init']:.4f}")
        opt, rec["train"] = train(model, data, args.train_steps, args)
    if args.save_theta:
        save_theta(model, args.save_theta, args.model, save_dtype=args.save_dtype)
    rec["loss_theta"] = heldout(model, data, args)
    if args.calib_batches:
        rec["calib_loss_theta"] = calib_loss(model, data, args)
    vbar = None
    if opt is not None:
        vbar = adam_vbar(model, opt, count_group=count_group)
        if args.save_theta:
            if dist.get_rank() == 0:
                (Path(args.save_theta) / "vbar.json").write_text(json.dumps(vbar))
            dist.barrier()
    elif args.checkpoint and (Path(args.checkpoint) / "vbar.json").exists():
        vbar = json.loads((Path(args.checkpoint) / "vbar.json").read_text())
    if opt is not None and args.drop_optimizer:
        del opt
        opt = None
        torch.cuda.empty_cache()
    t0 = time.perf_counter()
    sel = make_selector(model, args, count_group, replica_group, tie)
    rec["selector_init_seconds"] = time.perf_counter() - t0
    rec["eligible_entries"] = sel.n_total
    rec["dacp_state_bytes_per_rank"] = max_over_ranks(sel.state_bytes())
    log(f"eligible entries {sel.n_total:,}; theta loss {rec['loss_theta']:.4f}")
    own = {id(s.param) for s in sel.shards}
    frozen = {n: local(p).detach().clone() for n, p in model.named_parameters() if id(p) not in own} \
        if args.resume_steps else {}

    rec["results"] = []
    rates = [float(x) for x in args.rates.split(",")]
    methods = args.methods.split(",")
    frontier_done = set()
    if args.frontier and len(rates) > 1:
        for spec in methods:
            mname, _ = parse_method(spec, args)
            if mname in ("dacp-g", "dacp-g-rho"):
                for r in run_frontier(sel, model, data, spec, rates, args, offset=args.score_offset):
                    r["damage_millinats"] = 1000 * (r["heldout_loss"] - rec["loss_theta"])
                    log(f"{spec} [frontier] @ {r['rate']:.2%}: damage {r['damage_millinats']:.1f} mnat, "
                        f"{r['selection_seconds']:.1f} s, {r['collectives']} collectives")
                    rec["results"].append(r)
                frontier_done.add(spec)
                if dist.get_rank() == 0:
                    _write_json_atomic(args.out, rec)
    for rate in rates:
        for method in methods:
            if method in frontier_done:
                continue
            r = run_method(sel, model, data, method, rate, args, offset=args.score_offset, vbar=vbar)
            r["damage_millinats"] = 1000 * (r["heldout_loss"] - rec["loss_theta"])
            log(f"{method} @ {rate:.2%}: damage {r['damage_millinats']:.1f} mnat, "
                f"{r['selection_seconds']:.1f} s, {r['collectives']} collectives")
            if args.write_dir:
                ck_c = write_ckpt(sel, model, args.write_dir, True, opt=opt, fmt=args.ckpt_format)
                ck_f = write_ckpt(sel, model, args.write_dir, False, opt=opt, fmt=args.ckpt_format)
                r["bytes_compressed"], r["write_seconds_compressed"] = ck_c["bytes"], ck_c["write_seconds"]
                r["bytes_full"], r["write_seconds_full"] = ck_f["bytes"], ck_f["write_seconds"]
                r["ckpt_compressed"], r["ckpt_full"] = ck_c, ck_f
            if args.save_masks:
                save_masks(sel, Path(args.save_masks) / f"{method.replace(':', '_')}_{rate:.4f}.npy")
            if args.resume_steps:
                _, r["resume"] = train(model, data, args.resume_steps, args, start=args.train_steps,
                                       tag=f"resume-{method}")
                r["resume"]["heldout_loss"] = heldout(model, data, args)
                with torch.no_grad():  # back to theta: eligible weights via run_method, the rest here
                    for n, p in model.named_parameters():
                        if n in frozen:
                            local(p).copy_(frozen[n])
            rec["results"].append(r)
            if dist.get_rank() == 0:
                _write_json_atomic(args.out, rec)
    for s in sel.shards:
        s.keep.fill_(True)
    sel.restore()


if __name__ == "__main__":
    main()
