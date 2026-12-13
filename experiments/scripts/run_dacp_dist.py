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

    def batch(self, split, step, rank, mb, seed=0):
        if split == "heldout" and self.h is not None:
            first = (step * dist.get_world_size() + rank) * mb
            x = np.stack([self.h[w * self.T:(w + 1) * self.T + 1] for w in range(first, first + mb)])
            return torch.from_numpy(x.astype(np.int64)).cuda(non_blocking=True)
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


def scoring_kernels():
    """Attention kernel for scoring passes (forward and backward). The finite-difference HVP of
    DACP-H subtracts two gradients that differ by O(eta * d); the default FP32 SDPA kernel
    (memory-efficient, atomic accumulation) adds noise of that order, the math kernel does not."""
    import contextlib
    if args_global.score_attn != "math":
        return contextlib.nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel
    return sdpa_kernel(SDPBackend.MATH)


@torch.no_grad()
def heldout(model, data, args):
    model.eval()
    tot = torch.zeros(1, device="cuda", dtype=torch.float64)
    nb = args.eval_batches or data.heldout_batches(args.micro_batch)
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
    return torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)


def train(model, data, steps, args, start=0, tag="train", opt=None, hook=None):
    """Steps start..start+steps-1 of one schedule (linear warmup, then constant LR).

    hook(step) runs after each update and returns the seconds to exclude from the timing."""
    opt = opt or make_opt(model, args)
    model.train()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    excluded = 0.0
    losses = []
    for s in range(start, start + steps):
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1.0, (s + 1) / max(1, args.warmup))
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


@torch.no_grad()
def grad_mean(sel, model, data, nb, offset=0, lf=None):
    acc = [torch.zeros_like(s.d) for s in sel.shards]
    with no_dropout(model):
        for j in range(nb):
            with torch.enable_grad():
                model.zero_grad(set_to_none=True)
                (lf or loss_fn(model))(data.batch("score", offset + 10_000 + j, dist.get_rank(),
                                                  args_global.micro_batch)).backward()
            for a, g in zip(acc, sel._local_grads()):
                a.add_(g)
    model.zero_grad(set_to_none=True)
    r = sel.comm.replica_sum(acc)
    return [a / (nb * r) for a in acc]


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


def run_method(sel, model, data, method, rate, args, offset=0, vbar=None):
    spec = method
    method, cfg = parse_method(spec, args)
    K, B, shared = cfg["K"], cfg["B"], cfg["shared"]
    for s in sel.shards:
        s.keep.fill_(True)
    sel.restore()
    sync = torch.cuda.synchronize
    sync()
    calls0, csec0 = sel.comm.calls, sel.comm.seconds
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    rounds = []
    extra = {}
    if method in ("dacp-g", "dacp-h", "dacp-g-rho"):
        batches = [[data.batch("score", offset + (k if not shared else 0) * B + j, dist.get_rank(),
                               args.micro_batch) for j in range(B)] for k in range(K)]
        with scoring_kernels():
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
            with scoring_kernels():
                gm = grad_mean(sel, model, data, 8, offset, scoring_loss(model, method))
            scores = [(g * (s.b.float() + s.d)).abs() for g, s in zip(gm, sel.shards)]
        sel.select(scores, target, st)
        sel.restore()
        rounds = [st]
    sync()
    sec = time.perf_counter() - t0
    peak = max_over_ranks(torch.cuda.max_memory_allocated())
    loss = heldout(model, data, args)
    if args.calib_batches:
        extra["calib_loss"] = calib_loss(model, data, args)
    fp = sel.fingerprint()
    return {"method": spec, "rule": method, **extra, "rate": rate, "selection_seconds": sec, "heldout_loss": loss,
            "collectives": sel.comm.calls - calls0, "collective_seconds_rank0": sel.comm.seconds - csec0,
            "peak_memory_bytes": peak, "fingerprint": fp,
            "rounds": [r.__dict__ for r in rounds]}


def save_theta(model, out, config_src=None):
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
    from safetensors.torch import save_file
    import shutil
    sd = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if dist.get_rank() == 0:
        Path(out).mkdir(parents=True, exist_ok=True)
        save_file({k: v.contiguous() for k, v in sd.items()}, str(Path(out) / "model.safetensors"))
        if config_src and (Path(config_src) / "config.json").exists():
            shutil.copy2(Path(config_src) / "config.json", Path(out) / "config.json")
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


@torch.no_grad()
def write_ckpt(sel, model, out_dir, compressed):
    """Write this rank's checkpoint shard (full weights, or kept residual entries + bitmask
    for eligible weights and full values for the rest); under HSDP only replica 0 writes so
    exactly one model copy is stored. Returns (total bytes of one model copy, max write seconds)."""
    is_writer = sel.comm.replica_group is None or dist.get_rank(sel.comm.replica_group) == 0
    obj = {}
    path = Path(out_dir) / ("compressed" if compressed else "full") / f"rank{dist.get_rank():05d}.pt"
    if is_writer:
        own = {id(s.param) for s in sel.shards}
        for s in sel.shards:
            if compressed:
                keep = s.keep.flatten()
                obj[s.name] = {"mask": torch.from_numpy(np.packbits(keep.cpu().numpy())),
                               "values": s.d.flatten()[keep].cpu()}
            else:
                obj[s.name] = local(s.param).detach().cpu()
        for name, p in model.named_parameters():
            if id(p) not in own:
                obj[name] = local(p).detach().cpu()
        path.parent.mkdir(parents=True, exist_ok=True)
    dist.barrier()
    sec = 0.0
    nbytes = 0
    if is_writer:
        t0 = time.perf_counter()
        with open(path, "wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        sec = time.perf_counter() - t0
        nbytes = path.stat().st_size
        path.unlink()
    size = torch.tensor([nbytes], dtype=torch.int64, device="cuda")
    dist.all_reduce(size)
    return int(size.item()), max_over_ranks(sec)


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
    checkpoint written at that step (lossless for method 'none')."""
    failures = {int(x) for x in args.failures.split(",") if x}
    rate = float(args.rates.split(",")[0])
    rec["trajectories"] = []
    for method in args.methods.split(","):
        load_local(model, args.checkpoint or args.model, tie)
        torch.manual_seed(0)
        sel = make_selector(model, args, count_group, replica_group, tie) if method != "none" else None
        opt = make_opt(model, args)
        traj = {"method": method, "rate": rate, "reference": args.reference, "eval": [], "restorations": []}

        def hook(step):
            t0 = time.perf_counter()
            if step in failures and method != "none":
                before = heldout(model, data, args)
                sel.refresh()
                r = run_method(sel, model, data, method, rate, args, offset=100_000 * step,
                               vbar=adam_vbar(model, opt, sel) if method.startswith("excp-official") else None)
                r.update(step=step, loss_before=before, damage_millinats=1000 * (r["heldout_loss"] - before))
                if args.write_dir:
                    r["bytes_compressed"], r["write_seconds_compressed"] = write_ckpt(sel, model, args.write_dir, True)
                    r["bytes_full"], r["write_seconds_full"] = write_ckpt(sel, model, args.write_dir, False)
                if args.reference == "previous":
                    sel.rebase()
                traj["restorations"].append(r)
                log(f"[{method}] failure at step {step}: damage {r['damage_millinats']:.1f} mnat, "
                    f"selection {r['selection_seconds']:.1f} s")
            if step % args.eval_every == 0 or step == args.train_steps:
                traj["eval"].append((step, heldout(model, data, args)))
                log(f"[{method}] step {step} held-out {traj['eval'][-1][1]:.4f}")
            return time.perf_counter() - t0

        traj["eval"].append((0, heldout(model, data, args)))
        traj["train"] = train(model, data, args.train_steps, args, tag=method, opt=opt, hook=hook)[1]
        rec["trajectories"].append(traj)
        if dist.get_rank() == 0:
            Path(args.out).write_text(json.dumps(rec, indent=1))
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
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--rates", default="0.9")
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
    ap.add_argument("--score-attn", choices=("math", "default"), default="math",
                    help="SDPA kernel for scoring passes (math: consistent gradients for the DACP-H difference)")
    ap.add_argument("--ref-dtype", choices=("bf16", "fp32"), default="bf16")
    ap.add_argument("--act-ckpt", action="store_true")
    ap.add_argument("--drop-optimizer", action="store_true", help="free Adam states before selection")
    ap.add_argument("--deterministic", action="store_true", help="deterministic kernels (math SDPA, no atomics)")
    ap.add_argument("--failures", default="", help="long run: comma-separated steps at which training restores "
                                                    "from the checkpoint written at that step")
    ap.add_argument("--reference", choices=("pretrained", "previous"), default="pretrained",
                    help="long run: reference of each residual checkpoint")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--write-dir", help="time writing each full and compressed checkpoint here (files are removed)")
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
        Path(args.out).write_text(json.dumps(rec, indent=1))
    log("done", args.out)
    dist.destroy_process_group()


def sweep(model, data, args, count_group, replica_group, tie, rec):
    """One checkpoint, every rate and method; optionally resume training after each restoration."""
    opt = None
    if args.train_steps:
        opt, rec["train"] = train(model, data, args.train_steps, args)
    if args.save_theta:
        save_theta(model, args.save_theta, args.model)
    rec["loss_theta"] = heldout(model, data, args)
    if args.calib_batches:
        rec["calib_loss_theta"] = calib_loss(model, data, args)
    vbar = None
    if opt is not None:
        vbar = adam_vbar(model, opt, count_group=count_group)
        if args.save_theta and dist.get_rank() == 0:
            (Path(args.save_theta) / "vbar.json").write_text(json.dumps(vbar))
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
    for rate in [float(x) for x in args.rates.split(",")]:
        for method in args.methods.split(","):
            r = run_method(sel, model, data, method, rate, args, offset=args.score_offset, vbar=vbar)
            r["damage_millinats"] = 1000 * (r["heldout_loss"] - rec["loss_theta"])
            log(f"{method} @ {rate:.2%}: damage {r['damage_millinats']:.1f} mnat, "
                f"{r['selection_seconds']:.1f} s, {r['collectives']} collectives")
            if args.write_dir:
                r["bytes_compressed"], r["write_seconds_compressed"] = write_ckpt(sel, model, args.write_dir, True)
                r["bytes_full"], r["write_seconds_full"] = write_ckpt(sel, model, args.write_dir, False)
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
                Path(args.out).write_text(json.dumps(rec, indent=1))
    for s in sel.shards:
        s.keep.fill_(True)
    sel.restore()


if __name__ == "__main__":
    main()
