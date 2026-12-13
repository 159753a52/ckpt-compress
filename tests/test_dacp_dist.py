"""Sharded DACP selection equals single-device selection (Proposition 3 of the paper).

Runs on CPU with the gloo backend in float64: FSDP2 with 2 and 4 ranks (one
model group), and HSDP with 2 replicas of a 2-rank model group, where each
replica scores its own batches and u, v are summed over replicas. The serial
run sees the same per-batch attributions. The deleted sets must agree exactly
(same count and key digests), for DACP-G and DACP-H.

    python tests/test_dacp_dist.py            # standalone
    pytest tests/test_dacp_dist.py            # via pytest
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.lib.dacp_dist import Comm, DACPSelector, RoundStats  # noqa: E402

V, D, L, T = 97, 32, 3, 16
MB, K, B, RATE, KAPPA = 2, 4, 3, 0.9, 1.0


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(D)
        self.up = nn.Linear(D, 4 * D)
        self.down = nn.Linear(4 * D, D)

    def forward(self, x):
        return x + self.down(torch.tanh(self.up(self.norm(x))))


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(V, D)
        self.layers = nn.ModuleList(Block() for _ in range(L))
        self.lm_head = nn.Linear(D, V)

    def forward(self, ids):
        x = self.embed(ids)
        for blk in self.layers:
            x = blk(x)
        return self.lm_head(x)


def build():
    torch.manual_seed(0)
    model = Tiny().double()
    ref = {n: p.detach().clone() for n, p in model.named_parameters()}
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for n, p in model.named_parameters():
            # 60% exact zeros in the residual, as with sub-ulp BF16 updates: round 1 then ties at score 0
            keep = torch.rand(p.shape, generator=g) > 0.6
            p.add_(0.05 * torch.randn(p.shape, generator=g, dtype=p.dtype) * keep)
    return model, ref


def global_batches(world):
    g = torch.Generator().manual_seed(2)
    return [[torch.randint(0, V, (world * MB, T + 1), generator=g) for _ in range(B)] for _ in range(K)]


def loss_fn(model):
    def f(ids):
        logits = model(ids[:, :-1])
        return F.cross_entropy(logits.reshape(-1, V), ids[:, 1:].reshape(-1))
    return f


def vbar_of(sel):
    """Fixed per-tensor Adam second moments for the official ExCP rule."""
    return [1e-9 * (1 + 3 * s.order) for s in sel.shards]


def select_excp(sel, rate):
    target = int(rate * sel.n_total)
    scores, info = sel.excp_official_scores(vbar_of(sel), target)
    sel.select(scores, target, RoundStats(round=1, target_deleted=target))
    return info


def apply(sel, model, batches, variant):
    """variant: G, H, G-rho (magnitude term), or excp@rate (official ExCP rule)."""
    if variant.startswith("layer@"):
        rate = float(variant[6:])
        target = int(rate * sel.n_total)
        sel.select(sel.excp_layer_scores(rate), target, RoundStats(round=1, target_deleted=target))
        return {"per_tensor": [int((~s.keep).sum()) for s in sel.shards], "rate": rate}
    if variant.startswith("excp@"):
        info = select_excp(sel, float(variant[5:]))
        return {"uncapped": info["uncapped"], "medians": sel.medians([s.d.abs() for s in sel.shards])}
    if variant == "G-rho":
        sel.run(loss_fn(model), batches, RATE, KAPPA, "G", rho=2.0)
    elif variant == "H-plan":
        sel.run(loss_fn(model), batches, RATE, KAPPA, "H", h_dir="plan")
    elif variant == "H-mf":
        sel.run(loss_fn(model), batches, RATE, KAPPA, "H", eta=-0.5, h_dir="mf")
    elif variant == "H-pool2":
        sel.run(loss_fn(model), batches, RATE, KAPPA, "H", eta=-0.5, h_dir="pool2")
    elif variant == "H-pool2m":
        sel.run(loss_fn(model), batches, RATE, KAPPA, "H", eta=-0.5, h_dir="pool2m")
    else:
        sel.run(loss_fn(model), batches, RATE, KAPPA, variant)
    return {}


def serial(variant, world, replicas=1):
    """Single-device selection; with replicas, each replica's model-group batch is one scoring batch."""
    model, ref = build()
    sel = DACPSelector(model, ref, Comm(local_only=True))
    rows = world // replicas * MB
    batches = [[x[r * rows:(r + 1) * rows] for x in rnd for r in range(replicas)] for rnd in global_batches(world)]
    info = apply(sel, model, batches, variant)
    if "per_tensor" in info:  # serial: every tensor loses floor(rate * n_t) entries up to ties
        for s, k in zip(sel.shards, info["per_tensor"]):
            assert abs(k - int(info["rate"] * s.d.numel())) <= 1, (s.name, k, s.d.numel())
    if "medians" in info:  # the bisected medians are torch.median of |d| (float32)
        want = [float(s.d.abs().float().median()) for s in sel.shards]
        assert info["medians"] == want, (info["medians"], want)
    return sel.fingerprint()


def worker(rank, world, init_file, variant, out, replicas=1):
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    model, ref = build()
    if replicas == 1:
        mesh = init_device_mesh("cpu", (world,))
        comm = Comm()
    else:  # HSDP: FSDP within the model group, no automatic gradient sync across replicas
        mesh2 = init_device_mesh("cpu", (replicas, world // replicas), mesh_dim_names=("replicate", "shard"))
        mesh = mesh2["shard"]
        comm = Comm(count_group=mesh.get_group(), replica_group=mesh2["replicate"].get_group())
    for blk in model.layers:
        fully_shard(blk, mesh=mesh)
    fully_shard(model, mesh=mesh)
    sel = DACPSelector(model, ref, comm)
    batches = [[x[rank * MB:(rank + 1) * MB] for x in rnd] for rnd in global_batches(world)]
    apply(sel, model, batches, variant)
    # Verify per-round accumulation buffers were freed (prevents 32B zombie VRAM leak)
    if variant not in ("layer@0.9", "excp@0.5", "excp@0.95"):
        assert all(s.u is None and s.v is None for s in sel.shards), "u/v buffers leaked after run()"
        assert sel.comm.scalar_bytes > 0
        if replicas > 1:
            want_rc = 4 * K if variant in ("H-plan", "H-pool2", "H-pool2m") else 2 * K
            assert sel.comm.replica_calls == want_rc and sel.comm.replica_bytes > 0
    fp = sel.fingerprint()
    if rank == 0:
        out.put((fp, sel.comm.calls))
    dist.destroy_process_group()


def sharded(variant, world, replicas=1):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    with tempfile.TemporaryDirectory() as tmp:
        init = os.path.join(tmp, "init").replace("\\", "/")
        procs = [ctx.Process(target=worker, args=(r, world, init, variant, q, replicas)) for r in range(world)]
        for p in procs:
            p.start()
        res = q.get(timeout=600)
        for p in procs:
            p.join()
    return res


def check(variant):
    for world, replicas in ((2, 1), (4, 1), (4, 2)):
        ref = serial(variant, world, replicas)
        got, calls = sharded(variant, world, replicas)
        print(variant, f"{world} ranks, {replicas} replica(s)", ref == got, got,
              "count collectives:", calls, flush=True)
        assert ref == got, (variant, world, replicas, ref, got)


def test_dacp_g():
    check("G")


def test_dacp_h():
    check("H")


def test_dacp_g_rho():
    check("G-rho")


def test_dacp_h_plan():
    check("H-plan")


def test_dacp_h_mf():
    check("H-mf")


def test_dacp_h_pool():
    check("H-pool2")
    check("H-pool2m")


def test_no_dropout_and_midpoint():
    """no_dropout disables nn.Dropout without clearing train() on gradient_checkpointing parents,
    and fast eta=-0.5 midpoint agrees with the explicit two-pass formula."""
    from experiments.lib.dacp_dist import no_dropout
    m = Tiny().double()
    m.drop = nn.Dropout(0.5)
    m.layers[0].gradient_checkpointing = True
    m.train()
    with no_dropout(m):
        assert m.training is False
        assert m.layers[0].training is True
        assert m.drop.training is False and m.drop.p == 0.0
        assert m.layers[1].training is False
    assert m.training is True and m.drop.training is True and m.drop.p == 0.5 and m.layers[1].training is True
    # Verify eta=-0.5 midpoint matches explicit two-pass formula in double precision
    model, ref = build()
    batches = global_batches(1)[0]
    sel1 = DACPSelector(model, ref, Comm(local_only=True))
    sel1.score_round(loss_fn(model), batches, "H", eta=-0.5)
    u_fast = [s.u.clone() for s in sel1.shards]
    sel2 = DACPSelector(model, ref, Comm(local_only=True))
    sel2.score_round(loss_fn(model), batches, "H", eta=-0.5 + 1e-9)
    for a, b in zip(u_fast, [s.u for s in sel2.shards]):
        assert torch.allclose(a, b, rtol=1e-5, atol=1e-6), (a - b).abs().max()


def test_excp_layer():
    check("layer@0.9")


def test_excp_official():
    check("excp@0.5")   # within the reach of the 2.5 x median cap
    check("excp@0.95")  # beyond it: uncapped per-tensor rule


def test_frontier_schedule_and_buffer_release():
    """Single-pass frontier schedule matches requested rates and frees u/v buffers cleanly."""
    model, ref = build()
    sched = [0.4, 0.7, 0.85, 0.95]
    batches = global_batches(1)
    sel = DACPSelector(model, ref, Comm(local_only=True))
    seen = []
    sel.run(loss_fn(model), batches, sched[-1], KAPPA, "G", schedule=sched,
            on_round=lambda r, st: seen.append((r, sel.deleted(), st.target_deleted)))
    assert [r for r, _, _ in seen] == sched
    assert all(d == tgt for _, d, tgt in seen)
    assert all(s.u is None and s.v is None for s in sel.shards)


if __name__ == "__main__":
    test_no_dropout_and_midpoint()
    test_frontier_schedule_and_buffer_release()
    for v in sys.argv[1:] or ["G", "H", "H-plan", "H-mf", "H-pool2", "H-pool2m", "G-rho", "layer@0.9", "excp@0.5", "excp@0.95"]:
        check(v)
    print("PASS")
