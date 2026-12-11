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
from experiments.lib.dacp_dist import Comm, DACPSelector  # noqa: E402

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


def serial(variant, world, replicas=1):
    """Single-device selection; with replicas, each replica's model-group batch is one scoring batch."""
    model, ref = build()
    sel = DACPSelector(model, ref, Comm(local_only=True))
    rows = world // replicas * MB
    batches = [[x[r * rows:(r + 1) * rows] for x in rnd for r in range(replicas)] for rnd in global_batches(world)]
    sel.run(loss_fn(model), batches, RATE, KAPPA, variant)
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
    stats = sel.run(loss_fn(model), batches, RATE, KAPPA, variant)
    fp = sel.fingerprint()
    if rank == 0:
        out.put((fp, [(s.collectives, s.tie_steps) for s in stats]))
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
              "(collectives, tie steps) per round:", calls, flush=True)
        assert ref == got, (variant, world, replicas, ref, got)


def test_dacp_g():
    check("G")


def test_dacp_h():
    check("H")


if __name__ == "__main__":
    check("G")
    check("H")
    print("PASS")
