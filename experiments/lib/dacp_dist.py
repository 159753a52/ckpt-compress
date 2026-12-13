"""Progressive DACP selection on the shards that training already holds.

Every eligible entry is owned by exactly one rank of the *count group* (the
model group of the paper; for FSDP full sharding this is the whole world).
Each rank keeps, for its own entries only, the reference ``b``, the residual
``d``, the keep mask and the running sums ``u`` and ``v`` of the per-batch
attributions. A scoring batch is one step of the model group, whose gradient
synchronization (FSDP reduce-scatter) averages its micro-batches. With several
replicas of the model group (HSDP built as FSDP within a node plus a replicate
group, ``Comm.replica_group``), each replica scores its own batches without
replica averaging and ``u``, ``v`` are summed over replicas once per round, so
a round with B steps on R replicas has B*R per-batch attributions.

Selection never gathers scores. The global threshold of each round is found
by bisection over the bit pattern of the float32 scores, with one all-reduce
of a single int64 count per step; ties at the threshold are broken by global
index ``(parameter order, flat index)`` with a second bisection over that key.
The result equals the single-device selection on the same global batches.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import math
import time
from typing import Callable, Iterable, Optional, Sequence

import torch
import torch.distributed as dist

try:  # torch >= 2.4
    from torch.distributed.tensor import DTensor
    from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
except ImportError:  # pragma: no cover
    DTensor = ()  # type: ignore
    compute_local_shape_and_global_offset = None  # type: ignore

INF_BITS = 0x7F800000  # bit pattern of +inf; finite non-negative float32 scores lie below it
KEY_SHIFT = 40         # global key = parameter order << 40 | flat index (flat index < 2**40)


def local(t: torch.Tensor) -> torch.Tensor:
    return t.to_local() if isinstance(t, DTensor) else t


def global_offset(t: torch.Tensor) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Global shape and the global offset of this rank's local block."""
    if isinstance(t, DTensor):
        shape, offset = compute_local_shape_and_global_offset(t.shape, t.device_mesh, t.placements)
        assert tuple(shape) == tuple(t.to_local().shape)
        return tuple(t.shape), tuple(offset)
    return tuple(t.shape), (0,) * t.dim()


def default_eligible(name: str, p: torch.Tensor) -> bool:
    """Transformer layer weight matrices: attention and feed-forward projections."""
    if p.dim() != 2 or not name.endswith("weight"):
        return False
    parts = name.split(".")
    in_layers = any(x in ("layers", "h", "layer", "blocks") for x in parts)
    excluded = any(x in name for x in ("embed", "wte", "wpe", "lm_head", "embed_out", "norm", "ln_"))
    return in_layers and not excluded


@contextmanager
def no_dropout(model: torch.nn.Module):
    """Disable dropout during scoring without clearing train() on gradient-checkpointing
    submodules, so HuggingFace --act-ckpt stays active."""
    saved_train = []
    saved_p = []
    saved_ad = []
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout) and m.p != 0.0:
            saved_p.append((m, m.p))
            m.p = 0.0
        if isinstance(getattr(m, "attention_dropout", None), (int, float)) and m.attention_dropout != 0.0:
            saved_ad.append((m, m.attention_dropout))
            m.attention_dropout = 0.0
        if m.training and not getattr(m, "gradient_checkpointing", False):
            # Non-recursive: m.eval() would clear training on gradient_checkpointing children.
            saved_train.append(m)
            m.training = False
    try:
        yield
    finally:
        for m, p in saved_p:
            m.p = p
        for m, ad in saved_ad:
            m.attention_dropout = ad
        for m in saved_train:
            m.training = True


@dataclass
class Shard:
    name: str
    order: int
    param: torch.nn.Parameter
    b: torch.Tensor
    d: torch.Tensor
    keep: torch.Tensor
    gshape: tuple
    goffset: tuple
    u: Optional[torch.Tensor] = None
    v: Optional[torch.Tensor] = None
    g1: Optional[torch.Tensor] = None

    def flat_index(self, local_idx: torch.Tensor) -> torch.Tensor:
        """Global flat indices of local 2-D positions (rows, cols) given as a [n, 2] tensor."""
        rows = local_idx[:, 0] + self.goffset[0]
        cols = local_idx[:, 1] + self.goffset[1]
        return rows * self.gshape[1] + cols


@dataclass
class Comm:
    count_group: Optional[object] = None   # process group partitioning the entries; None = world
    local_only: bool = False               # every rank holds every entry (single device or DDP)
    replica_group: Optional[object] = None  # ranks holding the same shard in other replicas (HSDP)
    calls: int = 0
    seconds: float = 0.0
    scalar_bytes: int = 0
    replica_calls: int = 0
    replica_seconds: float = 0.0
    replica_bytes: int = 0

    def _sync(self, device) -> None:
        if isinstance(device, torch.device) and device.type == "cuda":
            torch.cuda.synchronize(device)

    def replica_sum(self, ts: Sequence[torch.Tensor]) -> int:
        """Sum tensors over replicas in place (one flat all-reduce); returns the replica count."""
        if self.replica_group is None:
            return 1
        flat = torch.cat([x.flatten() for x in ts])
        self._sync(flat.device)
        t0 = time.perf_counter()
        dist.all_reduce(flat, group=self.replica_group)
        self._sync(flat.device)
        self.replica_seconds += time.perf_counter() - t0
        self.replica_calls += 1
        self.replica_bytes += flat.numel() * flat.element_size()
        o = 0
        for x in ts:
            x.copy_(flat[o:o + x.numel()].view_as(x))
            o += x.numel()
        del flat
        return dist.get_world_size(self.replica_group)

    def sum_int(self, x: int, device) -> int:
        if self.local_only or not dist.is_initialized():
            return int(x)
        self._sync(device)
        t0 = time.perf_counter()
        t = torch.tensor([x], dtype=torch.int64, device=device)
        dist.all_reduce(t, group=self.count_group)
        val = int(t.item())
        self.calls += 1
        self.seconds += time.perf_counter() - t0
        self.scalar_bytes += 8
        return val

    def sum_float(self, x: float, device) -> float:
        if self.local_only or not dist.is_initialized():
            return float(x)
        self._sync(device)
        t0 = time.perf_counter()
        t = torch.tensor([x], dtype=torch.float64, device=device)
        dist.all_reduce(t, group=self.count_group)
        val = float(t.item())
        self.calls += 1
        self.seconds += time.perf_counter() - t0
        self.scalar_bytes += 8
        return val

    def sum_vec(self, xs: Sequence[int], device) -> list[int]:
        if self.local_only or not dist.is_initialized():
            return [int(x) for x in xs]
        self._sync(device)
        t0 = time.perf_counter()
        t = torch.tensor(list(xs), dtype=torch.int64, device=device)
        dist.all_reduce(t, group=self.count_group)
        vals = [int(x) for x in t.tolist()]
        self.calls += 1
        self.seconds += time.perf_counter() - t0
        self.scalar_bytes += 8 * len(xs)
        return vals


@dataclass
class RoundStats:
    round: int
    target_deleted: int
    scoring_seconds: float = 0.0
    selection_seconds: float = 0.0
    restore_seconds: float = 0.0
    bisection_steps: int = 0
    tie_steps: int = 0
    collectives: int = 0
    predicted_change: float = 0.0  # sum of signed mean attributions of this round's deletions


class DACPSelector:
    """Holds the local shards and runs progressive rescoring with the variance penalty."""

    def __init__(self, model: torch.nn.Module, reference,
                 comm: Comm, eligible: Callable[[str, torch.Tensor], bool] = default_eligible,
                 ref_dtype: torch.dtype = torch.float32):
        self.model, self.comm = model, comm
        self.shards: list[Shard] = []
        order = 0
        with torch.no_grad():
            for name, p in model.named_parameters():
                if not eligible(name, p):
                    continue
                gshape, goff = global_offset(p)
                lp = local(p)
                slices = tuple(slice(o, o + s) for o, s in zip(goff, lp.shape))
                if callable(reference):          # lazy loader: reference(name, slices) -> local block
                    ref = reference(name, slices)
                else:
                    ref = reference[name]
                    ref = local(ref) if isinstance(ref, DTensor) else ref[slices]
                b = ref.to(lp.device, ref_dtype).clone()   # bf16 is lossless for a bf16 pretrained reference
                d = lp.detach().float() - b.float()
                self.shards.append(Shard(name, order, p, b, d, torch.ones_like(lp, dtype=torch.bool),
                                         gshape, goff))
                order += 1
        assert self.shards, "no eligible parameters"
        self.device = self.shards[0].d.device
        self.n_total = self.comm.sum_int(sum(s.d.numel() for s in self.shards), self.device)

    # ---------------------------------------------------------------- weights
    @torch.no_grad()
    def restore(self, perturb: float = 0.0, along: Optional[list[torch.Tensor]] = None) -> None:
        """Set the model to b + keep*d (+ perturb * keep*d, or perturb * along*d, for the
        finite-difference HVP)."""
        for i, s in enumerate(self.shards):
            kd = s.d * s.keep
            if perturb == 0.0:
                w = s.b.float() + kd
            elif along is None:
                w = s.b.float() + (1.0 + perturb) * kd
            else:
                w = s.b.float() + kd + perturb * (s.d * along[i])
            local(s.param).copy_(w.to(local(s.param).dtype))

    @torch.no_grad()
    def refresh(self) -> None:
        """Take the current weights as the new checkpoint: d = theta - b, nothing deleted."""
        for s in self.shards:
            s.d.copy_(local(s.param).detach().float() - s.b.float())
            s.keep.fill_(True)

    @torch.no_grad()
    def rebase(self) -> None:
        """Previous-checkpoint reference: the restored checkpoint becomes the next reference."""
        for s in self.shards:
            s.b.copy_((s.b.float() + s.d * s.keep).to(s.b.dtype))
            s.d.zero_()
            s.keep.fill_(True)

    def deleted(self) -> int:
        return self.comm.sum_int(sum(int((~s.keep).sum()) for s in self.shards), self.device)

    # ---------------------------------------------------------------- scoring
    def _local_grads(self) -> list[torch.Tensor]:
        out = []
        for s in self.shards:
            g = s.param.grad
            if g is None:
                out.append(torch.zeros_like(s.d))
            else:
                out.append(local(g).detach().float())
        return out

    def score_round(self, loss_fn: Callable[[object], torch.Tensor], batches: Iterable[object],
                    variant: str = "G", eta: float = 0.1,
                    plan: Optional[list[torch.Tensor]] = None,
                    h_scale: float = 1.0) -> int:
        """Accumulate u, v over the batches at the current (partially restored) model. For H, the
        HVP runs along h_scale * d_S (or h_scale * d_E if a tentative/pool mask is given).
        At eta == -0.5 the first gradient cancels identically (c = -d * g(theta - 0.5*h_scale*d_dir)),
        saving one backward pass per batch."""
        for s in self.shards:
            s.u = torch.zeros_like(s.d)
            s.v = torch.zeros_like(s.d)
        n = 0
        midpoint_only = (variant == "H" and eta == -0.5)
        with no_dropout(self.model):
            if midpoint_only:
                self.restore(perturb=eta * h_scale, along=plan)
            try:
                for batch in batches:
                    if midpoint_only or variant != "H":
                        self.model.zero_grad(set_to_none=True)
                        loss_fn(batch).backward()
                        with torch.no_grad():
                            for s in self.shards:
                                g = s.param.grad
                                if g is not None:
                                    c = -local(g).detach().float() * s.d
                                    s.u.add_(c)
                                    s.v.add_(c * c)
                                    del c
                                    s.param.grad = None
                    else:
                        self.model.zero_grad(set_to_none=True)
                        loss_fn(batch).backward()
                        grads = self._local_grads()
                        self.model.zero_grad(set_to_none=True)
                        # finite-difference HVP along v = h_scale * d_S (or h_scale * d_E):
                        # H v ~ (g(theta + eta v) - g) / eta
                        self.restore(perturb=eta * h_scale, along=plan)
                        loss_fn(batch).backward()
                        self.restore()
                        with torch.no_grad():
                            for g, s in zip(grads, self.shards):
                                g2 = local(s.param.grad).detach().float() if s.param.grad is not None else torch.zeros_like(s.d)
                                c = -g * s.d + 0.5 * s.d * (g2 - g) / eta
                                s.u.add_(c)
                                s.v.add_(c * c)
                                del c, g2
                                s.param.grad = None
                        del grads
                    n += 1
            finally:
                if midpoint_only:
                    self.restore()
        self.model.zero_grad(set_to_none=True)
        # per-batch attributions of every replica enter u, v: two weight-sized all-reduces
        with torch.no_grad():
            r = self.comm.replica_sum([s.u for s in self.shards])
            self.comm.replica_sum([s.v for s in self.shards])
        return n * r

    @torch.no_grad()
    def scores(self, n_batches: int, kappa: float) -> list[torch.Tensor]:
        out = []
        for s in self.shards:
            mean = s.u / n_batches
            sc = mean.abs()
            if kappa > 0 and n_batches >= 2:
                var = ((s.v - s.u * mean) / (n_batches - 1)).clamp_min(0)
                sc = sc + kappa * var.sqrt() / math.sqrt(n_batches)
            out.append(sc)
        return out

    # ---------------------------------------------------------------- selection
    @torch.no_grad()
    def select(self, scores: list[torch.Tensor], target_deleted: int, stats: RoundStats,
               mean_attr: Optional[list[torch.Tensor]] = None,
               restrict: Optional[list[torch.Tensor]] = None,
               u_scale: Optional[float] = None) -> None:
        """Delete survivors in ascending score order until target_deleted entries are deleted overall."""
        calls0 = self.comm.calls
        already = self.deleted()
        need = target_deleted - already
        if need <= 0:
            return
        bits = []
        for i, (sc, s) in enumerate(zip(scores, self.shards)):
            x = (sc.float().clamp_min(0) + 0.0).nan_to_num(nan=float("inf"), posinf=float("inf")).contiguous().view(torch.int32)
            avail = s.keep if restrict is None else (s.keep & restrict[i])
            bits.append(torch.where(avail, x, torch.full_like(x, torch.iinfo(torch.int32).max)))

        def count_le(t: int) -> int:
            return self.comm.sum_int(sum(int((b <= t).sum()) for b in bits), self.device)

        lo, hi, lo_count = -1, INF_BITS, 0
        survivors = self.n_total - already
        assert need <= survivors
        while hi - lo > 1:
            mid = (lo + hi) // 2
            c = count_le(mid)
            stats.bisection_steps += 1
            if c >= need:
                hi = mid
            else:
                lo, lo_count = mid, c
        tau = hi
        need_ties = need - lo_count

        # ties at tau, ordered by global key
        tied_keys = []
        for b, s in zip(bits, self.shards):
            pos = (b == tau).nonzero()
            tied_keys.append((s.order << KEY_SHIFT) + s.flat_index(pos) if pos.numel() else
                             torch.empty(0, dtype=torch.int64, device=b.device))
        n_tied = self.comm.sum_int(sum(k.numel() for k in tied_keys), self.device)
        assert need_ties <= n_tied
        if need_ties == n_tied:
            kmax = (1 << 62)
        else:
            klo, khi = -1, (len(self.shards) << KEY_SHIFT)
            while khi - klo > 1:
                mid = (klo + khi) // 2
                c = self.comm.sum_int(sum(int((k <= mid).sum()) for k in tied_keys), self.device)
                stats.tie_steps += 1
                if c >= need_ties:
                    khi = mid
                else:
                    klo = mid
            kmax = khi

        predicted = 0.0
        for b, s, k in zip(bits, self.shards, tied_keys):
            drop = b < tau
            pos = (b == tau).nonzero()
            if pos.numel():
                sel = pos[k <= kmax]
                drop[sel[:, 0], sel[:, 1]] = True
            if mean_attr is not None:
                predicted += float(mean_attr[s.order][drop].sum())
            elif u_scale is not None and s.u is not None:
                predicted += float(s.u[drop].sum()) * u_scale
            s.keep &= ~drop
        stats.predicted_change = self.comm_sum_float(predicted)
        got = self.deleted()
        assert got == target_deleted, (got, target_deleted)
        stats.collectives += self.comm.calls - calls0

    def comm_sum_float(self, x: float) -> float:
        return self.comm.sum_float(x, self.device)

    # ---------------------------------------------------------------- official ExCP rule
    @torch.no_grad()
    def medians(self, values: Sequence[torch.Tensor]) -> list[float]:
        """Lower median (torch.median) of each parameter's non-negative values over the count group."""
        return self.order_stats(values, [(math.prod(s.gshape) - 1) // 2 + 1 for s in self.shards])

    @torch.no_grad()
    def excp_layer_scores(self, rate: float) -> list[torch.Tensor]:
        """Per-tensor magnitude rule with one deletion rate in every tensor: |d| / q_t, where q_t is the
        floor(rate * n_t)-th smallest |d| of tensor t, so the common threshold 1 deletes floor(rate * n_t)
        entries of every tensor (up to ties)."""
        need = [max(1, math.floor(rate * math.prod(s.gshape))) for s in self.shards]
        q = self.order_stats([s.d.abs() for s in self.shards], need)
        out = []
        for s, qt in zip(self.shards, q):
            a = s.d.abs()
            out.append(a / qt if qt > 0 else torch.where(a == 0, torch.zeros_like(a), torch.full_like(a, float("inf"))))
        return out

    @torch.no_grad()
    def order_stats(self, values: Sequence[torch.Tensor], need: Sequence[int]) -> list[float]:
        """need[t]-th smallest of each parameter's non-negative values over the count group,
        by bisection over float32 bit patterns with one vector all-reduce per step."""
        bits = [(v.float().clamp_min(0) + 0.0).contiguous().view(torch.int32) for v in values]
        lo, hi = [-1] * len(bits), [INF_BITS] * len(bits)
        while any(h - l > 1 for l, h in zip(lo, hi)):
            mid = [(l + h) // 2 for l, h in zip(lo, hi)]
            cnt = self.comm.sum_vec([int((b <= m).sum()) for b, m in zip(bits, mid)], self.device)
            for i, (c, m) in enumerate(zip(cnt, mid)):
                if hi[i] - lo[i] > 1:
                    if c >= need[i]:
                        hi[i] = m
                    else:
                        lo[i] = m
        return [float(torch.tensor(h, dtype=torch.int32).view(torch.float32)) for h in hi]

    @torch.no_grad()
    def excp_official_scores(self, vbar: Sequence[float], target: int, cap: float = 2.5,
                             native_alpha: float = 5e-5) -> tuple[list[torch.Tensor], dict]:
        """Scores of the official ExCP weight rule (compress_pythia.py): per tensor t it deletes
        |d| <= median_t(|d|) * min(cap, alpha / sqrt(mean_t(exp_avg_sq))). alpha is bisected so that
        the rule deletes at least ``target`` entries; the scores |d| / (median_t * factor_t(alpha))
        then delete exactly ``target`` through the common global threshold. Beyond the reach of the
        cap the factor is left uncapped, i.e. scores |d| * sqrt(mean_t v) / median_t."""
        med = self.medians([s.d.abs() for s in self.shards])

        def factors(alpha):
            return [min(cap, alpha / math.sqrt(v)) if v > 0 else cap for v in vbar]

        def count(alpha):
            f = factors(alpha)
            return self.comm.sum_int(sum(int((s.d.abs() <= m * fi).sum())
                                         for s, m, fi in zip(self.shards, med, f)), self.device)

        reach = count(float("inf"))
        info = {"medians_zero": sum(m == 0 for m in med), "capped_reach": reach / self.n_total,
                "native_alpha": native_alpha, "native_rate": count(native_alpha) / self.n_total}
        if target <= reach:
            lo, hi = math.log(1e-12), math.log(1e3)
            if count(math.exp(lo)) >= target:
                hi = lo
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                if count(math.exp(mid)) >= target:
                    hi = mid
                else:
                    lo = mid
            alpha = math.exp(hi)
            den = [m * fi for m, fi in zip(med, factors(alpha))]
            info.update(alpha=alpha, uncapped=False, cap_active=sum(fi == cap for fi in factors(alpha)))
        else:
            den = [m / math.sqrt(v) if v > 0 else m for m, v in zip(med, vbar)]
            info.update(alpha=None, uncapped=True)
        scores = []
        for s, dn in zip(self.shards, den):
            a = s.d.abs()
            if dn > 0:
                scores.append(a / dn)
            else:
                scores.append(torch.where(a == 0, torch.zeros_like(a), torch.full_like(a, float("inf"))))
        return scores, info

    def clear_buffers(self) -> None:
        """Release temporary per-round accumulation buffers (u, v) to avoid holding ~2x FP32 weights."""
        for s in self.shards:
            s.u = None
            s.v = None

    # ---------------------------------------------------------------- driver
    def run(self, loss_fn, batches_per_round: Sequence[Sequence[object]], rate: float, kappa: float,
            variant: str = "G", eta: float = 0.1, sync: Callable[[], None] = lambda: None,
            rho: float = 0.0, h_dir: str = "survivors",
            schedule: Optional[Sequence[float]] = None,
            on_round: Optional[Callable[[float, RoundStats], None]] = None) -> list[RoundStats]:
        """h_dir 'plan': before each DACP-H round, a first-order pass over the round's batches picks
        the round's tentative deletions E, and the HVP runs along d_E instead of all survivors, so
        that the shares of E sum to its second-order damage (one more gradient per batch).

        When ``schedule`` is given (monotone target deletion rates, one per round), round k targets
        ``schedule[k-1]`` instead of the default geometric schedule, and ``on_round(rate_k, stats)``
        is invoked after restoring at the end of each round."""
        K = len(batches_per_round)
        if schedule is not None:
            assert len(schedule) == K, (len(schedule), K)
        out = []
        try:
            for k in range(1, K + 1):
                r_k = schedule[k - 1] if schedule is not None else (rate if k == K else 1.0 - (1.0 - rate) ** (k / K))
                st = RoundStats(round=k, target_deleted=int(math.floor(r_k * self.n_total)))
                t0 = time.perf_counter()
                self.restore()
                sync()
                st.restore_seconds = time.perf_counter() - t0
                t0 = time.perf_counter()
                plan = None
                restrict = None
                h_scale = 1.0
                if variant == "H" and h_dir == "mf":
                    already = self.deleted()
                    survivors = self.n_total - already
                    h_scale = (st.target_deleted - already) / max(survivors, 1)
                elif variant == "H" and (h_dir == "plan" or h_dir.startswith("pool")):
                    n0 = self.score_round(loss_fn, batches_per_round[k - 1], "G")
                    sc0 = self.scores(n0, kappa)
                    self.clear_buffers()
                    keep0 = [s.keep.clone() for s in self.shards]
                    if h_dir == "plan":
                        cand_target = st.target_deleted
                    else:
                        tag = h_dir[4:]
                        mf_pool = tag.endswith("m")
                        beta = float(tag.rstrip("m") or "2")
                        already = self.deleted()
                        m_k = st.target_deleted - already
                        cand_target = min(self.n_total, already + int(math.ceil(beta * m_k)))
                        if mf_pool:
                            h_scale = m_k / max(cand_target - already, 1)
                    tentative = RoundStats(round=k, target_deleted=cand_target)
                    self.select(sc0, cand_target, tentative)
                    plan = [k0 & ~s.keep for k0, s in zip(keep0, self.shards)]
                    if h_dir.startswith("pool"):
                        restrict = plan
                    for k0, s in zip(keep0, self.shards):
                        s.keep.copy_(k0)
                    st.collectives += tentative.collectives
                    del sc0, keep0
                nb = self.score_round(loss_fn, batches_per_round[k - 1], variant, eta, plan, h_scale=h_scale)
                del plan
                sync()
                st.scoring_seconds = time.perf_counter() - t0
                t0 = time.perf_counter()
                sc = self.scores(nb, kappa)
                for s in self.shards:
                    s.v = None  # free v before select() allocates bits/tied_keys
                if rho > 0:
                    # magnitude term of DACP-G_rho: rho * gamma * d^2, gamma = sum of scores / sum of d^2 over survivors
                    num = self.comm_sum_float(sum(float(x[s.keep].double().sum()) for x, s in zip(sc, self.shards)))
                    den = self.comm_sum_float(sum(float(s.d[s.keep].double().square().sum()) for s in self.shards))
                    gamma = num / den if den > 0 else 0.0
                    sc = [x + (rho * gamma) * s.d * s.d for x, s in zip(sc, self.shards)]
                self.select(sc, st.target_deleted, st, u_scale=1.0 / nb, restrict=restrict)
                for s in self.shards:
                    s.u = None  # free u before next round or downstream methods
                sync()
                st.selection_seconds = time.perf_counter() - t0
                del sc, restrict
                out.append(st)
                if on_round is not None:
                    self.restore()
                    on_round(r_k, st)
            self.restore()
        finally:
            self.clear_buffers()
        return out

    def state_bytes(self) -> int:
        """Bytes of DACP state held on this rank (b, d, keep, u, v)."""
        n = 0
        for s in self.shards:
            n += s.b.numel() * s.b.element_size() + s.d.numel() * 4 + s.keep.numel()
            n += 2 * s.d.numel() * 4
        return n

    # ---------------------------------------------------------------- identity
    @torch.no_grad()
    def fingerprint(self) -> dict:
        """Order-independent digest of the deleted set: count and two modular key sums."""
        p = 2147483647
        cnt, s1, s2 = 0, 0, 0
        for s in self.shards:
            pos = (~s.keep).nonzero()
            if not pos.numel():
                continue
            key = ((s.order << KEY_SHIFT) + s.flat_index(pos)) % p
            cnt += key.numel()
            s1 = (s1 + int((key % p).sum() % p)) % p
            s2 = (s2 + int(((key * key) % p).sum() % p)) % p
        c, a, b = self.comm.sum_vec([cnt, s1, s2], self.device)
        return {"deleted": c, "key_sum": a % p, "key_sq_sum": b % p}
