# Sharded DACP smoke tests (2026-12-11)

Pythia-410M on Alpaca tokens (seq 512, global batch 4) with
`experiments/scripts/run_dacp_dist.py` (FSDP2), A30 GPUs. Functional and numerical
checks of the sharded implementation, not paper results. The two-GPU runs span two
containers (a30-1 shared with another job, so their timings are not representative);
the GPU was also slowed during the first runs of the day (0.66 s per training step,
against 0.17 s later), so the early timings are inflated about 3x.

## Exactness of the sharded selection

200 steps in the run, 90% deletion, DACP-G 4 rounds x 4 batches, kappa 1, FP32.

| run | GPUs | kernels | DACP-G damage (mnat) | deleted entries that differ from `exact_d1` |
|---|---|---|---|---|
| exact_w1 / exact_w1b | 1 | default | 69.0 / 68.9 | rerun differs on 1,393,714 (kernel nondeterminism) |
| exact_d1 / exact_d2 | 1 | deterministic | 68.9 / 68.9 | 0 |
| exact_d_w2 | 2 | deterministic | 68.9 | 25,776 of 271,790,899 (summation order only) |
| exact_w2 | 2 | default | 68.9 | - |

ExCP masks are bit-identical between one and two GPUs. `tests/test_dacp_dist.py`
checks bit-exact agreement of the sharded and serial selections on CPU in float64
(FSDP2 with 2 and 4 ranks and HSDP with 2 replicas x 2 ranks, DACP-G and DACP-H,
including ties at the threshold).

## Scoring precision and the attention kernel (DACP-H)

The finite-difference HVP of DACP-H subtracts two gradients that differ by O(eta d).
Fixed checkpoint `ckpt/pythia410m_alpaca_200`, 84% deletion, 8 rounds x 8 batches,
kappa 2 (the matched setting of the paper's curvature comparison), 32 held-out batches.

| file | compute | scoring attention | DACP-G | DACP-H | ExCP |
|---|---|---|---|---|---|
| ckpt_matched_8x8 | BF16 | default (flash) | 30.1 | 45.4 | 41.0 |
| diag_eta1 (eta = 1) | BF16 | default | - | 29.7 | - |
| diag_ref32 (FP32 reference b) | BF16 | default | 30.3 | 45.8 | 37.5 |
| diag_det (deterministic) | BF16 | math | 26.9 | 23.5 | - |
| fix_bf16 | BF16 | math | 26.4 | 24.0 | - |
| fix_fp32math | FP32 | math | 26.0 | **17.4** | - |
| fix_autocast (BF16 training, FP32 scoring) | FP32 | math | 26.0 | **17.4** | - |
| fix_auto (G in BF16, H in FP32) | mixed | math | 26.1 | **17.4** | 37.0 |

Damage in millinats. With the default kernels the two gradients disagree by more than
the curvature signal and DACP-H falls behind DACP-G; with the math kernel and FP32
products DACP-H deletes with 33% less damage than DACP-G, while DACP-G itself barely
depends on the precision. Hence the defaults of the launcher: `--score-attn math`, and
under `--param-dtype bf16-autocast` DACP-H scores in FP32 and the first-order methods
in BF16 (`fix_auto`: Inshrinkerator 213.7 mnat). Selection times in `fix_auto`: DACP-G
20.3 s, DACP-H 94.3 s.

The earlier 90% runs (`smoke_pythia410m_1gpu`, FP32 with the default kernel: DACP-H 54.9,
DACP-G 69.0, ExCP 87.0) and `smoke_replay` (same configuration on another theta: DACP-H
96.9, DACP-G 75.7, ExCP 53.9) show how unstable DACP-H and the 4 x 4, kappa 1 setting are
under the default kernel; `ckpt_paper_setting` (16 x 16 shared, kappa 3, BF16, default
kernel) gives DACP-G 27.7/54.9, DACP-H 44.3/76.2, ExCP 47.7/96.4 at 85/90%.

## Long run with failures

`longrun_smoke`: 300 steps (FP32, default kernels), failures at steps 100 and 200, 90%
deletion, fixed (pretrained) reference, one trajectory per method, held-out loss every
100 steps (16 batches), checkpoint writes timed on local disk.

| method | damage at 100 / 200 (mnat) | held-out at 300 | compressed / full checkpoint |
|---|---|---|---|
| none | - | 2.0112 | - |
| DACP-G | 62.5 / 27.0 | 2.0252 | 546 MiB in 1.4-1.7 s / 1546 MiB in 4.5-4.9 s |
| DACP-H | 49.2 / 20.6 | 2.0260 | same sizes |
| ExCP | 78.1 / 32.4 | 2.0244 | same sizes |

The four trajectories already differ by up to 3 mnat in held-out loss before the first
failure: with the default kernels, rare nondeterministic reductions grow over training
(batch of 4 x 512 tokens). `longrun_det_check` repeats 100 steps with `--deterministic`:
three trajectories coincide exactly up to the failure. Long-run comparisons therefore
use deterministic kernels or several repetitions.

## E5 path

`e5_mini` (one A30) and `hsdp_mini` (HSDP, 2 replicas x 1 GPU across two containers):
BF16 autocast training, deterministic kernels, previous-checkpoint reference, DACP-H
scored in FP32, failures at steps 20/40 (15 in `hsdp_mini`). The trajectories coincide
exactly up to the first failure; DACP-H damage 41.9/13.2 mnat against DACP-G 45.8/13.6
(`e5_mini`), 39.1 against 42.9 (`hsdp_mini`).
