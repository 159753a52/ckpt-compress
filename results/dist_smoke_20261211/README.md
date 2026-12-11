# Sharded DACP smoke tests (2026-12-11)

Pythia-410M fine-tuned 200 steps on Alpaca (seq 512, global batch 4, FP32), then
DACP-G/DACP-H (4 rounds x 4 global steps, kappa 1), ExCP and Inshrinkerator at 90%
deletion with `experiments/scripts/run_dacp_dist.py` (FSDP2). A30 GPUs; the two-GPU
runs span two containers (a30-1 shared with another job, so their timings are not
representative).

| run | GPUs | kernels | DACP-G damage (mnat) | deleted entries that differ from `exact_d1` |
|---|---|---|---|---|
| exact_w1 / exact_w1b | 1 | default | 69.0 / 68.9 | rerun differs on 1,393,714 (kernel nondeterminism) |
| exact_d1 / exact_d2 | 1 | deterministic | 68.9 / 68.9 | 0 |
| exact_d_w2 | 2 | deterministic | 68.9 | 25,776 of 271,790,899 (summation order only) |
| exact_w2 | 2 | default | 68.9 | - |

ExCP masks are bit-identical between one and two GPUs. `tests/test_dacp_dist.py`
checks bit-exact agreement of the sharded and serial selections on CPU in float64
(FSDP2 with 2 and 4 ranks, DACP-G and DACP-H, including ties at the threshold).
