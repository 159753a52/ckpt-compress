# 10,000-Step Pre-training Long-Run Summary (6/6 Complete)

Pythia-410M from scratch on FineWeb-Edu (stage-1 step 2,000 -> +10,000 steps, 4 failures at steps 2k/4k/6k/8k, 70% deletion, `--reference previous`, `--deterministic`, NVIDIA A30 24GB).

All 6 trajectories match bit-for-bit prior to the first failure (`step 0: 5.4998`, `step 1,000: 5.2282`, `step 1,750: 5.0672`).


## 1. Immediate Restoration Damage at Each Failure (millinats) & Selection Time

| Method | Step 2,000 | Step 4,000 | Step 6,000 | Step 8,000 | Sum (4 failures) | Total sel. time | Wall time |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dacp-h:8x8:k2:mf` (`η=-0.5`, 64 passes) | +17.35 | +10.94 | +8.19 | -6.11 | **+30.37** | 931.3 s | 4.84 h |
| `dacp-g:16x16:k1` (256 passes) | +20.83 | +15.18 | +9.02 | -4.22 | **+40.82** | 1623.9 s | 5.01 h |
| `excp-official` (per-tensor, count-matched) | +135.45 | +83.82 | +34.04 | +2.32 | **+255.64** | 13.0 s | 4.59 h |
| `excp` (global `|d|`) | +228.37 | +211.30 | +161.10 | +133.29 | **+734.05** | 3.3 s | 4.56 h |
| `inshrinkerator` (`|g·θ|`) | +525.58 | +628.02 | +458.53 | +274.91 | **+1887.04** | 51.8 s | 4.57 h |

## 2. Held-Out Validation Loss Gap vs. Uncompressed `none` (millinats, 33 post-2k evals)

| Method | Step 2k | Step 4k | Step 6k | Step 8k | Step 9.75k | Step 10k Final | Final PPL Δ | Mean gap (33 pts) | Peak gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| No compression (`none`, raw nats) | 5.0225 | 4.7171 | 4.5656 | 4.4705 | 4.3960 | 4.4035 | 0.00% | 0.00 | 0.00 |
| `dacp-h:8x8:k2:mf` (`η=-0.5`, 64 passes) | +17.35 | +27.26 | +31.27 | +19.60 | +29.47 | **+30.11** | +3.06% | **+27.75** | +36.48 |
| `dacp-g:16x16:k1` (256 passes) | +20.83 | +31.24 | +32.68 | +21.76 | +29.96 | **+28.14** | +2.85% | **+27.79** | +35.53 |
| `excp-official` (per-tensor, count-matched) | +135.45 | +102.93 | +60.20 | +35.40 | +35.01 | **+36.02** | +3.67% | **+41.26** | +135.45 |
| `excp` (global `|d|`) | +228.37 | +227.56 | +185.13 | +163.90 | +37.74 | **+39.83** | +4.06% | **+52.98** | +228.37 |
| `inshrinkerator` (`|g·θ|`) | +525.58 | +677.23 | +539.24 | +375.90 | +115.96 | **+106.95** | +11.29% | **+160.29** | +677.23 |
