#!/bin/bash
# G against H at the long run's first failure (the stage-2 weights at update 2,000 saved by
# a30_longrun_rateprobe.sh, reference: the stage-1 checkpoint, the long run's scoring batches).
#   a30_longrun_hprobe.sh ETA METHODS [RATES]
set -e
cd /lihongliang/fangzl/dacp-dist
PY=/lihongliang/zm/miniconda3/envs/fangzl/bin/python
eta=$1; m=$2; rates=${3:-0.7}
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY -m torch.distributed.run --standalone --nproc-per-node 1 experiments/scripts/run_dacp_dist.py \
  --model ckpt/p410m_scratch2000 --checkpoint ckpt/p410m_s2_2000 \
  --tokens data/fineweb_pythia_train.bin --heldout-tokens data/fineweb_pythia_val.bin \
  --seq-len 1024 --micro-batch 8 --act-ckpt --param-dtype bf16-autocast --ref-dtype fp32 --deterministic \
  --score-offset 200000 --rates "$rates" --methods "$m" --rounds 1 --batches 8 --kappa 3 --eta "$eta" \
  --eval-batches 16 --out "results/longrun/hprobe_eta${eta}_$(echo "$m" | tr ':,' '__').json"
