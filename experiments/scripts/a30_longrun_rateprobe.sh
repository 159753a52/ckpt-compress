#!/bin/bash
# Deletion-rate probe for the long run: repeats the first 2,000 stage-2 updates of a30_longrun.sh,
# saves the weights, and scores every method at several rates against the stage-1 checkpoint with
# the scoring batches of the long run's first failure (offset 100,000 x 2,000).
set -e
cd /lihongliang/fangzl/dacp-dist
PY=/lihongliang/zm/miniconda3/envs/fangzl/bin/python
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY -m torch.distributed.run --standalone --nproc-per-node 1 experiments/scripts/run_dacp_dist.py \
  --model ckpt/p410m_scratch2000 \
  --tokens data/fineweb_pythia_train.bin --heldout-tokens data/fineweb_pythia_val.bin \
  --seq-len 1024 --micro-batch 8 --act-ckpt --param-dtype bf16-autocast --ref-dtype fp32 --lr 2e-4 --warmup 100 --data-offset 2000 \
  --deterministic --train-steps 2000 --save-theta ckpt/p410m_s2_2000 --score-offset 200000 \
  --rates "${RATES:-0.5,0.7,0.8,0.9}" --methods "${METHODS:-excp,excp-official,inshrinkerator,dacp-g:16x16:k1,dacp-h:8x8:k2}" \
  --rounds 1 --batches 8 --kappa 3 --eta -0.5 --eval-batches 16 --log-every 250 --out results/longrun/rateprobe_2000.json
cp ckpt/p410m_scratch2000/config.json ckpt/p410m_s2_2000/
