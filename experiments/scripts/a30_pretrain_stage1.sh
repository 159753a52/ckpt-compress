#!/bin/bash
# Stage 1 of the long run: pre-train Pythia-410M from a seeded random initialization
# (pythia-410m-init-seed0, transformers initialization with torch seed 0) on FineWeb-Edu for 2,000
# updates of 8 x 1024 tokens, peak learning rate 2e-4 after 500 warm-up updates, and save the
# checkpoint that every long-run trajectory starts from.
set -e
cd /lihongliang/fangzl/dacp-dist
PY=/lihongliang/zm/miniconda3/envs/fangzl/bin/python
M=/lihongliang/fangzl/dacp-assets/data/models/pythia-410m-init-seed0
mkdir -p results/longrun
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY -m torch.distributed.run --standalone --nproc-per-node 1 experiments/scripts/run_dacp_dist.py \
  --model $M --tokens data/fineweb_pythia_train.bin --heldout-tokens data/fineweb_pythia_val.bin \
  --seq-len 1024 --micro-batch 8 --act-ckpt --param-dtype bf16-autocast --ref-dtype fp32 --lr 2e-4 --warmup 500 \
  --deterministic --train-steps 2000 --save-theta ckpt/p410m_scratch2000 --rates 0.9 --methods excp \
  --eval-batches 16 --log-every 50 --out results/longrun/stage1.json
cp $M/config.json ckpt/p410m_scratch2000/
