#!/bin/bash
# Long run on one A30: Pythia-410M pre-trained from a seeded random initialization on FineWeb-Edu.
# a30_pretrain_stage1.sh trains the first 2,000 updates once; every trajectory continues from that
# checkpoint for 10k updates of 8 x 1024 tokens (same learning rate, unseen batches), with failures
# at updates 2k/4k/6k/8k restored against the previous checkpoint (the stage-1 checkpoint for the
# first failure) at the deletion rate in the file longrun_rate (chosen with a30_longrun_rateprobe.sh),
# deterministic kernels, one trajectory per method. A method without a K x B spec scores in one
# round of 8 batches with kappa 3; DACP-H takes its gradient difference along the reset direction
# (eta = -0.5).
#   a30_longrun.sh METHODS [extra run_dacp_dist args]   e.g. none | dacp-g:16x16:k1 | excp,excp-official
set -e
cd /lihongliang/fangzl/dacp-dist
until [ -n "$RATE" ] || [ -f longrun_rate ]; do sleep 60; done
RATE=${RATE:-$(cat longrun_rate)}
PY=/lihongliang/zm/miniconda3/envs/fangzl/bin/python
m=$1; shift
name=$(echo "$m" | tr ':,' '__')
OUT=${OUT:-results/longrun}
mkdir -p "$OUT"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY -m torch.distributed.run ${LAUNCH:---standalone --nproc-per-node 1} experiments/scripts/run_dacp_dist.py \
  --model /lihongliang/fangzl/dacp-assets/data/models/pythia-410m-init-seed0 --checkpoint ckpt/p410m_scratch2000 \
  --tokens data/fineweb_pythia_train.bin --heldout-tokens data/fineweb_pythia_val.bin \
  --seq-len 1024 --micro-batch 8 --act-ckpt --param-dtype bf16-autocast --ref-dtype fp32 --lr 2e-4 --warmup 100 --data-offset 2000 \
  --deterministic --train-steps "${STEPS:-10000}" --failures "${FAILURES:-2000,4000,6000,8000}" --reference previous \
  --rates "$RATE" --methods "$m" --rounds 1 --batches 8 --kappa 3 --eta -0.5 \
  --eval-every "${EVAL_EVERY:-250}" --eval-batches 16 --log-every 50 "$@" --out "$OUT/longrun_$name.json"
