#!/usr/bin/env bash
# Sharded DACP experiments on two nodes with eight GPUs each.
#
# Run the same command on both nodes, e.g.
#   NODE_RANK=0 MASTER_ADDR=10.0.0.1 bash experiments/scripts/dist_2x8.sh e2
#   NODE_RANK=1 MASTER_ADDR=10.0.0.1 bash experiments/scripts/dist_2x8.sh e2
# Single-node steps (NNODES=1) run on node 0 only.
#
#   prep  tokenize the corpus (node 0, CPU)
#   e1    exactness: the same selection on 1, 8 and 16 GPUs (1.5B model, deterministic kernels)
#   e2    scaling: 7B on 8 GPUs, 16 GPUs (full sharding), 16 GPUs (2 replicas x 8); 32B on 16 GPUs
#   e3    overhead: selection time and checkpoint write time against the training step (7B)
#   e4    quality: DACP-G, ExCP, Inshrinkerator at 90/95/98%; DACP-G vs DACP-H at matched rounds
#   e5    long runs: 10k steps of 7B with four failures, one trajectory per method
#
# Precision: training in BF16 (autocast over FP32 FSDP parameters); the first-order scores in
# BF16; DACP-H scores in FP32 with the math attention kernel, since its finite-difference HVP
# subtracts two gradients that differ by O(eta d) (results/dist_smoke_20261211/README.md).
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
PY=${PY:-python}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-29500}
GPUS=${GPUS:-8}
M15=${M15:-/models/Qwen2.5-1.5B}
M7=${M7:-/models/Qwen2.5-7B}
M32=${M32:-/models/DeepSeek-R1-Distill-Qwen-32B}
DATA=${DATA:-$ROOT/data/fineweb_edu_qwen.bin}
OUT=${OUT:-$ROOT/results/dist_2x8}
CK=${CK:-$ROOT/ckpt}
WRITE_DIR=${WRITE_DIR:-/shared/dacp_ckpt_write}   # on the storage used for real checkpoints
mkdir -p "$OUT" "$CK"

run() {  # run NNODES args...
  local nn=$1; shift
  if [[ $nn == 1 && $NODE_RANK != 0 ]]; then return 0; fi
  $PY -m torch.distributed.run --nnodes "$nn" --nproc-per-node "${NPROC:-$GPUS}" \
      --node-rank "$([[ $nn == 1 ]] && echo 0 || echo "$NODE_RANK")" \
      --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" \
      "$ROOT/experiments/scripts/run_dacp_dist.py" --tokens "$DATA" "$@"
}

COMMON="--seq-len 4096 --micro-batch 1 --act-ckpt --param-dtype bf16-autocast --warmup 50 --lr 1e-5"
G16="--rounds 16 --batches 16 --shared-batches --kappa 3"   # DACP-G default of the paper
M8="--rounds 8 --batches 8 --kappa 2"                       # matched G/H comparison of the paper

case ${1:-} in
prep)
  [[ $NODE_RANK == 0 ]] || exit 0
  $PY "$ROOT/experiments/scripts/prepare_tokens.py" --tokenizer "$M7" \
      --hf HuggingFaceFW/fineweb-edu --hf-config sample-10BT --tokens 1.2e9 --out "$DATA"
  ;;
e1)
  # theta: 300 fine-tuning steps of the 1.5B model on 8 GPUs, saved once and reused
  run 1 --model "$M15" $COMMON --param-dtype fp32 --train-steps 300 --rates 0.9 --methods excp \
      --save-theta "$CK/q15_300" --out "$OUT/e1_theta.json"
  cp "$M15/config.json" "$CK/q15_300/"
  # same 16 global sequences of 512 tokens per step on 1, 8 and 16 GPUs
  for n in 1 8; do
    NPROC=$n run 1 --model "$M15" --checkpoint "$CK/q15_300" $COMMON --param-dtype fp32 --deterministic \
        --seq-len 512 --micro-batch $((16 / n)) --rounds 4 --batches 4 --rates 0.9,0.98 --methods dacp-g,dacp-h,excp \
        --save-masks "$OUT/e1_masks_$n" --out "$OUT/e1_w$n.json"
  done
  run 2 --model "$M15" --checkpoint "$CK/q15_300" $COMMON --param-dtype fp32 --deterministic \
      --seq-len 512 --micro-batch 1 --rounds 4 --batches 4 --rates 0.9,0.98 --methods dacp-g,dacp-h,excp \
      --save-masks "$OUT/e1_masks_16" --out "$OUT/e1_w16.json"
  ;;
e2)
  # one 7B theta (200 steps on 16 GPUs), then the same selections on 8, 16 and 2 x 8 GPUs
  run 2 --model "$M7" $COMMON --train-steps 200 --save-theta "$CK/q7_200" --rates 0.9 \
      --methods dacp-g,excp,inshrinkerator $G16 --out "$OUT/e2_q7_16gpu_full.json"
  cp "$M7/config.json" "$CK/q7_200/"
  T="--model $M7 --checkpoint $CK/q7_200 $COMMON --rates 0.9"
  run 1 $T --methods dacp-g,excp,inshrinkerator $G16 --out "$OUT/e2_q7_8gpu.json"
  run 2 $T --shard hybrid --rounds 16 --batches 8 --shared-batches --kappa 3 \
      --methods dacp-g,excp,inshrinkerator --out "$OUT/e2_q7_16gpu_hsdp.json"
  # DACP-H cost per round (FP32 scoring) on 8 and 16 GPUs
  run 1 $T --methods dacp-h --rounds 4 --batches 4 --kappa 2 --out "$OUT/e2_q7_8gpu_h.json"
  run 2 $T --methods dacp-h --rounds 4 --batches 4 --kappa 2 --out "$OUT/e2_q7_16gpu_h.json"
  run 2 --model "$M32" $COMMON --seq-len 2048 --train-steps 100 --drop-optimizer --rounds 10 --batches 8 \
      --shared-batches --kappa 3 --rates 0.9 --methods dacp-g,excp --out "$OUT/e2_q32_16gpu.json"
  ;;
e3)
  # one 7B theta (1000 steps on 16 GPUs; its log gives the training step time), saved for e4;
  # selection and checkpoint writing at three scoring budgets
  run 2 --model "$M7" $COMMON --train-steps 1000 --save-theta "$CK/q7_1000" --rates 0.9 --methods dacp-g,excp \
      --rounds 1 --batches 16 --kappa 3 --write-dir "$WRITE_DIR" --out "$OUT/e3_q7_K1_B16.json"
  cp "$M7/config.json" "$CK/q7_1000/"
  for kb in "4 4" "16 16"; do
    set -- $kb
    run 2 --model "$M7" --checkpoint "$CK/q7_1000" $COMMON --rates 0.9 --methods dacp-g \
        --rounds "$1" --batches "$2" --shared-batches --kappa 3 --write-dir "$WRITE_DIR" \
        --out "$OUT/e3_q7_K$1_B$2.json"
  done
  ;;
e4)
  # 7B (theta from e3): main comparison at the paper's DACP-G setting, then DACP-G vs DACP-H at
  # matched rounds, and DACP-G scored in FP32 as a precision control
  T="--model $M7 --checkpoint $CK/q7_1000 $COMMON"
  run 2 $T --rates 0.9,0.95,0.98 --methods dacp-g,excp,inshrinkerator $G16 --out "$OUT/e4_q7.json"
  run 2 $T --rates 0.9,0.95,0.98 --methods dacp-g,dacp-h $M8 --out "$OUT/e4_q7_matched.json"
  run 2 $T --rates 0.95 --methods dacp-g --score-dtype fp32 $M8 --out "$OUT/e4_q7_matched_gfp32.json"
  # 32B: main comparison at the paper's 32B setting, DACP-H at one rate
  run 2 --model "$M32" $COMMON --seq-len 2048 --train-steps 300 --drop-optimizer --save-theta "$CK/q32_300" \
      --rates 0.9,0.95,0.98 --methods dacp-g,excp,inshrinkerator --rounds 10 --batches 8 --shared-batches \
      --kappa 3 --out "$OUT/e4_q32.json"
  cp "$M32/config.json" "$CK/q32_300/"
  run 2 --model "$M32" --checkpoint "$CK/q32_300" $COMMON --seq-len 2048 --rates 0.95 --methods dacp-g,dacp-h \
      $M8 --out "$OUT/e4_q32_matched.json"
  ;;
e5)
  # 10k steps x 16 sequences x 4096 tokens = 655M tokens; failures every 2000 steps; each
  # checkpoint is a residual against the previous one, where one round suffices.
  # HSDP keeps the parameter all-gathers inside a node; 8 batches per replica = 16 attributions.
  # Deterministic kernels: otherwise rare nondeterministic reductions grow over training and
  # the trajectories differ before the first failure by as much as the methods do.
  for m in ${E5_METHODS:-none dacp-g excp dacp-h inshrinkerator}; do
    run 2 --model "$M7" $COMMON --shard hybrid --deterministic --train-steps 10000 \
        --failures 2000,4000,6000,8000 --reference previous --rates 0.9 --methods "$m" --rounds 1 --batches 8 \
        --kappa 3 --eval-every 250 --eval-batches 8 --log-every 50 --write-dir "$WRITE_DIR" --out "$OUT/e5_q7_$m.json"
  done
  ;;
*)
  sed -n 2,20p "$0"; exit 1 ;;
esac
