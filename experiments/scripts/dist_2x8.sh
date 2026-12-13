#!/usr/bin/env bash
# Sharded DACP experiments on two nodes with eight GPUs each.
#
# Run the same command on both nodes, e.g.
#   NODE_RANK=0 MASTER_ADDR=10.0.0.1 bash experiments/scripts/dist_2x8.sh e2
#   NODE_RANK=1 MASTER_ADDR=10.0.0.1 bash experiments/scripts/dist_2x8.sh e2
# Single-node steps (NNODES=1) run on node 0 only.
#
#   prep      tokenize the corpus (node 0, CPU)
#   smoke     minute-scale end-to-end E1-E5 verification on 1-2 GPUs before cluster booking
#   e1        exactness: the same selection on 1, 8 and 16 GPUs (1.5B model, deterministic kernels)
#   e2        scaling: 7B on 8 GPUs, 16 GPUs (full sharding), 16 GPUs (2 replicas x 8); 32B on 16 GPUs
#   e3        overhead: selection time and checkpoint write time against the training step (7B)
#   e4        quality: DACP-G, DACP-H (:mf), ExCP (global/layer/official), Inshrinkerator at 90/95/98%
#   e5-probe  short 1-failure rate/method probe on 7B before launching 10k-step E5
#   e5        long runs: 10k steps of 7B with four failures, one trajectory per method
#
# Precision: training in BF16 (autocast over FP32 FSDP parameters); the first-order scores in
# BF16; DACP-H uses mean-field midpoint (--eta -0.5, :mf: 1 backward pass/batch) in FP32 with
# the math attention kernel for clean curvature estimates.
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

COMMON="--seq-len 4096 --micro-batch 1 --act-ckpt --param-dtype bf16-autocast --warmup 50 --lr 1e-5 --eta -0.5"
G16="--rounds 16 --batches 16 --shared-batches --kappa 3"   # DACP-G default of the paper
M8="--rounds 8 --batches 8 --kappa 2"                       # matched G/H comparison of the paper
HMF="dacp-h:8x8:k2:mf"                                      # locked mean-field midpoint DACP-H (1 pass/batch)
E5_RATE=${E5_RATE:-0.7}

case ${1:-} in
prep)
  [[ $NODE_RANK == 0 ]] || exit 0
  $PY "$ROOT/experiments/scripts/prepare_tokens.py" --tokenizer "$M7" \
      --hf HuggingFaceFW/fineweb-edu --hf-config sample-10BT --tokens 1.2e9 --out "$DATA"
  ;;
smoke)
  # Minute-scale end-to-end validation of E1-E5 code paths on 1-2 GPUs (e.g. a30-3)
  SM_MODEL=${SM_MODEL:-$M15}
  SM_OUT=${SM_OUT:-$OUT/smoke}
  SM_CK=${SM_CK:-$CK/smoke_theta}
  SM_WDIR=${SM_WDIR:-$SM_OUT/ckpt_write}
  SM_COMMON="--seq-len 256 --micro-batch 1 --act-ckpt --param-dtype bf16-autocast --warmup 2 --lr 1e-5 --eta -0.5 --eval-batches 4"
  mkdir -p "$SM_OUT" "$SM_WDIR"
  # S1: train small theta + exactness masks (fp32 deterministic)
  NPROC=1 run 1 --model "$SM_MODEL" $SM_COMMON --param-dtype fp32 --deterministic --train-steps 6 \
      --rates 0.7 --methods dacp-g:2x2:k1,dacp-h:2x2:k2:mf,excp,excp-official \
      --save-theta "$SM_CK" --save-masks "$SM_OUT/masks_1" --write-dir "$SM_WDIR" --out "$SM_OUT/s1_e1_e3.json"
  # S2: sweep (E4 baselines + H:mf) with saved vbar.json
  NPROC=1 run 1 --model "$SM_MODEL" --checkpoint "$SM_CK" $SM_COMMON --rates 0.7,0.9 \
      --methods dacp-g:2x2:k1,dacp-h:2x2:k2:mf,excp,excp-layer,excp-official,inshrinkerator \
      --out "$SM_OUT/s2_e4.json"
  # S3: 2-failure long-run (E5 code path with --reference previous and --write-dir)
  NPROC=1 run 1 --model "$SM_MODEL" --checkpoint "$SM_CK" $SM_COMMON --deterministic --train-steps 10 \
      --failures 4,8 --reference previous --rates 0.7 \
      --methods none,dacp-g:2x2:k1,dacp-h:2x2:k2:mf,excp-official --eval-every 5 --log-every 5 \
      --write-dir "$SM_WDIR" --out "$SM_OUT/s3_e5.json"
  ;;
e1)
  # theta: 300 fine-tuning steps of the 1.5B model on 8 GPUs, saved once and reused
  run 1 --model "$M15" $COMMON --param-dtype fp32 --train-steps 300 --rates 0.9 --methods excp \
      --save-theta "$CK/q15_300" --out "$OUT/e1_theta.json"
  # same 16 global sequences of 512 tokens per step on 1, 8 and 16 GPUs
  for n in 1 8; do
    NPROC=$n run 1 --model "$M15" --checkpoint "$CK/q15_300" $COMMON --param-dtype fp32 --deterministic \
        --seq-len 512 --micro-batch $((16 / n)) --rounds 4 --batches 4 --rates 0.9,0.98 \
        --methods dacp-g,dacp-h:4x4:k2:mf,excp,excp-official \
        --save-masks "$OUT/e1_masks_$n" --out "$OUT/e1_w$n.json"
  done
  run 2 --model "$M15" --checkpoint "$CK/q15_300" $COMMON --param-dtype fp32 --deterministic \
      --seq-len 512 --micro-batch 1 --rounds 4 --batches 4 --rates 0.9,0.98 \
      --methods dacp-g,dacp-h:4x4:k2:mf,excp,excp-official \
      --save-masks "$OUT/e1_masks_16" --out "$OUT/e1_w16.json"
  ;;
e2)
  # one 7B theta (200 steps on 16 GPUs), then the same selections on 8, 16 and 2 x 8 GPUs
  run 2 --model "$M7" $COMMON --train-steps 200 --save-theta "$CK/q7_200" --rates 0.9 \
      --methods dacp-g,excp,excp-official,inshrinkerator $G16 --out "$OUT/e2_q7_16gpu_full.json"
  T="--model $M7 --checkpoint $CK/q7_200 $COMMON --rates 0.9"
  run 1 $T --methods dacp-g,excp,excp-official,inshrinkerator $G16 --out "$OUT/e2_q7_8gpu.json"
  run 2 $T --shard hybrid --rounds 16 --batches 8 --shared-batches --kappa 3 \
      --methods dacp-g,excp,excp-official,inshrinkerator --out "$OUT/e2_q7_16gpu_hsdp.json"
  # DACP-H (:mf, 1 pass/batch, FP32 scoring) cost per round on 8 and 16 GPUs
  run 1 $T --methods dacp-h:4x4:k2:mf --out "$OUT/e2_q7_8gpu_h.json"
  run 2 $T --methods dacp-h:4x4:k2:mf --out "$OUT/e2_q7_16gpu_h.json"
  run 2 --model "$M32" $COMMON --seq-len 2048 --train-steps 100 --drop-optimizer --rounds 10 --batches 8 \
      --shared-batches --kappa 3 --rates 0.9 --methods dacp-g,excp,excp-official --out "$OUT/e2_q32_16gpu.json"
  ;;
e3)
  # one 7B theta (1000 steps on 16 GPUs; its log gives the training step time), saved for e4;
  # selection and checkpoint writing at three scoring budgets
  run 2 --model "$M7" $COMMON --train-steps 1000 --save-theta "$CK/q7_1000" --rates 0.9 \
      --methods dacp-g,excp,excp-official --rounds 1 --batches 16 --kappa 3 \
      --write-dir "$WRITE_DIR" --out "$OUT/e3_q7_K1_B16.json"
  for kb in "4 4" "16 16"; do
    set -- $kb
    run 2 --model "$M7" --checkpoint "$CK/q7_1000" $COMMON --rates 0.9 --methods dacp-g \
        --rounds "$1" --batches "$2" --shared-batches --kappa 3 --write-dir "$WRITE_DIR" \
        --out "$OUT/e3_q7_K$1_B$2.json"
  done
  run 2 --model "$M7" --checkpoint "$CK/q7_1000" $COMMON --rates 0.9 --methods "$HMF" \
      --write-dir "$WRITE_DIR" --out "$OUT/e3_q7_H_mf.json"
  ;;
e4)
  # 7B (theta from e3): main comparison at the paper's DACP-G setting, then DACP-G vs DACP-H (:mf) at
  # matched rounds, and DACP-G scored in FP32 as a precision control
  T="--model $M7 --checkpoint $CK/q7_1000 $COMMON"
  run 2 $T --rates 0.9,0.95,0.98 --methods dacp-g,excp,excp-layer,excp-official,inshrinkerator $G16 \
      --out "$OUT/e4_q7.json"
  run 2 $T --rates 0.9,0.95,0.98 --methods "dacp-g,$HMF" $M8 --out "$OUT/e4_q7_matched.json"
  run 2 $T --rates 0.95 --methods dacp-g --score-dtype fp32 $M8 --out "$OUT/e4_q7_matched_gfp32.json"
  # 32B: main comparison at the paper's 32B setting, DACP-H (:mf) at one rate
  run 2 --model "$M32" $COMMON --seq-len 2048 --train-steps 300 --drop-optimizer --save-theta "$CK/q32_300" \
      --rates 0.9,0.95,0.98 --methods dacp-g,excp,excp-layer,excp-official,inshrinkerator \
      --rounds 10 --batches 8 --shared-batches --kappa 3 --out "$OUT/e4_q32.json"
  run 2 --model "$M32" --checkpoint "$CK/q32_300" $COMMON --seq-len 2048 --rates 0.95 \
      --methods "dacp-g,$HMF" $M8 --out "$OUT/e4_q32_matched.json"
  ;;
e5-probe)
  # Fast 1-failure probe (500 steps) to confirm deletion rate and H:mf advantage before 10k-step E5
  run 2 --model "$M7" $COMMON --shard hybrid --deterministic --train-steps 500 \
      --rates 0.7,0.8,0.9 --methods "dacp-g:16x8s:k1,dacp-h:8x4:k2:mf,excp,excp-official,inshrinkerator" \
      --out "$OUT/e5_probe_q7.json"
  ;;
e5)
  # 10k steps x 16 sequences x 4096 tokens = 655M tokens; failures every 2000 steps; each
  # checkpoint is a residual against the previous one.
  # HSDP keeps the parameter all-gathers inside a node; 8 batches per replica = 16 attributions.
  # Deterministic kernels: otherwise rare nondeterministic reductions grow over training and
  # the trajectories differ before the first failure by as much as the methods do.
  for m in ${E5_METHODS:-none dacp-g:16x8s:k1 dacp-h:8x4:k2:mf excp excp-official inshrinkerator}; do
    tag=${m//:/_}
    run 2 --model "$M7" $COMMON --shard hybrid --deterministic --train-steps 10000 \
        --failures 2000,4000,6000,8000 --reference previous --rates "$E5_RATE" --methods "$m" \
        --eval-every 250 --eval-batches 8 --log-every 50 --write-dir "$WRITE_DIR" \
        --out "$OUT/e5_q7_${tag}.json"
  done
  ;;
*)
  sed -n 2,20p "$0"; exit 1 ;;
esac
