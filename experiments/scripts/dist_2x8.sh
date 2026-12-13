#!/usr/bin/env bash
# Sharded DACP experiments on two nodes with eight GPUs each (revised pre-flight edition).
#
# Run the same command on both nodes, e.g.
#   NODE_RANK=0 MASTER_ADDR=10.0.0.1 bash experiments/scripts/dist_2x8.sh e3
#   NODE_RANK=1 MASTER_ADDR=10.0.0.1 bash experiments/scripts/dist_2x8.sh e3
# Single-node steps (NNODES=1) run standalone on node 0 only; node 1 waits at a shared gate
# file before joining subsequent two-node runs, avoiding MASTER_PORT collisions and timeouts.
#
# Recommended order (reuses q7_1000 and q32_300 across E2/E3/E4 to eliminate duplicate training):
#   prep      tokenize the corpus (node 0, CPU)
#   smoke     minute-scale end-to-end verification (1-GPU + frontier + table4 I/O + E5 resume parity)
#   e1        exactness: 1, 8, 16-FSDP and 16-HSDP (2x8) on 1.5B (FP32 + bf16-autocast check)
#   e3        overhead & I/O: train q7_1000 once, sweep budgets + Table 4 complete-ckpt write timing
#   e2        scaling: aligned strong scaling on q7_1000 (4/8/16-FSDP/16-HSDP) + comm/mem breakdown
#   e4        quality: 7B (q7_1000) & 32B (q32_300) single-pass frontier + matched G/H:mf + FP32 G ctrl
#   e5-probe  2,000-step 7B HSDP probe (loss_init -> loss_theta + 70/80/90/95% rate & method check)
#   e5        long runs: 7B HSDP with cosine LR, 4 failures, shared pre-failure prefix & crash resume
#
# Precision: training in BF16 (autocast over FP32 FSDP parameters); first-order scoring in BF16
# with fast default SDPA (--score-attn auto); DACP-H uses mean-field midpoint (:mf:e-0.5, 1 pass/batch)
# in FP32 with math SDPA (necessary so small residuals are not rounded away by BF16 ULP).
set -euo pipefail

export CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG:-:4096:8}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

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
WRITE_DIR=${WRITE_DIR:-$OUT/ckpt_write}   # override to shared storage used for real checkpoints
mkdir -p "$OUT" "$CK"

done_json() { [[ -f "$1" ]] && grep -q '"total_seconds"' "$1"; }

check_write_dir() {
  mkdir -p "$WRITE_DIR"
  local probe="$WRITE_DIR/.probe_node${NODE_RANK}_$$"
  : > "$probe" && rm -f "$probe"
}

wait_json() {  # node 1 waits until node 0 finishes single-node JSON before joining run 2 (race-free)
  [[ "$NODE_RANK" == 0 ]] && return 0
  while ! done_json "$1"; do sleep 3; done
}

run() {  # run NNODES args...
  local nn=$1; shift
  if [[ "$nn" == 1 ]]; then
    [[ "$NODE_RANK" == 0 ]] || return 0
    $PY -m torch.distributed.run --standalone --nproc-per-node "${NPROC:-$GPUS}" \
        "$ROOT/experiments/scripts/run_dacp_dist.py" --tokens "$DATA" "$@"
  else
    $PY -m torch.distributed.run --nnodes "$nn" --nproc-per-node "${NPROC:-$GPUS}" \
        --node-rank "$NODE_RANK" --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" \
        "$ROOT/experiments/scripts/run_dacp_dist.py" --tokens "$DATA" "$@"
  fi
}

COMMON="--seq-len 4096 --micro-batch 1 --act-ckpt --param-dtype bf16-autocast --score-attn auto --eval-dtype bf16 --warmup 50 --lr 1e-5 --eta -0.5"
G16="--rounds 16 --batches 16 --shared-batches --kappa 1"        # Paper Q2/32B default kappa=1
M8="--rounds 8 --batches 8 --kappa 2"                            # Matched-round G/H comparison
HMF="dacp-h:8x8:k2:mf:e-0.5"                                     # Locked mean-field midpoint DACP-H (1 pass/batch)
FRONTIER_RATES=${FRONTIER_RATES:-0.7,0.8,0.85,0.9,0.95,0.98,0.99,0.995}
E5_RATE=${E5_RATE:-0.85}
E5_STEPS=${E5_STEPS:-10000}
E5_FAILURES=${E5_FAILURES:-2000,4000,6000,8000}
E5_PREFIX_STEP=${E5_PREFIX_STEP:-1999}

case ${1:-} in
prep)
  [[ "$NODE_RANK" == 0 ]] || exit 0
  $PY "$ROOT/experiments/scripts/prepare_tokens.py" --tokenizer "$M7" \
      --hf HuggingFaceFW/fineweb-edu --hf-config sample-10BT --tokens 1.2e9 --out "$DATA"
  ;;
smoke)
  # Minute-scale end-to-end validation of E1-E5 code paths (frontier, table4 I/O, cosine LR,
  # shared pre-failure prefix & state resume parity) on 1 GPU (e.g. a30-3)
  SM_MODEL=${SM_MODEL:-$M15}
  SM_OUT=${SM_OUT:-$OUT/smoke}
  SM_CK=${SM_CK:-$CK/smoke_theta}
  SM_WDIR=${SM_WDIR:-$SM_OUT/ckpt_write}
  SM_STATE=${SM_STATE:-$SM_OUT/e5_state}
  SM_COMMON="--seq-len 256 --micro-batch 1 --act-ckpt --param-dtype bf16-autocast --score-attn auto --eval-dtype bf16 --warmup 2 --lr 1e-5 --eta -0.5 --eval-batches 4"
  mkdir -p "$SM_OUT" "$SM_WDIR" "$SM_STATE"
  # S1: train small theta (with loss_init) + table4 I/O (with live Adam) + exactness masks
  NPROC=1 run 1 --model "$SM_MODEL" $SM_COMMON --param-dtype fp32 --eval-dtype fp32 --deterministic \
      --train-steps 6 --lr-schedule cosine --weight-decay 0.01 --ckpt-format table4 \
      --rates 0.7 --methods dacp-g:2x2:k1,dacp-h:2x2:k2:mf:e-0.5,excp,excp-official \
      --save-theta "$SM_CK" --save-masks "$SM_OUT/masks_1" --write-dir "$SM_WDIR" --out "$SM_OUT/s1_e1_e3.json"
  # S2: single-pass frontier + all 6 methods + --drop-optimizer path with saved vbar.json
  NPROC=1 run 1 --model "$SM_MODEL" --checkpoint "$SM_CK" $SM_COMMON --frontier --rates 0.7,0.85,0.95 \
      --methods dacp-g:2x2:k1,dacp-g-rho:2x2:k1:r1,dacp-h:2x2:k2:mf:e-0.5,excp,excp-layer,excp-official,inshrinkerator \
      --out "$SM_OUT/s2_e4_frontier.json"
  # S3a: E5 'none' saving shared pre-failure state at step 3 (1 step before failure 4)
  NPROC=1 run 1 --model "$SM_MODEL" --checkpoint "$SM_CK" $SM_COMMON --deterministic \
      --train-steps 10 --lr-schedule cosine --weight-decay 0.01 --failures 4,8 --reference previous \
      --rates 0.7 --methods none --eval-every 4 --log-every 5 \
      --save-state-dir "$SM_STATE" --save-state-steps 3 --out "$SM_OUT/s3_none.json"
  # S3b: E5 compressed trajectories resuming from shared step_3 prefix + table4 write_ckpt
  NPROC=1 run 1 --model "$SM_MODEL" --checkpoint "$SM_CK" $SM_COMMON --deterministic \
      --train-steps 10 --lr-schedule cosine --weight-decay 0.01 --failures 4,8 --reference previous \
      --rates 0.7 --methods dacp-g:2x2:k1,dacp-h:2x2:k2:mf:e-0.5,excp-official --eval-every 4 --log-every 5 \
      --ckpt-format table4 --write-dir "$SM_WDIR" --resume-state "$SM_STATE/step_3" --out "$SM_OUT/s3_e5_resumed.json"
  # S3c: full-from-step-0 reference for dacp-g to verify bit-exact prefix resumption
  NPROC=1 run 1 --model "$SM_MODEL" --checkpoint "$SM_CK" $SM_COMMON --deterministic \
      --train-steps 10 --lr-schedule cosine --weight-decay 0.01 --failures 4,8 --reference previous \
      --rates 0.7 --methods dacp-g:2x2:k1 --eval-every 4 --log-every 5 --out "$SM_OUT/s3_e5_direct.json"
  ;;
e1)
  # Train 1.5B theta quickly in bf16-autocast (FP32 master weights saved), then verify exactness
  # across 1, 8, 16-FSDP, and 16-HSDP (2x8) with identical global scoring batches.
  if ! done_json "$OUT/e1_theta.json"; then
    run 1 --model "$M15" $COMMON --train-steps 300 --lr-schedule cosine --weight-decay 0.01 \
        --rates 0.9 --methods excp --save-theta "$CK/q15_300" --out "$OUT/e1_theta.json"
  fi
  E1_METHODS="dacp-g:4x4:k1,dacp-g-rho:4x4:k1:r1,dacp-h:4x4:k2:mf:e-0.5,excp,excp-official"
  # Group A (16 seq/attribution, 256 heldout seq): 1 GPU (mb=16), 8 GPU (mb=2), 16-FSDP (mb=1)
  for n in 1 8; do
    if ! done_json "$OUT/e1_w${n}.json"; then
      NPROC=$n run 1 --model "$M15" --checkpoint "$CK/q15_300" $COMMON --param-dtype fp32 --eval-dtype fp32 \
          --deterministic --seq-len 512 --micro-batch $((16 / n)) --eval-batches 16 \
          --rates 0.9,0.98 --methods "$E1_METHODS" --save-masks "$OUT/e1_masks_${n}" --out "$OUT/e1_w${n}.json"
    fi
  done
  # Group B (8 seq/attribution, 128 heldout seq, for HSDP 2x8 parity): 8 GPU (mb=1, B=4) vs 16-HSDP (mb=1, B=2/replica)
  if ! done_json "$OUT/e1_w8_hsdp_ref.json"; then
    NPROC=8 run 1 --model "$M15" --checkpoint "$CK/q15_300" $COMMON --param-dtype fp32 --eval-dtype fp32 \
        --deterministic --seq-len 512 --micro-batch 1 --eval-batches 16 \
        --rates 0.9 --methods "$E1_METHODS" --save-masks "$OUT/e1_masks_8ref" --out "$OUT/e1_w8_hsdp_ref.json"
  fi
  wait_json "$OUT/e1_w8_hsdp_ref.json"
  if ! done_json "$OUT/e1_w16.json"; then
    run 2 --model "$M15" --checkpoint "$CK/q15_300" $COMMON --param-dtype fp32 --eval-dtype fp32 \
        --deterministic --seq-len 512 --micro-batch 1 --eval-batches 16 \
        --rates 0.9,0.98 --methods "$E1_METHODS" --save-masks "$OUT/e1_masks_16" --out "$OUT/e1_w16.json"
  fi
  if ! done_json "$OUT/e1_w16_hsdp.json"; then
    run 2 --model "$M15" --checkpoint "$CK/q15_300" $COMMON --shard hybrid --param-dtype fp32 --eval-dtype fp32 \
        --deterministic --seq-len 512 --micro-batch 1 --eval-batches 8 \
        --rates 0.9 --methods "dacp-g:4x2:k1,dacp-g-rho:4x2:k1:r1,dacp-h:4x2:k2:mf:e-0.5,excp,excp-official" \
        --save-masks "$OUT/e1_masks_16hsdp" --out "$OUT/e1_w16_hsdp.json"
  fi
  # Practical bf16-autocast consistency check (16-FSDP vs 8-GPU)
  if ! done_json "$OUT/e1_w16_bf16.json"; then
    run 2 --model "$M15" --checkpoint "$CK/q15_300" $COMMON --deterministic --seq-len 512 --micro-batch 1 \
        --rates 0.9 --methods "dacp-g:4x4:k1,dacp-h:4x4:k2:mf:e-0.5" --out "$OUT/e1_w16_bf16.json"
  fi
  ;;
e3)
  # Train 7B q7_1000 ONCE (reused by E2 and E4); measure overhead vs training step and Table 4 I/O
  check_write_dir
  if ! done_json "$OUT/e3_q7_K1_B16.json"; then
    run 2 --model "$M7" $COMMON --train-steps 1000 --lr-schedule cosine --weight-decay 0.01 \
        --save-theta "$CK/q7_1000" --rates 0.9 --methods dacp-g,excp,excp-official \
        --rounds 1 --batches 16 --kappa 1 --ckpt-format table4 --write-dir "$WRITE_DIR" \
        --out "$OUT/e3_q7_K1_B16.json"
  fi
  # Disjoint 4x4 (matches paper Table 3/7), shared 16x16, and matched H:mf
  if ! done_json "$OUT/e3_q7_K4_B4.json"; then
    run 2 --model "$M7" --checkpoint "$CK/q7_1000" $COMMON --rates 0.9 --methods dacp-g \
        --rounds 4 --batches 4 --kappa 1 --ckpt-format table4 --write-dir "$WRITE_DIR" \
        --out "$OUT/e3_q7_K4_B4.json"
  fi
  if ! done_json "$OUT/e3_q7_K16_B16.json"; then
    run 2 --model "$M7" --checkpoint "$CK/q7_1000" $COMMON --rates 0.9 --methods dacp-g \
        --rounds 16 --batches 16 --shared-batches --kappa 1 --ckpt-format table4 --write-dir "$WRITE_DIR" \
        --out "$OUT/e3_q7_K16_B16.json"
  fi
  if ! done_json "$OUT/e3_q7_H_mf.json"; then
    run 2 --model "$M7" --checkpoint "$CK/q7_1000" $COMMON --rates 0.9 --methods "$HMF" \
        --ckpt-format table4 --write-dir "$WRITE_DIR" --out "$OUT/e3_q7_H_mf.json"
  fi
  ;;
e2)
  # Aligned strong scaling on saved q7_1000 (uniform opt=None memory baseline across all topologies):
  #   Strong-Full (256 seq/round, 16 seq/attr, 256 heldout): 4 GPU (mb=4) -> 8 GPU (mb=2) -> 16-FSDP (mb=1)
  #   Strong-HSDP (128 seq/round,  8 seq/attr, 256 heldout): 8 GPU (mb=1, B=16) -> 16-HSDP (mb=1, B=8/replica)
  # 32B 16-GPU scaling metrics are collected directly during e4_q32_frontier.json (no duplicate 32B training).
  [[ -f "$CK/q7_1000/model.safetensors" ]] || { echo "Run e3 first to create $CK/q7_1000"; exit 1; }
  T="--model $M7 --checkpoint $CK/q7_1000 $COMMON --rates 0.9"
  # Single-node points (4 GPU & 8 GPU)
  if ! done_json "$OUT/e2_q7_4gpu_strong.json"; then
    NPROC=4 run 1 $T --micro-batch 4 --eval-batches 16 --methods dacp-g,excp,excp-official $G16 \
        --out "$OUT/e2_q7_4gpu_strong.json"
  fi
  if ! done_json "$OUT/e2_q7_8gpu_strong.json"; then
    NPROC=8 run 1 $T --micro-batch 2 --eval-batches 16 --methods dacp-g,excp,excp-official,inshrinkerator $G16 \
        --out "$OUT/e2_q7_8gpu_strong.json"
  fi
  if ! done_json "$OUT/e2_q7_8gpu_hsdp_ref.json"; then
    NPROC=8 run 1 $T --micro-batch 1 --eval-batches 32 --methods dacp-g,excp,excp-official,inshrinkerator $G16 \
        --out "$OUT/e2_q7_8gpu_hsdp_ref.json"
  fi
  if ! done_json "$OUT/e2_q7_8gpu_h.json"; then
    NPROC=8 run 1 $T --micro-batch 2 --eval-batches 16 --methods dacp-h:4x4:k2:mf:e-0.5 \
        --out "$OUT/e2_q7_8gpu_h.json"
  fi
  wait_json "$OUT/e2_q7_8gpu_h.json"
  # Two-node points (16-FSDP & 16-HSDP)
  if ! done_json "$OUT/e2_q7_16gpu_full.json"; then
    run 2 $T --micro-batch 1 --eval-batches 16 --methods dacp-g,excp,excp-official,inshrinkerator $G16 \
        --out "$OUT/e2_q7_16gpu_full.json"
  fi
  if ! done_json "$OUT/e2_q7_16gpu_hsdp.json"; then
    run 2 $T --shard hybrid --micro-batch 1 --eval-batches 16 --rounds 16 --batches 8 --shared-batches --kappa 1 \
        --methods dacp-g,excp,excp-official,inshrinkerator --out "$OUT/e2_q7_16gpu_hsdp.json"
  fi
  if ! done_json "$OUT/e2_q7_16gpu_full_h.json"; then
    run 2 $T --micro-batch 1 --eval-batches 16 --methods dacp-h:4x4:k2:mf:e-0.5 \
        --out "$OUT/e2_q7_16gpu_full_h.json"
  fi
  if ! done_json "$OUT/e2_q7_16gpu_hsdp_h.json"; then
    run 2 $T --shard hybrid --micro-batch 1 --eval-batches 16 --methods dacp-h:4x2:k2:mf:e-0.5 \
        --out "$OUT/e2_q7_16gpu_hsdp_h.json"
  fi
  ;;
e4)
  # 7B (reuses q7_1000): single-pass frontier across 70-99.5% + matched G/H:mf + FP32 G control
  [[ -f "$CK/q7_1000/model.safetensors" ]] || { echo "Run e3 first to create $CK/q7_1000"; exit 1; }
  T="--model $M7 --checkpoint $CK/q7_1000 $COMMON"
  if ! done_json "$OUT/e4_q7_frontier.json"; then
    run 2 $T --frontier --rates "$FRONTIER_RATES" $G16 \
        --methods dacp-g,dacp-g-rho:16x16s:k1:r1,excp,excp-layer,excp-official,inshrinkerator \
        --out "$OUT/e4_q7_frontier.json"
  fi
  if ! done_json "$OUT/e4_q7_matched.json"; then
    run 2 $T --rates 0.9,0.95,0.98 --methods "dacp-g,$HMF" $M8 --out "$OUT/e4_q7_matched.json"
  fi
  if ! done_json "$OUT/e4_q7_matched_gfp32.json"; then
    run 2 $T --rates 0.95 --methods dacp-g --score-dtype fp32 $M8 --out "$OUT/e4_q7_matched_gfp32.json"
  fi
  # 32B: train 300 steps once (also supplies E2 32B 16-GPU scaling telemetry) + single-pass frontier
  if ! done_json "$OUT/e4_q32_frontier.json"; then
    run 2 --model "$M32" $COMMON --seq-len 2048 --train-steps 300 --lr-schedule cosine --weight-decay 0.01 \
        --drop-optimizer --save-theta "$CK/q32_300" --frontier --rates "$FRONTIER_RATES" \
        --methods dacp-g,excp,excp-layer,excp-official,inshrinkerator \
        --rounds 10 --batches 8 --shared-batches --kappa 1 --out "$OUT/e4_q32_frontier.json"
  fi
  if ! done_json "$OUT/e4_q32_matched.json"; then
    run 2 --model "$M32" --checkpoint "$CK/q32_300" $COMMON --seq-len 2048 --rates 0.95 \
        --methods "dacp-g,$HMF" $M8 --out "$OUT/e4_q32_matched.json"
  fi
  if ! done_json "$OUT/e4_q32_matched_gfp32.json"; then
    run 2 --model "$M32" --checkpoint "$CK/q32_300" $COMMON --seq-len 2048 --rates 0.95 \
        --methods dacp-g --score-dtype fp32 $M8 --out "$OUT/e4_q32_matched_gfp32.json"
  fi
  ;;
e5-probe)
  # 2,000-step HSDP probe: verifies loss_init -> loss_theta decrease and scans 70/80/90/95% across
  # G, G_rho, H:mf, and ExCP variants before launching multi-day E5.
  if ! done_json "$OUT/e5_probe_q7.json"; then
    run 2 --model "$M7" $COMMON --shard hybrid --deterministic --train-steps 2000 \
        --lr-schedule cosine --weight-decay 0.01 --total-steps "$E5_STEPS" --drop-optimizer \
        --rates 0.7,0.8,0.9,0.95 \
        --methods "dacp-g:16x8:k1,dacp-g-rho:16x8:k1:r1,dacp-g-rho:16x8:k1:r4,dacp-h:8x4:k2:mf:e-0.5,excp,excp-official,inshrinkerator" \
        --out "$OUT/e5_probe_q7.json"
  fi
  ;;
e5)
  # 7B HSDP long runs with cosine LR, 4 failures, Table 4 write timing, crash-resumable state
  # checkpoints, and shared step-(first_failure-1) prefix saved by 'none' (saves ~10h A100).
  # Default core 4 trajectories; set E5_METHODS to include excp / inshrinkerator / dacp-g-rho.
  check_write_dir
  E5_STATE=${E5_STATE:-$CK/e5_state}
  mkdir -p "$E5_STATE"
  E5_COMMON="$COMMON --shard hybrid --deterministic --train-steps $E5_STEPS --lr-schedule cosine --weight-decay 0.01 --failures $E5_FAILURES --reference previous --rates $E5_RATE --eval-every 500 --eval-batches 8 --log-every 50 --ckpt-format table4"
  # 1) Always run 'none' first to save the shared pre-failure state at E5_PREFIX_STEP
  if ! done_json "$OUT/e5_q7_none.json"; then
    run 2 --model "$M7" $E5_COMMON --methods none \
        --save-state-dir "$E5_STATE/shared" --save-state-steps "$E5_PREFIX_STEP,$E5_FAILURES" \
        --out "$OUT/e5_q7_none.json"
  fi
  # 2) Compressed trajectories resume from the bit-identical shared pre-failure prefix
  PREFIX_ARG=""
  if [[ -f "$E5_STATE/shared/step_${E5_PREFIX_STEP}/meta.json" ]]; then
    PREFIX_ARG="--resume-state $E5_STATE/shared/step_${E5_PREFIX_STEP}"
  fi
  for m in ${E5_METHODS:-dacp-g:16x8:k1 dacp-h:8x4:k2:mf:e-0.5 excp-official}; do
    tag=${m//:/_}
    if done_json "$OUT/e5_q7_${tag}.json"; then
      echo "skip completed $OUT/e5_q7_${tag}.json"
      continue
    fi
    # Auto-resume from latest per-method crash checkpoint if present
    RESUME_ARG="$PREFIX_ARG"
    for s in $(echo "$E5_FAILURES" | tr ',' '\n' | sort -rn); do
      if [[ -f "$E5_STATE/${tag}/step_${s}/meta.json" ]]; then
        RESUME_ARG="--resume-state $E5_STATE/${tag}/step_${s}"
        break
      fi
    done
    run 2 --model "$M7" $E5_COMMON --methods "$m" --write-dir "$WRITE_DIR" \
        $RESUME_ARG --save-state-dir "$E5_STATE/${tag}" --save-state-steps "$E5_FAILURES" \
        --out "$OUT/e5_q7_${tag}.json"
  done
  ;;
*)
  sed -n 2,25p "$0"; exit 1 ;;
esac
