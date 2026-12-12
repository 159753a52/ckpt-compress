#!/bin/bash
# Matched-rate comparison on the A30 copies of the fine-tuned checkpoints (pretrained reference):
# global ExCP rule, official per-tensor ExCP rule (count matched), Inshrinkerator, DACP-G
# (16 rounds x 16 shared batches, kappa 1) and DACP-G_rho (rho 1 and 4; chosen afterwards on the
# calibration loss). Scoring repetition REP shifts the scoring batches; the ExCP rules use no
# batches and run in repetition 0 only.
#   a30_q2.sh CONFIG REP [torchrun launch args]     e.g. a30_q2.sh p160m_alpaca 0
# CONFIG: p160m_alpaca gpt2_alpaca gpt2_wt2 p410m_alpaca p1b_alpaca. Env: MB (default 2),
# RATES, METHODS (override), OUT (default results/q2), EXTRA (more run_dacp_dist arguments).
set -e
cd /lihongliang/fangzl/dacp-dist
PY=/lihongliang/zm/miniconda3/envs/fangzl/bin/python
A=/lihongliang/fangzl/dacp-assets
B=$A/dacp-v100-breadth-assets-20261012
cfg=$1; rep=$2; shift 2
case $cfg in
  p160m_alpaca) M=$B/models/pythia-160m; T=alpaca_%s_pythia.bin ;;
  gpt2_alpaca)  M=$B/models/gpt2;        T=alpaca_%s_gpt2.bin ;;
  gpt2_wt2)     M=$B/models/gpt2;        T=wt2_%s_gpt2.bin ;;
  p410m_alpaca) M=$A/data/models/pythia-410m; T=alpaca_%s_pythia.bin ;;
  p1b_alpaca)   M=$A/data/models/pythia-1b;   T=alpaca_%s_pythia.bin ;;
  *) echo "unknown config $cfg"; exit 1 ;;
esac
G="dacp-g:16x16s:k1,dacp-g-rho:16x16s:k1:r1,dacp-g-rho:16x16s:k1:r4"
if [ "$rep" = 0 ]; then DEF="excp,excp-official,inshrinkerator,$G"; else DEF="inshrinkerator,$G"; fi
OUT=${OUT:-results/q2}
mkdir -p "$OUT"
LAUNCH=${*:---standalone --nproc-per-node 1}
$PY -m torch.distributed.run $LAUNCH experiments/scripts/run_dacp_dist.py \
  --model "$M" --checkpoint "ckpt/$cfg" --tokens "data/$(printf "$T" train)" --heldout-tokens "data/$(printf "$T" val)" \
  --seq-len 128 --micro-batch "${MB:-2}" --eval-batches 0 --calib-batches 64 --param-dtype fp32 --ref-dtype fp32 \
  --rates "${RATES:-0.5,0.7,0.84,0.9,0.95,0.98}" --methods "${METHODS:-$DEF}" --score-offset $((rep * 100000)) ${EXTRA} \
  --out "$OUT/${cfg}_rep$rep.json"
