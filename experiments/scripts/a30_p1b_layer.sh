#!/bin/bash
# Per-layer uniform-rate ExCP on Pythia-1B (two nodes, a30-2 is node 0), after both copies of
# a30_after_stage1.sh have finished.   a30_p1b_layer.sh NODE
cd /lihongliang/fangzl/dacp-dist
node=$1
until grep -q ALL_DONE logs/after_stage1_1.log 2>/dev/null && grep -q ALL_DONE logs/after_stage1_2.log 2>/dev/null; do sleep 60; done
L="--nnodes 2 --nproc-per-node 1 --node-rank $((2 - node)) --master-addr 172.23.36.42"
[ -f results/q2_layer/p1b_alpaca_rep0.json ] && grep -q total_seconds results/q2_layer/p1b_alpaca_rep0.json || \
  MB=1 RATES=0.7,0.84,0.9,0.95,0.98 METHODS=excp-layer OUT=results/q2_layer bash experiments/scripts/a30_q2.sh p1b_alpaca 0 $L --master-port 29620 > logs/q2layer_p1b_n$node.log 2>&1 || echo "FAILED p1b layer"
echo "P1B_LAYER_DONE node $node"
