#!/bin/bash
# Remaining A30 work after the H direction sweep, one copy per node (a30-2 is node 0 of the
# two-node runs):
#   node 1: DACP-H (8x8, kappa 2, eta -0.5) at all matched rates on the four single-GPU checkpoints;
#   both:   three long-run trajectories each once stage 1 has saved its checkpoint
#           (node 1: none, DACP-G, ExCP; node 2: DACP-H, official ExCP, Inshrinkerator);
#   both:   Pythia-1B matched-rate and matched-round comparisons on two nodes.
#   a30_after_stage1.sh NODE
cd /lihongliang/fangzl/dacp-dist
node=$1
done_json() { [ -f "$1" ] && grep -q total_seconds "$1"; }
if [ "$node" = 1 ]; then
  for c in p410m_alpaca p160m_alpaca gpt2_alpaca gpt2_wt2; do for r in 0 1 2; do
    done_json results/q2h/${c}_rep$r.json && continue
    METHODS=dacp-h:8x8:k2:mf OUT=results/q2h_mf EXTRA="--eta -0.5" bash experiments/scripts/a30_q2.sh $c $r > logs/q2h_mf_${c}_rep$r.log 2>&1 || echo "FAILED q2h $c $r"
  done; done
fi
until [ -f ckpt/p410m_scratch2000/config.json ]; do sleep 60; done
if [ "$node" = 1 ]; then M="none dacp-g:16x16:k1 excp"; else M="dacp-h:8x8:k2:mf excp-official inshrinkerator"; fi
for m in $M; do
  name=$(echo "$m" | tr ':,' '__')
  done_json results/longrun/longrun_$name.json && continue
  bash experiments/scripts/a30_longrun.sh $m > logs/longrun_$name.log 2>&1 || echo "FAILED longrun $m"
done
touch longrun_done_$node
until [ -f longrun_done_1 ] && [ -f longrun_done_2 ]; do sleep 60; done
L="--nnodes 2 --nproc-per-node 1 --node-rank $((2 - node)) --master-addr 172.23.36.42"
G="dacp-g:16x16s:k1,dacp-g-rho:16x16s:k1:r1,dacp-h:8x8:k2:mf"
for r in 0 1 2; do
  done_json results/q2/p1b_alpaca_rep$r.json && continue
  if [ $r = 0 ]; then M="excp,excp-official,inshrinkerator,$G"; else M="inshrinkerator,$G"; fi
  MB=1 RATES=0.7,0.84,0.9,0.95,0.98 METHODS=$M EXTRA="--eta -0.5" bash experiments/scripts/a30_q2.sh p1b_alpaca $r $L --master-port $((29600 + r)) > logs/q2_p1b_alpaca_rep${r}_n$node.log 2>&1 || echo "FAILED q2 p1b $r"
done
Q4="dacp-g:2x8:k2,dacp-h:2x8:k2:mf,dacp-g:5x8:k2,dacp-h:5x8:k2:mf,dacp-g:8x8:k2,dacp-h:8x8:k2:mf"
for r in 0 1 2; do
  done_json results/q4_mf/p1b_alpaca_rep$r.json && continue
  MB=1 RATES=0.7,0.84 METHODS=$Q4 OUT=results/q4_mf EXTRA="--eta -0.5" bash experiments/scripts/a30_q2.sh p1b_alpaca $r $L --master-port $((29610 + r)) > logs/q4_mf_p1b_alpaca_rep${r}_n$node.log 2>&1 || echo "FAILED q4 p1b $r"
done
echo "ALL_DONE node $node"
