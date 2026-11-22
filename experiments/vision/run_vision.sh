#!/bin/bash
# Pipeline after the language-model runs, so the 4 CPU cores are never shared:
# wait for run_all.sh -> language analysis -> vision training.
cd "$(dirname "$0")/../.."
while pgrep -f "run_all.sh" >/dev/null; do sleep 30; done
[ -f experiments/results/analysis.json ] || python3 experiments/analyze.py > experiments/results/analysis.log 2>&1
mkdir -p experiments/results/vision
for m in vit bdh bdh_causal; do
  python3 experiments/vision/train_vision.py $m 10 $m
done
