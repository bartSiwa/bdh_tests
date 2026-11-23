#!/bin/bash
# After the vision runs: paper Eq. (8) BDH vs bdh.py, 2 seeds each (seed 1337 of bdh.py = existing bdh_800).
cd "$(dirname "$0")/.."
while pgrep -f "run_vision.sh" >/dev/null; do sleep 30; done
python3 experiments/train_compare.py bdh_eq8 800 bdh_eq8_800
python3 experiments/train_compare.py bdh 800 bdh_800_s2 2
python3 experiments/train_compare.py bdh_eq8 800 bdh_eq8_800_s2 2
python3 experiments/analyze_eq8.py > experiments/results/eq8_analysis.log 2>&1
