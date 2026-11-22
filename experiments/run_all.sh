#!/bin/bash
# Sequential runs so that timings are not distorted by sharing the 4 CPU cores.
set -e
cd "$(dirname "$0")/.."
python3 experiments/train_compare.py lstm 800 lstm_800
python3 experiments/train_compare.py gpt2 800 gpt2_800
python3 experiments/train_compare.py bdh 800 bdh_800
# equal-compute run: give GPT-2 as much training time as BDH used
LONG=$(python3 -c "import json;b=json.load(open('experiments/results/bdh_800.json'));g=json.load(open('experiments/results/gpt2_800.json'));print(int(b['train_time_s']/g['s_per_step']))")
python3 experiments/train_compare.py gpt2 $LONG gpt2_equal_time
