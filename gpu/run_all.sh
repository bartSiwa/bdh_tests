#!/usr/bin/env bash
# Whole GPU study, phase by phase. Safe to re-run: finished jobs (result JSON exists) are skipped.
# usage: bash gpu/run_all.sh [PHASE ...]       default: every phase in order
# Data must already exist: images in BDH_VISION_ROOT, text made once with gpu/prepare_text.py.
#   e.g. bash gpu/run_all.sh smoke             then  python gpu/plan.py estimate
# JOBS_PER_GPU=2 bash gpu/run_all.sh grok      (small jobs can share a GPU)
set -eu
cd "$(dirname "$0")/.."
PER=${JOBS_PER_GPU:-1}
PHASES=("$@")
[ ${#PHASES[@]} -eq 0 ] && PHASES=(tests check smoke lm_hp lm_main lm_eqtime grok vis_hp vis_main vis_eqtime)
for ph in "${PHASES[@]}"; do
  echo "===== $ph  $(date)"
  case $ph in
    tests) python gpu/tests/test_models.py ;;
    check) python gpu/check_data.py ;;   # nothing is downloaded: only checks the existing data
    lm_hp) python gpu/plan.py lm_hp && bash gpu/run_queue.sh gpu/queues/lm_hp.txt "$PER"
           python gpu/sweep.py pick lm --size s --data enwik8 ;;
    vis_hp) python gpu/plan.py vis_hp && bash gpu/run_queue.sh gpu/queues/vis_hp.txt "$PER"
            python gpu/sweep.py pick vision --vsize s --data cifar10 ;;
    grok)  python gpu/plan.py grok && bash gpu/run_queue.sh gpu/queues/grok.txt "${JOBS_PER_GPU:-4}" ;;
    *)     python gpu/plan.py "$ph" && bash gpu/run_queue.sh "gpu/queues/$ph.txt" "$PER" ;;
  esac
  python gpu/summarize.py || true
done
