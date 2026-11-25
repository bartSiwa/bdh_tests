#!/usr/bin/env bash
# Whole GPU study, phase by phase. Safe to re-run: finished jobs (result JSON exists) are skipped.
# usage: bash gpu/run_all.sh [PHASE ...]       default: every phase in order
#   e.g. bash gpu/run_all.sh smoke             then  python gpu/plan.py estimate
# JOBS_PER_GPU=2 bash gpu/run_all.sh grok      (small jobs can share a GPU)
set -eu
cd "$(dirname "$0")/.."
PER=${JOBS_PER_GPU:-1}
PHASES=("$@")
[ ${#PHASES[@]} -eq 0 ] && PHASES=(tests data smoke lm_hp lm_main lm_eqtime grok vis_hp vis_main vis_eqtime)
for ph in "${PHASES[@]}"; do
  echo "===== $ph  $(date)"
  case $ph in
    tests) python gpu/tests/test_models.py ;;
    data)  python gpu/prepare_text.py enwik8 text8 wikitext103 shakespeare
           python -c "import torchvision as t, os; r=os.path.join(os.environ.get('BDH_DATA','data'),'vision')
for c in (t.datasets.MNIST, t.datasets.FashionMNIST, t.datasets.CIFAR10, t.datasets.CIFAR100):
    [c(r, train=s, download=True) for s in (True, False)]
[t.datasets.SVHN(r, split=s, download=True) for s in ('train', 'test')]" ;;
    lm_hp) python gpu/plan.py lm_hp && bash gpu/run_queue.sh gpu/queues/lm_hp.txt "$PER"
           python gpu/sweep.py pick lm --size s --data enwik8 ;;
    vis_hp) python gpu/plan.py vis_hp && bash gpu/run_queue.sh gpu/queues/vis_hp.txt "$PER"
            python gpu/sweep.py pick vision --vsize s --data cifar10 ;;
    grok)  python gpu/plan.py grok && bash gpu/run_queue.sh gpu/queues/grok.txt "${JOBS_PER_GPU:-4}" ;;
    *)     python gpu/plan.py "$ph" && bash gpu/run_queue.sh "gpu/queues/$ph.txt" "$PER" ;;
  esac
  python gpu/summarize.py || true
done
