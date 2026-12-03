#!/usr/bin/env bash
# Submits every unfinished line of a queue file as a SLURM job array: 1 GPU per job, at most MAX at a time.
# Runs on the gateway: it only calls sbatch. The jobs run in the PyTorch Singularity image on the GPU nodes.
#
# usage:  bash gpu/slurm/submit.sh QUEUE_FILE [QOS] [TIME] [MAX]
#   QOS   test (4 h limit, high priority, for trials) | quick (1 day, default) | normal (2 days)
#   TIME  per-job time limit, default 23:00:00 (test: use 01:00:00 or less)
#   MAX   jobs at the same time, default 2 (the limit of the student partition)
# Re-running the same command later submits only what is not finished; interrupted runs resume from checkpoints.
# Settings (env, with defaults): PARTITION=student IMAGE=/shared/sets/singularity/pytorch_24.12-py3.sif
#   BDH_VISION_ROOT=/shared/sets/datasets BDH_TINYSTORIES=/shared/sets/datasets/tinystories BDH_CKPT=$HOME/bdh_ckpt
set -eu
cd "$(dirname "$0")/../.."
Q=$1
QOS=${2:-quick}
TIME=${3:-23:00:00}
MAX=${4:-2}
mkdir -p gpu/logs gpu/queues/submitted
P=gpu/queues/submitted/$(basename "$Q" .txt)_$(date +%Y%m%d_%H%M%S).txt
python3 gpu/slurm/pending.py "$Q" > "$P"
N=$(grep -c . "$P" || true)
if [ "$N" -eq 0 ]; then
  rm -f "$P"
  if [ "$(grep -cv '^\s*\(#\|$\)' "$Q" || true)" -eq 0 ]; then echo "error: $Q is empty (did plan.py fail?)"; exit 1; fi
  echo "nothing to do: every job in $Q has a result"; exit 0
fi
echo "$N jobs from $Q -> $P  (partition ${PARTITION:-student}, qos $QOS, time $TIME, $MAX at a time)"
sbatch --job-name="bdh_$(basename "$Q" .txt)" --partition="${PARTITION:-student}" --qos="$QOS" --time="$TIME" \
  --gres=gpu:1 --cpus-per-task=4 --mem=16G --array="1-$N%$MAX" --signal=B:USR1@180 \
  --output="gpu/logs/%x_%A_%a.out" \
  --export=ALL,QUEUE_FILE="$P",IMAGE="${IMAGE:-/shared/sets/singularity/pytorch_24.12-py3.sif}" \
  gpu/slurm/array_job.sh
