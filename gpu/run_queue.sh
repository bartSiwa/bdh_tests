#!/usr/bin/env bash
# Run every line of a command file, N jobs at a time, one GPU each (round-robin over visible GPUs).
# usage: bash gpu/run_queue.sh QUEUE_FILE [JOBS_PER_GPU]
# Lines whose result JSON already exists are skipped, so the script can be restarted after a crash.
# Logs: gpu/logs/<tag>.log
set -u
Q=$1
PER=${2:-1}
cd "$(dirname "$0")/.."
mkdir -p gpu/logs
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  IFS=',' read -ra GPUS <<< "$CUDA_VISIBLE_DEVICES"
else
  mapfile -t GPUS < <(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null)
fi
[ ${#GPUS[@]} -eq 0 ] && GPUS=(cpu)
SLOTS=$(( ${#GPUS[@]} * PER ))
echo "queue $Q: $(grep -c . "$Q") jobs, GPUs: ${GPUS[*]}, $SLOTS at a time"

run_one() {
  local slot=$1; shift
  local cmd="$*"
  local tag out
  tag=$(sed -E 's/.*--tag ([^ ]+).*/\1/' <<< "$cmd")
  out=$(sed -nE 's/.*--out ([^ ]+).*/\1/p' <<< "$cmd")
  if [ -z "$out" ]; then  # each script's default output directory
    case "$cmd" in *grokking.py*) out=grok ;; *train_vision.py*) out=vision ;; *) out=lm ;; esac
  fi
  if [ -f "gpu/results/$out/$tag.json" ]; then echo "skip $tag"; return; fi
  local gpu=${GPUS[$(( slot % ${#GPUS[@]} ))]}
  echo "[$(date +%H:%M)] gpu $gpu: $tag"
  local pre=""
  [ "$gpu" != cpu ] && pre="CUDA_VISIBLE_DEVICES=$gpu "
  if ! eval "$pre$cmd" > "gpu/logs/$tag.log" 2>&1 < /dev/null; then echo "!! $tag failed, see gpu/logs/$tag.log"; fi
}

declare -a PIDS
free_slot() {  # prints a slot whose previous job has finished
  while true; do
    for ((s = 0; s < SLOTS; s++)); do
      if [ -z "${PIDS[$s]:-}" ] || ! kill -0 "${PIDS[$s]}" 2>/dev/null; then echo $s; return; fi
    done
    sleep 5
  done
}

while IFS= read -r line; do
  [ -z "$line" ] && continue
  [[ "$line" == \#* ]] && continue
  s=$(free_slot)
  run_one "$s" "$line" &
  PIDS[$s]=$!
  sleep 2
done < "$Q"
wait
echo "queue $Q done"
