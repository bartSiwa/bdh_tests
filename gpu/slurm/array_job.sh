#!/usr/bin/env bash
# One array task = one line of the queue file, run inside the Singularity image. Started by submit.sh.
set -u
cd "${SLURM_SUBMIT_DIR}"
LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$QUEUE_FILE")
export BDH_VISION_ROOT=${BDH_VISION_ROOT:-/shared/sets/datasets}
export BDH_TINYSTORIES=${BDH_TINYSTORIES:-/shared/sets/datasets/tinystories}
export BDH_CKPT=${BDH_CKPT:-$HOME/bdh_ckpt}
export PYTHONNOUSERSITE=1  # ignore packages in ~/.local: use only the image's PyTorch
mkdir -p "$BDH_CKPT"
echo "[$(date)] $(hostname) gpu=${CUDA_VISIBLE_DEVICES:-?}: $LINE"
# SLURM sends USR1 3 minutes before the time limit (--signal=B:USR1@180): pass it to Python, which then
# saves a checkpoint and exits; the task is then requeued and continues from the checkpoint.
TAG=$(sed -nE 's/.*--tag ([^ ]+).*/\1/p' <<< "$LINE")
singularity exec --nv -B /shared/sets/datasets "$IMAGE" bash -c "$LINE" &
CHILD=$!
STOPPED=0
# Signal only the Python process of this job: tags are unique (another job may run on the same node), and
# only processes named python* (the singularity starter has the same arguments in its command line).
forward() {
  STOPPED=1
  for pid in $(pgrep -u "$(id -u)" -f -- "--tag ${TAG}( |$)"); do
    case "$(ps -o comm= -p "$pid")" in python*) kill -USR1 "$pid" ;; esac
  done
}
trap forward USR1
wait "$CHILD"; RC=$?
while kill -0 "$CHILD" 2>/dev/null; do wait "$CHILD"; RC=$?; done  # wait was interrupted by the signal
echo "[$(date)] exit code $RC"
if [ $STOPPED -eq 1 ]; then
  echo "stopped by the time limit: requeueing (continues from the checkpoint)"
  scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}" || echo "requeue failed: re-run submit.sh later"
fi
exit $RC
