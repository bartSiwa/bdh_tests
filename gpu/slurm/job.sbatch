#!/bin/bash
# SLURM job for the GPU study. Adjust partition / GPUs / time to the GMUM cluster, then:
#   sbatch gpu/slurm/job.sbatch smoke
#   sbatch gpu/slurm/job.sbatch lm_hp lm_main lm_eqtime
#SBATCH --job-name=bdh
#SBATCH --partition=CHANGE_ME
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
#SBATCH --output=gpu/logs/slurm-%j.out
set -eu
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p gpu/logs
# activate the environment, e.g.:  source ~/miniconda3/etc/profile.d/conda.sh && conda activate bdh
nvidia-smi
bash gpu/run_all.sh "$@"
