#!/bin/bash -l
#SBATCH --job-name=rcc-extract
#SBATCH --partition=gpu-a100
#SBATCH --qos=normal
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --array=1-20
#SBATCH --output=logs/%x-%A_%a.out
# Runs each trained detector over the pool and saves candidates (slurm/jobs/train.txt, 21 tasks). frames.parquet carries
# the manifest group columns and the per-class ground-truth counts. For YOLO26-S the detector-selection split (det_val)
# is extracted as well (candidates_det_val.parquet), which 04a_score_detval needs for prompt development.
set -eo pipefail   # no -u: conda activation scripts read unset variables
source "${PROJECT_DIR:-$HOME/RiskControlledCascade}/slurm/env.sh"
read -r DS DET <<< "$(line_of slurm/jobs/train.txt "$SLURM_ARRAY_TASK_ID")"
python -m rccascade extract --dataset "$DS" --detector "$DET" --device 0
if [ "$DET" = "yolo26s" ]; then
  python -m rccascade extract --dataset "$DS" --detector "$DET" --device 0 --splits det_val
fi
python -m rccascade count --dataset "$DS" --detector "$DET"
