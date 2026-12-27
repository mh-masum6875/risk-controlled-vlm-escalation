#!/bin/bash -l
#SBATCH --job-name=rcc-detval
#SBATCH --partition=gpu-a100
#SBATCH --qos=normal
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --array=1-3
#SBATCH --output=logs/%x-%A_%a.out
# Scores the detector-selection split (det_val) with Qwen3-VL-4B, one dataset per task (slurm/jobs/detval.txt).
# This is the only data on which prompts, views and crop settings may be developed. Look at
# the output (rcc verifier-report), change prompts if needed, rerun, and only then run 04b_freeze.sbatch.
set -eo pipefail   # no -u: conda activation scripts read unset variables
RCC_ENV=rcc-vlm source "${PROJECT_DIR:-$HOME/RiskControlledCascade}/slurm/env.sh"
read -r DS DET VLM VIEW <<< "$(line_of slurm/jobs/detval.txt "$SLURM_ARRAY_TASK_ID")"
echo "Scoring det_val: $DS / $DET with $VLM ($VIEW)"
python -m rccascade score --dataset "$DS" --detector "$DET" --vlm "$VLM" --view "$VIEW" --split det_val
python -m rccascade score-merge --dataset "$DS" --detector "$DET" --vlm "$VLM" --view "$VIEW" --split det_val
python -m rccascade verifier-report
