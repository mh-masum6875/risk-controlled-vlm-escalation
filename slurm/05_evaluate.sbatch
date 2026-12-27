#!/bin/bash -l
#SBATCH --job-name=rcc-evaluate
#SBATCH --partition=cpu-epyc
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=1-41
#SBATCH --output=logs/%x-%A_%a.out
# Calibration/test splits for every method (CPU only: it works from cached scores). 42 tasks (slurm/jobs/score.txt).
# Datasets named cctv_gun_shift* (tasks 25, 41, 42) run the dataset-shift study (rcc shift); all others rcc evaluate.
# Both refuse VLM scores whose prompt hash differs from prompts_frozen.json.
set -eo pipefail   # no -u: conda activation scripts read unset variables
source "${PROJECT_DIR:-$HOME/RiskControlledCascade}/slurm/env.sh"
read -r DS DET VLM VIEW <<< "$(line_of slurm/jobs/score.txt "$SLURM_ARRAY_TASK_ID")"
python -m rccascade score-merge --dataset "$DS" --detector "$DET" --vlm "$VLM" --view "$VIEW"
case "$DS" in
  cctv_gun_shift*)
    python -m rccascade shift --dataset "$DS" --detector "$DET" --vlm "$VLM" --view "$VIEW" ;;
  *)
    python -m rccascade evaluate --dataset "$DS" --detector "$DET" --vlm "$VLM" --view "$VIEW" ;;
esac
