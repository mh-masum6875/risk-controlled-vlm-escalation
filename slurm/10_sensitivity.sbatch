#!/bin/bash -l
#SBATCH --job-name=rcc-sensitivity
#SBATCH --partition=cpu-epyc
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=1-13
#SBATCH --output=logs/%x-%A_%a.out
# Sensitivity evaluations, one line of slurm/jobs/sensitivity.txt per task (CPU only: it works from cached
# candidates and scores). Task = experiment config configs/experiment_<run>.yaml, which writes to $WORK_ROOT/results_<run>/,
# never to results/. Tasks 11-13 (unfiltered pools) need 10a_sensitivity_unfiltered.sbatch to have run first.
# Refuses VLM scores whose prompt hash differs from prompts_frozen.json, like 05_evaluate.
set -eo pipefail   # no -u: conda activation scripts read unset variables
source "${PROJECT_DIR:-$HOME/RiskControlledCascade}/slurm/env.sh"
read -r RUN DS DET VLM VIEW <<< "$(line_of slurm/jobs/sensitivity.txt "$SLURM_ARRAY_TASK_ID")"
echo "Sensitivity $RUN: $DS / $DET with $VLM ($VIEW)"
python -m rccascade score-merge --dataset "$DS" --detector "$DET" --vlm "$VLM" --view "$VIEW"
python -m rccascade evaluate --dataset "$DS" --detector "$DET" --vlm "$VLM" --view "$VIEW" \
  --experiment "configs/experiment_${RUN}.yaml"
