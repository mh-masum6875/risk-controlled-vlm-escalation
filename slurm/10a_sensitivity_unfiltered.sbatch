#!/bin/bash -l
#SBATCH --job-name=rcc-unfiltered
#SBATCH --partition=gpu-a100
#SBATCH --qos=normal
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --array=11-13
#SBATCH --output=logs/%x-%A_%a.out
# Pool without the leakage filter, tasks 11-13 of slurm/jobs/sensitivity.txt. Per dataset: derive <ds>_unfiltered
# from the prepared manifest (rcc make-unfiltered, links the detector trained on <ds>, no retraining), extract candidates with
# that detector, score them with the frozen prompts. Evaluation is 10_sensitivity.sbatch (CPU). Needs `rcc prepare`, a trained
# detector and prompts_frozen.json (which must have been written after configs/datasets/<ds>_unfiltered.yaml existed).
# Scoring is resumable: if the task times out, resubmit the same task id and it continues from the cached parts.
set -eo pipefail   # no -u: conda activation scripts read unset variables
source "${PROJECT_DIR:-$HOME/RiskControlledCascade}/slurm/env.sh"
read -r RUN DS DET VLM VIEW <<< "$(line_of slurm/jobs/sensitivity.txt "$SLURM_ARRAY_TASK_ID")"
BASE="${DS%_unfiltered}"
echo "Unfiltered pool of $BASE: $DS / $DET with $VLM ($VIEW)"
python -m rccascade make-unfiltered --dataset "$BASE"
python -m rccascade extract --dataset "$DS" --detector "$DET" --device 0
python -m rccascade count --dataset "$DS" --detector "$DET"
conda activate "${RCC_VLM_ENV:-rcc-vlm}"
nvidia-smi
python -m rccascade score --dataset "$DS" --detector "$DET" --vlm "$VLM" --view "$VIEW"
python -m rccascade score-merge --dataset "$DS" --detector "$DET" --vlm "$VLM" --view "$VIEW"
