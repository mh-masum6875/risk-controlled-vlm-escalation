#!/bin/bash -l
#SBATCH --job-name=rcc-diag
#SBATCH --partition=gpu-a100
#SBATCH --qos=normal
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --array=1-4
#SBATCH --output=logs/%x-%A_%a.out
# Verifier diagnostics that need the GPU (slurm/jobs/diag.txt, 4 tasks): the paraphrase test on SH17 (three prompt
# paraphrases, 4,000 candidates) and the batch-1 versus scoring-batch check (1,000 candidates) on each dataset.
# Run after freeze-prompts (the paraphrase texts are part of the frozen hash). Results: $WORK_ROOT/diagnostics/*.json
set -eo pipefail   # no -u: conda activation scripts read unset variables
RCC_ENV=rcc-vlm source "${PROJECT_DIR:-$HOME/RiskControlledCascade}/slurm/env.sh"
read -r KIND DS DET VLM VIEW <<< "$(line_of slurm/jobs/diag.txt "$SLURM_ARRAY_TASK_ID")"
echo "$KIND on $DS / $DET with $VLM ($VIEW)"
python -m rccascade "$KIND" --dataset "$DS" --detector "$DET" --vlm "$VLM" --view "$VIEW"
