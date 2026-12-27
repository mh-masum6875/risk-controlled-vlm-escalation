#!/bin/bash -l
#SBATCH --job-name=rcc-score
#SBATCH --partition=gpu-a100
#SBATCH --qos=long
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=1-37,41
#SBATCH --output=logs/%x-%A_%a.out
# One (dataset, detector, VLM, view) per array task (slurm/jobs/score.txt, 41 tasks). Needs prompts_frozen.json
# (04b_freeze.sbatch). qos long, 12 h. Scoring is resumable: if a task times out, resubmit the same task id and it
# continues from the cached parts. To split one large task over several GPUs:
#   NUM_SHARDS=4 SHARD=<0..3> sbatch --array=<id> ...   (one copy per shard, then score-merge; see the runbook)
# Tasks 38-40 (qwen3vl-30b-a3b) need two GPUs:  sbatch --gpus=2 --array=38-40 slurm/04_score.sbatch
# (the default array here is 1-37 and 41: one GPU each)
set -eo pipefail   # no -u: conda activation scripts read unset variables
RCC_ENV=rcc-vlm source "${PROJECT_DIR:-$HOME/RiskControlledCascade}/slurm/env.sh"
read -r DS DET VLM VIEW <<< "$(line_of slurm/jobs/score.txt "$SLURM_ARRAY_TASK_ID")"
echo "Scoring $DS / $DET with $VLM ($VIEW)"
nvidia-smi
python -m rccascade score --dataset "$DS" --detector "$DET" --vlm "$VLM" --view "$VIEW" \
  --shard "${SHARD:-0}" --num-shards "${NUM_SHARDS:-1}"
if [ "${NUM_SHARDS:-1}" = "1" ]; then
  python -m rccascade score-merge --dataset "$DS" --detector "$DET" --vlm "$VLM" --view "$VIEW"
fi
