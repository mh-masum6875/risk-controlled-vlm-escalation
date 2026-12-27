#!/bin/bash -l
#SBATCH --job-name=rcc-train
#SBATCH --partition=gpu-a100
#SBATCH --qos=long
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=1-20
#SBATCH --output=logs/%x-%A_%a.out
# One detector per array task (slurm/jobs/train.txt, 20 tasks). qos long, 12 h (normal is capped at 8 h on DICC).
# There is no resume: a run that hits 12 h starts again from scratch; lower epochs in configs/detectors.yaml for that
# detector (the same epochs for the seed replicates of one detector), or request a longer --time within qos long.
set -eo pipefail   # no -u: conda activation scripts read unset variables
source "${PROJECT_DIR:-$HOME/RiskControlledCascade}/slurm/env.sh"
read -r DS DET <<< "$(line_of slurm/jobs/train.txt "$SLURM_ARRAY_TASK_ID")"
echo "Training $DET on $DS"
nvidia-smi
python -m rccascade train --dataset "$DS" --detector "$DET" --device 0
