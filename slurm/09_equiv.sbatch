#!/bin/bash -l
#SBATCH --job-name=rcc-equiv
#SBATCH --partition=gpu-a100
#SBATCH --qos=normal
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --array=1-6
#SBATCH --output=logs/%x-%A_%a.out
# Backend equivalence (slurm/jobs/equiv.txt, 6 tasks): the candidates used for calibration come from PyTorch FP16
# (YOLO26) / unoptimised RF-DETR; this compares them with the deployed TensorRT FP16 engine / optimize_for_inference
# on 500 random pool frames. Needs TensorRT in the rcc environment (the YOLO tasks stop with a message if not).
set -eo pipefail   # no -u: conda activation scripts read unset variables
source "${PROJECT_DIR:-$HOME/RiskControlledCascade}/slurm/env.sh"
read -r DS DET <<< "$(line_of slurm/jobs/equiv.txt "$SLURM_ARRAY_TASK_ID")"
python -m rccascade bench-equiv --dataset "$DS" --detector "$DET"
