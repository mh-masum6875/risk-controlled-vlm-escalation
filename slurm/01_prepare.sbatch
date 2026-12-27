#!/bin/bash -l
#SBATCH --job-name=rcc-prepare
#SBATCH --partition=cpu-epyc
#SBATCH --qos=normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --array=1-5
#SBATCH --output=logs/%x-%A_%a.out
# Builds manifests, groups, near-duplicate clusters, the leakage filter and the YOLO + COCO exports for each dataset.
# Six names: the third rotation of the dataset-shift study is cctv_gun_shift (= cctv_gun_shift_loso_ucf), so it is not prepared twice.
# Submit from the scratch folder (logs/ is relative to it), or use slurm/run_all.sh.
set -eo pipefail   # no -u: conda activation scripts read unset variables
source "${PROJECT_DIR:-$HOME/RiskControlledCascade}/slurm/env.sh"
DATASETS=(sh17 dfire cctv_gun cctv_gun_shift cctv_gun_shift_loso_usrt)
DS=${DATASETS[$((SLURM_ARRAY_TASK_ID-1))]}
python -m rccascade prepare --dataset "$DS" --workers "$SLURM_CPUS_PER_TASK"
if [ "$DS" = "sh17" ]; then
  # head-level label audit sample: 200 heads per rule class from the pool
  python -m rccascade audit --dataset sh17 --level head --n 200
fi
