#!/bin/bash -l
#SBATCH --job-name=rcc-figures
#SBATCH --partition=cpu-epyc
#SBATCH --qos=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%A.out
# Figures, qualitative grids, verifier report and paper tables (rcc report), then a small backup into /home.
set -eo pipefail   # no -u: conda activation scripts read unset variables
source "${PROJECT_DIR:-$HOME/RiskControlledCascade}/slurm/env.sh"
for DET in yolo26s yolo26m rfdetr-s rfdetr-m; do
  python -m rccascade figures --detector "$DET" --vlm qwen3vl-4b --view crop_scene_def
done
for DS in sh17 dfire cctv_gun; do
  python -m rccascade qualitative --dataset "$DS" --detector yolo26s --vlm qwen3vl-4b --view crop_scene_def || true
done
python -m rccascade verifier-report
python -m rccascade report
# scratch may purge files unused for 60 days (unverified; /lustre was documented to): keep a copy of the small outputs in /home
mkdir -p "$PROJECT_DIR/results_backup"
rsync -a --include='*/' --include='*.csv' --include='*.json' --include='*.pdf' --include='*.png' --include='*.md' --include='*.tex' --exclude='*' \
  "$WORK_ROOT/results" "$WORK_ROOT/figures" "$WORK_ROOT/bench" "$WORK_ROOT/report" "$WORK_ROOT/diagnostics" "$PROJECT_DIR/results_backup/"
cp "$WORK_ROOT/prompts_frozen.json" "$PROJECT_DIR/results_backup/" || true
