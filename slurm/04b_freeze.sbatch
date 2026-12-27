#!/bin/bash -l
#SBATCH --job-name=rcc-freeze
#SBATCH --partition=cpu-epyc
#SBATCH --qos=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%A.out
# Freezes prompts, views, crop parameters and answer parsing: writes $WORK_ROOT/prompts_frozen.json with a hash.
# Run it ONCE, after the prompts have been developed on det_val and BEFORE any pool frame is scored. Pool scoring
# and evaluation refuse to run without the file or with a different hash. It covers every dataset config in
# configs/datasets/ (all of them, including cctv_gun_shift_loso_ucf which is not trained separately).
set -eo pipefail   # no -u: conda activation scripts read unset variables
source "${PROJECT_DIR:-$HOME/RiskControlledCascade}/slurm/env.sh"
python -m rccascade freeze-prompts
cat "$WORK_ROOT/prompts_frozen.json" | python -c "import json,sys; d=json.load(sys.stdin); print('FROZEN hash', d['hash']); print('datasets', sorted(d['datasets']))"
