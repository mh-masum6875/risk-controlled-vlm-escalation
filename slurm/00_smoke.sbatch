#!/bin/bash -l
#SBATCH --job-name=rcc-smoke
#SBATCH --partition=gpu-a100
#SBATCH --qos=normal
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%A.out
# End-to-end smoke test on 300 SH17 images, in a separate work folder ($WORK_ROOT/smoke, which also holds its own
# prompts_frozen.json). Run this first and send the log back: it checks every library call (Ultralytics, RF-DETR,
# vLLM, transformers) on DICC and every command of the final protocol.
# Submit from the scratch folder:  cd /scr/user/$USER/rcc && mkdir -p logs && sbatch $PROJECT_DIR/slurm/00_smoke.sbatch
# Required checks stop the script. Optional checks (TensorRT export, benchmarks) are reported at the end instead,
# because they depend on libraries that may be missing on the node.
set -eo pipefail   # no -u: conda activation scripts read unset variables
source "${PROJECT_DIR:-$HOME/RiskControlledCascade}/slurm/env.sh"
export WORK_ROOT="$WORK_ROOT/smoke"
OPTIONAL_FAILED=""
optional() { "$@" || { echo "OPTIONAL CHECK FAILED: $*"; OPTIONAL_FAILED="$OPTIONAL_FAILED | $*"; }; }
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv || true

# 1. data, detectors, candidates (pool and the det_val split used for prompt development)
python -m rccascade prepare --dataset sh17 --limit 300 --workers 8
python -m rccascade train --dataset sh17 --detector yolo26s --smoke
python -m rccascade extract --dataset sh17 --detector yolo26s --limit 80
python -m rccascade extract --dataset sh17 --detector yolo26s --splits det_val --limit 40
python -m rccascade train --dataset sh17 --detector rfdetr-s --smoke
python -m rccascade extract --dataset sh17 --detector rfdetr-s --limit 40
python -m rccascade count --dataset sh17 --detector yolo26s

# 2. prompt development split first, then freeze, then the pool (pool scoring refuses without prompts_frozen.json)
conda activate rcc-vlm
python -m rccascade score --dataset sh17 --detector yolo26s --vlm qwen3vl-4b --view crop_scene_def --split det_val --limit 16
python -m rccascade score-merge --dataset sh17 --detector yolo26s --vlm qwen3vl-4b --view crop_scene_def --split det_val
python -m rccascade freeze-prompts --datasets sh17
python -m rccascade verifier-report
test -s "$WORK_ROOT/prompts_frozen.json"

python -m rccascade score --dataset sh17 --detector yolo26s --vlm qwen3vl-2b --view crop_scene_def --limit 64
python -m rccascade score --dataset sh17 --detector yolo26s --vlm qwen3vl-2b --view crop --backend hf --limit 8
# the two other VLM families: checks that thinking is off (the first token must be Yes or No)
python -m rccascade score --dataset sh17 --detector yolo26s --vlm qwen35-4b --view crop_scene_def --limit 16
python -m rccascade score --dataset sh17 --detector yolo26s --vlm gemma4-e4b --view crop_scene_def --limit 16
python -m rccascade score-merge --dataset sh17 --detector yolo26s --vlm qwen3vl-2b --view crop_scene_def

# 3. diagnostics that need the verifier (small n)
python -m rccascade paraphrase-test --dataset sh17 --detector yolo26s --vlm qwen3vl-2b --view crop_scene_def --n 32
python -m rccascade batch-check --dataset sh17 --detector yolo26s --vlm qwen3vl-2b --view crop_scene_def --n 32
optional python -m rccascade bench --dataset sh17 --detector yolo26s --vlm qwen3vl-2b --skip-detector

# 4. evaluation, backend equivalence and detector latency (detector environment)
conda activate rcc
python -m rccascade evaluate --dataset sh17 --detector yolo26s --vlm qwen3vl-2b --view crop_scene_def \
  --experiment configs/experiment_smoke.yaml
optional python -m rccascade bench-equiv --dataset sh17 --detector yolo26s --n-frames 20
optional python -m rccascade bench-equiv --dataset sh17 --detector rfdetr-s --n-frames 20
optional python -m rccascade bench --dataset sh17 --detector yolo26s
optional python -m rccascade bench-e2e --dataset sh17 --detector yolo26s --vlm qwen3vl-2b --view crop_scene_def
echo "SMOKE TEST PASSED"
if [ -n "$OPTIONAL_FAILED" ]; then echo "OPTIONAL CHECKS FAILED: $OPTIONAL_FAILED"; fi
