#!/bin/bash -l
#SBATCH --job-name=rcc-bench
#SBATCH --partition=gpu-a100
#SBATCH --qos=normal
#SBATCH --gpus=2            # two GPUs for the 30B-A3B verifier (tensor parallel); the rest use GPU 0
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --exclusive
#SBATCH --output=logs/%x-%A.out
# Latency on an otherwise idle A100 node (exclusive) for every detector and every VLM, then end-to-end alert latency.
# Protocol: preloaded images, identical post-processing for all detectors, warm-up, random candidates
# inside the verification band stratified by dataset, image preparation inside the timed region. Needs the pool
# candidates (03_extract) of the detectors; it does NOT need VLM scores, but it reads prompts, so run it after freezing.
set -eo pipefail   # no -u: conda activation scripts read unset variables
source "${PROJECT_DIR:-$HOME/RiskControlledCascade}/slurm/env.sh"
for DET in yolo26s yolo26m rfdetr-s rfdetr-m; do
  python -m rccascade bench --dataset sh17 --detector "$DET"
done
for DS in dfire cctv_gun; do      # detector timing on the other datasets (end-to-end simulation)
  python -m rccascade bench --dataset "$DS" --detector yolo26s
done
conda activate rcc-vlm
for VLM in qwen3vl-2b qwen3vl-4b qwen3vl-8b qwen3vl-30b-a3b qwen35-4b gemma4-e4b; do
  python -m rccascade bench --dataset sh17 --detector yolo26s --vlm "$VLM" --skip-detector \
    --also-datasets dfire cctv_gun || echo "VLM bench failed for $VLM"
done
for DS in sh17 dfire cctv_gun; do
  python -m rccascade bench-e2e --dataset "$DS" --detector yolo26s --vlm qwen3vl-4b --view crop_scene_def \
    || echo "bench-e2e failed for $DS"
done
