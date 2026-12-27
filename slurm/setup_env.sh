#!/bin/bash
# Run ONCE on the DICC login node (it needs internet):  bash slurm/setup_env.sh
# Two conda environments, because vLLM pins its own torch version:
#   rcc      detectors (Ultralytics YOLO26, RF-DETR), data preparation, calibration, figures
#   rcc-vlm  VLM scoring (vLLM, transformers)
set -eo pipefail   # no -u: conda activation scripts read unset variables
export PROJECT_DIR="${PROJECT_DIR:-$HOME/RiskControlledCascade}"
export WORK_ROOT="${WORK_ROOT:-/scr/user/$USER/rcc/work}"
export HF_HOME="${HF_HOME:-/scr/user/$USER/hf_cache}"
export YOLO_CONFIG_DIR="$WORK_ROOT/.ultralytics"   # same as in env.sh, so the font fetched here is found by jobs
mkdir -p "$WORK_ROOT/weights" "$HF_HOME" "$YOLO_CONFIG_DIR"
module purge
module load "${CONDA_MODULE:-miniconda/24.11.1}"
source "$(conda info --base)/etc/profile.d/conda.sh"
cd "$PROJECT_DIR"

conda create -y -n rcc python=3.11
conda activate rcc
pip install --upgrade pip
pip install "torch==2.6.0" "torchvision==0.21.0"
pip install "ultralytics>=8.4.0" "rfdetr>=1.6" pyarrow tqdm huggingface_hub pytest
pip install -e .
python -m pytest -q
python -m rccascade download-weights --skip-vlms
conda deactivate

conda create -y -n rcc-vlm python=3.11
conda activate rcc-vlm
pip install --upgrade pip
pip install "vllm>=0.19.1" "transformers>=4.57.0" pyarrow tqdm huggingface_hub   # 0.19.1: Gemma 4; 0.17: Qwen3.5
pip install -e .
# about 100 GB of VLM weights in $HF_HOME (the 30B-A3B model alone is about 61 GB)
python -m rccascade download-weights --skip-detectors
python - <<'EOF'
import torch, vllm, transformers
print("torch", torch.__version__, "vllm", vllm.__version__, "transformers", transformers.__version__)
EOF
echo "Environments ready. Record these versions in the paper's experimental setup."
