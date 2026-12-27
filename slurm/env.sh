#!/bin/bash
# Sourced by every job. Edit the paths once.
# DICC notes (from the DICC Basic HPC Usage training slides; check them against your account):
#   * GPUs are requested with --gpus=1. QoS limits as we understand them: short 1 h, normal 8 h (NOT 1 day),
#     long 7 days. Training and scoring jobs therefore use --qos=long with 12 h; everything else stays inside
#     the 8 h cap of normal. tests/test_gpu_side_config.py checks every script against this.
#   * /home has a 100 GB quota; scratch (/scr/user/$USER) has ample space but may purge files that are not
#     accessed for 60 days, so copy results/ and figures/ back to /home when a stage finishes.
#   * GPUs. A "limited" account cannot use gpu-a100; ask DICC to unlock it. Fallback: Tesla V100S 32 GB.
#     That card has NO bf16 (rcc runs vLLM in float16 automatically, the dtype is recorded in every score meta),
#     has half the memory (Qwen3-VL-30B-A3B does not fit on two of them), and gives different scores from bf16:
#     do not mix hardware inside one experiment. Submit with RCC_PARTITION=<partition> bash slurm/run_all.sh ...
#     (default gpu-a100); the partition name of the fallback is: check on DICC.
#   * Python. The cluster's default Python can be 3.9 while pyproject.toml says >= 3.10. The conda environments
#     created by setup_env.sh use 3.11. If you must run on the system Python, do not `pip install -e .`
#     (pip refuses): this file puts the repository's src/ on PYTHONPATH, so `python -m rccascade ...` works anyway.
#     The package parses under 3.9 syntax, but it has only ever been run on 3.10+: treat 3.9 as untested.
#   * Logs go to $RCC_SUBMIT_DIR/logs (on scratch). Submit from there (slurm/run_all.sh does), never from /home.

export PROJECT_DIR="${PROJECT_DIR:-$HOME/RiskControlledCascade}"
export RCC_SUBMIT_DIR="${RCC_SUBMIT_DIR:-/scr/user/$USER/rcc}"
export DATA_ROOT="${DATA_ROOT:-/scr/user/$USER/rcc/data}"
export WORK_ROOT="${WORK_ROOT:-/scr/user/$USER/rcc/work}"
export HF_HOME="${HF_HOME:-/scr/user/$USER/hf_cache}"
export YOLO_CONFIG_DIR="$WORK_ROOT/.ultralytics"
export PYTHONPATH="$PROJECT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
mkdir -p "$WORK_ROOT/logs" "$RCC_SUBMIT_DIR/logs" "$HF_HOME" "$YOLO_CONFIG_DIR"

module purge
# The exact module name may differ; list them with `module avail miniconda`.
module load "${CONDA_MODULE:-miniconda/24.11.1}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${RCC_ENV:-rcc}"
cd "$PROJECT_DIR"

# Compute nodes may have no internet: weights are fetched once on the login node
# (slurm/setup_env.sh) and read from the cache afterwards.
if [ "${RCC_ONLINE:-0}" != "1" ]; then
  export HF_HUB_OFFLINE=1
fi

line_of() {  # print line N (1-based) of a job list, skipping comments
  grep -v '^\s*#' "$1" | grep -v '^\s*$' | sed -n "${2}p"
}
