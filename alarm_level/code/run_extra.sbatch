#!/bin/bash
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/extra_%j.log
# Latency of the crop-view verifiers and the cross-dataset test on Pyro-SDIS.
set -o pipefail
R=${RCC_ROOT:?set RCC_ROOT to the project folder}
source $R/code/slurm/env.sh
cd $R/certify
E=$R/environments
$E/detectors/bin/python crossdata.py prepare $R
$E/detectors/bin/python crossdata.py detect $R
source $E/vlm_cuda12/bin/activate
python -m rccascade bench --dataset dfire --detector yolo26s --vlm qwen3vl-4b --view crop --skip-detector || echo "bench failed"
python crossdata.py vlm $R
python time_cheap_verifiers.py crop_verifiers/dfire/yolo26s/cands.csv $R/cache/siglip-base-patch16-224 x latency_siglip.json siglip
deactivate
$E/detectors/bin/python time_cheap_verifiers.py crop_verifiers/dfire/yolo26s/cands.csv x $R/outputs/detectors/dfire/yolo26s/best.pt latency_yolofeat.json yolo
$E/detectors/bin/python crossdata.py eval $R
echo EXTRA_DONE
