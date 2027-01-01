#!/bin/bash
#SBATCH --partition=cpu-epyc-genoa
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=logs/av_%x_%j.log
R=${RCC_ROOT:?set RCC_ROOT to the project folder}
cd $R/certify
$R/environments/detectors/bin/python alarm_verifiers.py $R/outputs $1 $2 av_$1_$2 qwen3vl-4b sup-yolofeat siglip-zeroshot siglip-probe qwen3vl-4b+sup-yolofeat qwen3vl-4b+siglip-probe
