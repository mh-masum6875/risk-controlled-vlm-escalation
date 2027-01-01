#!/bin/bash
#SBATCH --job-name=crop_verifiers_dfire
#SBATCH --partition=cpu-epyc-genoa
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/crop_verifiers_dfire_%j.log
# Cheap crop verifiers on D-Fire top candidates, same scene-clustered folds as the fusion analysis:
#   (1) logistic head on frozen detector (YOLO26-S) embeddings, (2) SigLIP zero-shot, (3) SigLIP linear probe.
# Pools: frozen D-Fire yolo26s and rfdetr-s, merged D-Fire yolo26s and rfdetr-s.
set -u
R=${RCC_ROOT:?set RCC_ROOT to the project folder}
PY=$R/environments/detectors/bin/python
PYV=$R/environments/vlm_cuda12/bin/python
W=$R/outputs
C=$R/certify
cd "$C"
YW=$R/outputs/detectors/dfire/yolo26s/best.pt
echo "frozen yolo26s weights: $YW"
for spec in "$1 $2"; do
  set -- $spec; ds=$1; det=$2; out=$C/crop_verifiers/$ds/$det
  mkdir -p "$out"
  $PY sup_verifier.py export "$W" "$ds" "$det" "$out"
  if [ -n "$YW" ]; then
    $PY sup_verifier.py embed "$W" "$ds" "$det" "$out" "$YW"
    $PY sup_verifier.py save "$W" "$ds" "$det" "$out" "$YW" sup-yolofeat sup_scores.csv
  fi
  $PYV sup_verifier.py siglip "$W" "$ds" "$det" "$out" $R/cache/siglip-base-patch16-224
  $PY sup_verifier.py save "$W" "$ds" "$det" "$out" x siglip-zeroshot siglip_zs_scores.csv
  $PY sup_verifier.py save "$W" "$ds" "$det" "$out" x siglip-probe siglip_probe_scores.csv
done
echo ALL_DONE
