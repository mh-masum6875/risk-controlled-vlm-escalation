#!/bin/bash
# Pyro-SDIS cross-fitted pool on the 3090: prepare, camera groups, five folds, YOLO26-S train/extract
# (env Risk_maidul), Qwen3-VL-4B scoring (env Risk_maidul_vlm, same settings as the other pools), merge.
# R is the project folder (code/ holds this repository). Rerun to resume; each finished step leaves logs/pyro_done_<step>.
R=/media/vct/Development/MaidulRiskControlledCascade; cd $R || exit 1; mkdir -p logs
B=/home/vct/MaidulRiskControlledCascade_results_backup; mkdir -p $B
isdone() { [ -f logs/pyro_done_$1 ]; }
mark() { touch logs/pyro_done_$1; echo "== $1 done $(date)"; }
echo "== start $(date)"
(
  source $R/rcc_env.sh
  if ! isdone prepare; then
    rm -f $R/outputs/datasets/pyro_sdis/manifest.jsonl.phash
    python -m rccascade prepare --dataset pyro_sdis --skip-export || exit 1
    python $R/pyro_sdis/merge_camera.py pyro_sdis || exit 1
    mark prepare
  fi
  if ! isdone folds; then
    python -m rccascade.data.cv_folds --dataset pyro_sdis --folds 5 || exit 1
    cp code/configs/datasets/pyro_sdis_cv?.yaml configs_3090/datasets/ || exit 1
    mark folds
  fi
  for i in 0 1 2 3 4; do
    ds=pyro_sdis_cv$i
    isdone train_$ds && continue
    echo "== $ds train start $(date)"
    RCC_RESUME=1 python -m rccascade train --dataset $ds --detector yolo26s --device 0 || exit 1
    python -m rccascade extract --dataset $ds --detector yolo26s --device 0 || exit 1
    python -m rccascade count --dataset $ds --detector yolo26s || exit 1
    tar czf $B/${ds}_yolo26s.tgz outputs/detectors/$ds/yolo26s/best.pt outputs/detectors/$ds/yolo26s/run/results.csv outputs/candidates/$ds
    mark train_$ds
  done
) || exit 1
(
  source $R/miniforge3/etc/profile.d/conda.sh; conda activate Risk_maidul_vlm
  export PROJECT_DIR=$R/code DATA_ROOT=$R/data WORK_ROOT=$R/outputs HF_HOME=$R/cache/huggingface XDG_CACHE_HOME=$R/cache \
    VLLM_CACHE_ROOT=$R/cache/vllm TRITON_CACHE_DIR=$R/cache/triton RCC_CONFIG_DIR=$R/code/configs PYTHONPATH=$R/code/src \
    PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn \
    RCC_FROZEN_PATH=$R/outputs/prompts_frozen_pyro.json
  if ! isdone freeze; then
    python $R/pyro_sdis/freeze_pyro.py $RCC_FROZEN_PATH $R/xfer_in/prompts_frozen_dicc.json || exit 1
    mark freeze
  fi
  for i in 0 1 2 3 4; do
    ds=pyro_sdis_cv$i
    isdone scored_$ds && continue
    echo "== score $ds start $(date)"
    VLLM_ENABLE_V1_MULTIPROCESSING=0 python $R/pyro_sdis/vllm_nonnvml.py score --dataset $ds --detector yolo26s --vlm qwen3vl-4b --view crop --shard 0 --num-shards 1 || exit 1
    python -m rccascade score-merge --dataset $ds --detector yolo26s --vlm qwen3vl-4b --view crop || exit 1
    tar czf $B/${ds}_vlm_scores.tgz outputs/vlm_scores/$ds
    mark scored_$ds
  done
  if ! isdone merge; then
    python -m rccascade.data.cv_merge --dataset pyro_sdis --detector yolo26s --vlm qwen3vl-4b --view crop || exit 1
    tar czf $B/pyro_sdis_cvall.tgz outputs/candidates/pyro_sdis_cvall outputs/vlm_scores/pyro_sdis_cvall
    mark merge
  fi
) || exit 1
echo "== all done $(date)"
