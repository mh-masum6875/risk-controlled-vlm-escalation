#!/bin/bash
# Submit the pipeline with dependencies, in two stages because prompt development is a human step:
#
#   bash slurm/run_all.sh stage1   prepare -> train -> extract -> score det_val            (then STOP)
#   ... look at the det_val output (rcc verifier-report), change prompts if needed, rerun 04a if you did ...
#   bash slurm/run_all.sh stage2   freeze prompts -> score pool -> evaluate -> figures/report, bench, diagnostics, equiv
#   bash slurm/run_all.sh all      both stages at once; the freeze then happens automatically with whatever prompts
#                                  are in configs/ at that time (only if you accept the current prompts)
#   bash slurm/run_all.sh sensitivity   OPTIONAL, after stage2 has finished: the sensitivity runs of slurm/jobs/sensitivity.txt
#                                  (unit, group, iou03, hoeffding on cached scores; unfiltered pools extracted and scored first)
#   RCC_SENSITIVITY=1 bash slurm/run_all.sh stage2|all   submits the sensitivity runs behind the main scoring as well
#
# Run the smoke test first (sbatch slurm/00_smoke.sbatch) and check its log.
# Jobs are submitted from the scratch folder $RCC_SUBMIT_DIR (default /scr/user/$USER/rcc), so logs/ is on scratch.
# GPU partition: RCC_PARTITION (default gpu-a100). The V100S fallback has no bf16 and cannot hold the 30B-A3B model.
set -euo pipefail
STAGE="${1:-}"
case "$STAGE" in stage1|stage2|all|sensitivity) ;; *) echo "usage: bash slurm/run_all.sh stage1|stage2|all|sensitivity"; exit 2;; esac
export PROJECT_DIR="${PROJECT_DIR:-$HOME/RiskControlledCascade}"
export RCC_SUBMIT_DIR="${RCC_SUBMIT_DIR:-/scr/user/$USER/rcc}"
PART="${RCC_PARTITION:-gpu-a100}"
S="$PROJECT_DIR/slurm"
mkdir -p "$RCC_SUBMIT_DIR/logs"
cd "$RCC_SUBMIT_DIR"
# afterany: a stage starts when every task of the previous array has ENDED, failed or not, so one failed task does not
# leave the rest of the pipeline waiting forever (afterok would). A task whose input is missing then fails at once
# with a clear error; rerun it alone with --array=N.
GPU="--partition=$PART"
if [ "$STAGE" = "stage1" ] || [ "$STAGE" = "all" ]; then
  p=$(sbatch --parsable "$S/01_prepare.sbatch")                                              # 6 datasets
  t=$(sbatch --parsable --dependency=afterany:$p $GPU "$S/02_train.sbatch")                   # 21 trainings, qos long
  e=$(sbatch --parsable --dependency=afterany:$t $GPU "$S/03_extract.sbatch")                 # 21 extractions (+ det_val for YOLO26-S)
  d=$(sbatch --parsable --dependency=afterany:$e $GPU "$S/04a_score_detval.sbatch")           # 3 det_val scoring tasks
  echo "stage1: prepare=$p train=$t extract=$e score_detval=$d"
  DEP_STAGE2="afterok:$d"
else
  DEP_STAGE2=""
fi
f=""; s=""; s2=""
if [ "$STAGE" = "stage2" ] || [ "$STAGE" = "all" ]; then
  FREEZE_DEP=""
  if [ -n "${DEP_STAGE2:-}" ]; then FREEZE_DEP="--dependency=$DEP_STAGE2"; fi
  f=$(sbatch --parsable $FREEZE_DEP "$S/04b_freeze.sbatch")
  s=$(sbatch --parsable --dependency=afterok:$f $GPU "$S/04_score.sbatch")                              # tasks 1-37, 41-42, one GPU
  s2=$(sbatch --parsable --dependency=afterok:$f $GPU --gpus=2 --array=38-40 "$S/04_score.sbatch")      # 30B-A3B, two GPUs
  v=$(sbatch --parsable --dependency=afterany:$s:$s2 "$S/05_evaluate.sbatch")                           # 42 evaluations
  b=$(sbatch --parsable --dependency=afterok:$f $GPU "$S/06_bench.sbatch")
  q=$(sbatch --parsable --dependency=afterok:$f $GPU "$S/09_equiv.sbatch")
  g=$(sbatch --parsable --dependency=afterany:$s:$s2 $GPU "$S/08_diagnostics.sbatch")
  r=$(sbatch --parsable --dependency=afterany:$v:$b:$g "$S/07_figures.sbatch")
  echo "stage2: freeze=$f score=$s score_2gpu=$s2 evaluate=$v bench=$b equiv=$q diagnostics=$g figures=$r"
fi
# Optional sensitivity stage: lines 1-10 of sensitivity.txt need only the cached scores; lines 11-13 (unfiltered
# pools) are extracted and scored on the GPU first (10a, qos normal, 8 h, resumable), then evaluated on CPU.
if [ "$STAGE" = "sensitivity" ] || { [ "${RCC_SENSITIVITY:-0}" = "1" ] && [ "$STAGE" != "stage1" ]; }; then
  DEP_U=""; DEP_C=""
  if [ -n "$f" ]; then DEP_U="--dependency=afterok:$f"; fi
  if [ -n "$s" ]; then DEP_C="--dependency=afterany:$s:$s2"; fi
  u=$(sbatch --parsable $DEP_U $GPU "$S/10a_sensitivity_unfiltered.sbatch")                              # tasks 11-13
  c=$(sbatch --parsable $DEP_C --array=1-10 "$S/10_sensitivity.sbatch")                                  # cached scores
  cu=$(sbatch --parsable --dependency=afterok:$u --array=11-13 "$S/10_sensitivity.sbatch")               # unfiltered pools
  echo "sensitivity: unfiltered_prep=$u evaluate=$c evaluate_unfiltered=$cu"
fi
echo "Watch with: squeue -u $USER   and   tail -f $RCC_SUBMIT_DIR/logs/*.out"
