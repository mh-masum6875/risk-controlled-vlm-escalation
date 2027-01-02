# Alarm-level vision-language rescoring

Code and results for the paper "Vision-language rescoring of top-ranked detections for risk-controlled safety alerts".

## What is here

- `code/alarm_verifiers.py` builds frame features from the detector candidates, adds one or more verifier scores for the top-ranked candidate of each frame, fits the cross-fitted gradient-boosted frame classifier on scene-disjoint folds, and writes the false-alert frontier, paired frame-bootstrap contrasts and the exact-binomial risk-control results.
- `code/reanalysis.py` produces the statistics reported in the paper: false-alert rates at 10 % miss read from the lower convex hull, paired differences on the hull with 95 % intervals from a scene-cluster bootstrap, the confidence-region arms together with an automatic-acceptance cascade (every frame with S ≥ 0.6 alerts), and the exact-binomial calibration and population-truth check with the development and testing subsets of the calibration part separated by scene cluster.
- `code/cross_detector.py` compares two detectors on the same frozen D-Fire frames with the same hull and scene-cluster bootstrap (`results/reanalysis/cross_detector_frozen.csv`, Section 5.6).
- `code/ablation_cg.py` runs the confidence-region intervention (uncertain only, confident only, random at the confident budget, all top-ranked, permuted answers, veto only).
- `code/popcheck.py` runs the population-truth check of the calibration procedure on saved scores.
- `code/sup_verifier.py` exports the top-ranked crops and computes the cheaper verifiers: a logistic head on YOLO26-S embeddings, SigLIP zero-shot and a SigLIP linear probe.
- `code/crossdata.py` runs the cross-dataset test on Pyro-SDIS, and `code/time_cheap_verifiers.py` measures per-crop latency.
- `code/fig4_export.py` selects the example crops, and `code/make_figures.py` draws Figs. 1 to 4.
- `code/*.sbatch` are the Slurm scripts used on the cluster. Set `RCC_ROOT` to the project folder before submitting.
- `results/reanalysis/<pool>_<detector>/` holds the tables behind Tables 2 to 5 and the text: `hull_rates.csv`, `hull_paired.csv`, `risk_control_clusterdev_summary.csv`, `risk_control_clusterdev_by_alpha.csv` and `population_check_clusterdev.csv`. `false_alert_floor_curves.csv` gives Table 1 and Fig. 2. The folders `verifier_comparison/`, `intervention/` and `detector_references/` hold the same rates with frame-bootstrap intervals at a single threshold and a frame-level calibration split. SH17 results (`results/reanalysis/sh17_cvall_yolo26s/`) come from the same script, run where the SH17 files are held; its candidate files and scores are not redistributed. The same holds for Pyro-SDIS (`results/reanalysis/pyro_sdis_cvall_yolo26s/`, with `pool_summary.txt` giving the pool sizes and the false-alert floor counts).
- `data/` holds the inputs of every D-Fire and CCTV-Gun analysis: the candidate and frame tables (`data/candidates/<pool>/<detector>/`), the Qwen3-VL-4B scores and the cheaper verifiers' scores for the top-ranked candidates (`data/vlm_scores/<pool>/<detector>/<verifier>/crop/scores.parquet`), and the frozen prompts (`data/prompts_frozen.json`). Image paths in the frame tables point to the original dataset files, which are not redistributed. `dfire` is the frozen pool (official test split), `dfire_cvall` the merged cross-fitted pool and `cctv_gun_cvall` the CCTV-Gun pool.
- `figures/` holds the four figures.

## Reproducing

Requirements: Python 3.11 or later with numpy, pandas, scipy, scikit-learn 1.9.1, pyarrow and matplotlib.


Run the commands from this folder.

```bash
python code/reanalysis.py data dfire_cvall yolo26s out_dir qwen3vl-4b sup-yolofeat siglip-zeroshot siglip-probe qwen3vl-4b+sup-yolofeat qwen3vl-4b+siglip-probe --intervention
python code/alarm_verifiers.py data dfire_cvall yolo26s out_dir qwen3vl-4b sup-yolofeat siglip-zeroshot siglip-probe qwen3vl-4b+sup-yolofeat
python code/ablation_cg.py data dfire_cvall yolo26s out_dir qwen3vl-4b
AV_SAVE_SCORES=1 python code/alarm_verifiers.py data dfire yolo26s out_dir qwen3vl-4b && python code/popcheck.py out_dir/scores.npz
python code/make_figures.py
```

Folds are assigned by hashing each frame's coarse scene cluster, so every frame score comes from a model that did not see the frame's scene. Calibration uses 50 scene-disjoint 40/40/20 splits, with the calibration part divided 30/70 into development and testing subsets by scene cluster, δ = 0.05, α in {0.5, 1, 2, 3, 5} % and β in {5, 10, 15, 20} %.
