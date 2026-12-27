# When Does Vision-Language Verification Help?

Code for the paper *When Does Vision-Language Verification Help? Risk-Controlled Escalation for Safety-Oriented Object Detection* (M. H. Masum, Z. H. Ahmed, T. M. Khan and B. Raj, under review).

A real-time detector scores every frame. Confident detections raise an alert, weak ones are discarded, and the uncertain band in between is sent to a vision-language model (VLM). The three thresholds are calibrated with Learn then Test (Bonferroni or Pareto testing, Hoeffding-Bentkus or betting p-values), so that for a fixed pipeline and independent calibration units the probability of retaining a setting whose frame-averaged false-alert or miss risk exceeds its target is at most δ. The cheapest retained setting is deployed, and none is returned if no setting passes.

## Layout

```
configs/      datasets/*.yaml, detectors.yaml, vlm.yaml, experiment*.yaml
src/rccascade/
  data/       SH17, D-Fire and CCTV-Gun converters, grouping, cross-fitting folds and merge
  detect/     detector training (YOLO26, RF-DETR) and candidate extraction
  vlm/        crops, frozen prompts, cached VLM scoring (vLLM)
  calib/      threshold grid, loss tables, p-values (Hoeffding-Bentkus, WSR betting), Learn then Test, fused score
  eval/       methods and baselines, repeated partitions and draws, shift study, figures
  bench/      latency measurement
analysis/     matched detector-only Pareto test and the permutation control reported in the paper
slurm/        job scripts used on the DICC cluster (Universiti Malaya)
tests/        pytest suite (no GPU and no datasets needed)
```

## Install and test

```bash
pip install -e ".[dev]"          # CPU parts: calibration, evaluation, figures
pip install -e ".[gpu]"          # detectors and VLM scoring
python -m pytest -q
python -m rccascade demo --out outputs/synthetic_demo   # GPU-free end-to-end run on a synthetic pool
```

## Data

All datasets are public and are not redistributed here:

| Dataset | Source | Licence |
| --- | --- | --- |
| SH17 | github.com/ahmadmughees/sh17dataset | CC BY-NC-SA 4.0 |
| D-Fire | github.com/gaia-solutions-on-demand/DFireDataset | as stated by the authors |
| CCTV-Gun | github.com/srikarym/CCTV-Gun (USRT and UCF-Crime sources) | terms of each source |

Set `DATA_ROOT` and `WORK_ROOT` (see `slurm/env.sh`) and place each dataset as its config in `configs/datasets/` expects. The SH17 head-without-helmet labels are derived by `rccascade prepare`.

## Pipeline

```bash
rcc prepare --dataset sh17
python -m rccascade.data.cv_folds --dataset sh17 --folds 5   # sh17_cv0..cv4
rcc train --dataset sh17_cv0 --detector yolo26s        # one detector per fold (cv0..cv4)
rcc extract --dataset sh17_cv0 --detector yolo26s
rcc freeze-prompts                                      # once, before any pool scoring
rcc score --dataset sh17_cv0 --detector yolo26s --vlm qwen3vl-4b --view crop
python -m rccascade.data.cv_merge --dataset sh17 --detector yolo26s --vlm qwen3vl-4b
rcc evaluate --dataset sh17_cvall --detector yolo26s --vlm qwen3vl-4b --view crop
rcc evaluate --dataset sh17_cvall --detector yolo26s --vlm qwen3vl-4b --view crop --experiment configs/experiment_loose.yaml
```

The evaluation writes one row per method, target pair, calibration size, partition and draw. All losses and costs are computed once from cached scores, so the calibration and evaluation stages run on a CPU.

## Analyses in the paper

- `analysis/det_pt.py` runs the detector-only Pareto test on the same partitions, draws and 30/70 splits as the cascade (the matched comparison of Table IV and Fig. 4).
- `analysis/shuffle.py` runs the cascade with the VLM scores permuted within class, detector fold and detector-score bin of width 0.05 (the permutation control), and `analysis/shuffle_analyse.py` summarises it against the stored results.
- `analysis/supplement_tables.py` evaluates the target pairs of Table IV with every calibration draw kept and writes Tables S6 to S8 of the Supplementary Material: the spread of the realised risk across draws, object-level misses by size tertile and class at the setting each method returned most often, and the lower-prevalence study on D-Fire.
- `analysis/verifier_examples.py` lists the escalation-band candidates from which the Fig. 6 examples were chosen (`select`) and draws the figure from the original images (`draw`).

## Licence

The code is released under the GNU Affero General Public License v3.0 (see `LICENSE`), because it uses the Ultralytics library, which is licensed under AGPL-3.0. Data derived from a dataset, such as candidate tables and cached scores, carry the licence terms of that dataset.
