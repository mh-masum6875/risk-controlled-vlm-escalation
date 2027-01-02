# Vision-Language Rescoring of Top-Ranked Detections for Risk-Controlled Safety Alerts

Code for the paper *Vision-Language Rescoring of Top-Ranked Detections for Risk-Controlled Safety Alerts* (M. H. Masum, Z. H. Ahmed, T. M. Khan and B. Raj).

A real-time detector scores every frame, and the highest-scoring candidate of each frame is sent to a vision-language model (VLM). The VLM's answer is combined with detector-derived frame features in a cross-fitted classifier, and the alert threshold is calibrated with exact binomial tests on the false-alert rate and on each hazard class's miss rate. The paper also states a false-alert floor that bounds every cascade which accepts confident detections without verification.

The package `src/rccascade` prepares the datasets, trains the detectors, extracts candidates and computes the cached VLM scores. The frame-level fusion, the calibration, the controlled intervention, the verifier comparison and the figures of the paper are in [`alarm_level/`](alarm_level/README.md), together with the result tables behind every reported number.

## Layout

```
configs/      datasets/*.yaml, detectors.yaml, vlm.yaml, experiment*.yaml
src/rccascade/
  data/       SH17, D-Fire, CCTV-Gun and Pyro-SDIS converters, grouping, cross-fitting folds and merge
  detect/     detector training (YOLO26, RF-DETR) and candidate extraction
  vlm/        crops, frozen prompts, cached VLM scoring (vLLM)
  calib/      threshold grid, loss tables, p-values (Hoeffding-Bentkus, WSR betting), Learn then Test, fused score
  eval/       methods and baselines, repeated partitions and draws, shift study, figures
  bench/      latency measurement
alarm_level/  frame-level fusion, calibration, intervention, verifier comparison, results and figures of the paper
pyro_sdis/    download, camera grouping, prompt freezing and the resumable single-GPU run for Pyro-SDIS
analysis/     analyses of the uncertainty-band cascade (detector-only Pareto test, permutation control)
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
| Pyro-SDIS | huggingface.co/datasets/pyronear/pyro-sdis (v2.0, revision ebfc02d) | Apache 2.0 |

Set `DATA_ROOT` and `WORK_ROOT` (see `slurm/env.sh`) and place each dataset as its config in `configs/datasets/` expects. The SH17 head-without-helmet labels are derived by `rccascade prepare`. Pyro-SDIS is downloaded and converted by `pyro_sdis/download_pyro.py`; its scene clusters join each camera with its fine near-duplicate clusters (`pyro_sdis/merge_camera.py`), so every fold holds out whole cameras, and its smoke prompt is the frozen D-Fire one, frozen again in its own file by `pyro_sdis/freeze_pyro.py`.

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

## Uncertainty-band cascade analyses

The package also implements the conventional cascade in which only detections in an uncertainty band are sent to the VLM, with its three thresholds calibrated by Learn then Test.

- `analysis/det_pt.py` runs the detector-only Pareto test on the same partitions, draws and splits as the band cascade.
- `analysis/shuffle.py` runs the band cascade with the VLM scores permuted within class, detector fold and detector-score bin of width 0.05, and `analysis/shuffle_analyse.py` summarises it against the stored results.
- `analysis/supplement_tables.py` evaluates selected target pairs with every calibration draw kept: the spread of the realised risk across draws, object-level misses by size tertile and class, and a lower-prevalence study on D-Fire.
- `analysis/verifier_examples.py` lists band candidates for qualitative examples (`select`) and draws them from the original images (`draw`).

## Licence

The code is released under the GNU Affero General Public License v3.0 (see `LICENSE`), because it uses the Ultralytics library, which is licensed under AGPL-3.0. Data derived from a dataset, such as candidate tables and cached scores, carry the licence terms of that dataset.
