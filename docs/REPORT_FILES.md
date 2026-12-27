# Files written by `rcc report` and `rcc figures`

Tables are written as `.md` (Markdown) and `.tex` (booktabs) with the same base name. `rcc report` writes to `$WORK_ROOT/report/` (or `--out`; `report_<tag>/`
for an experiment config with a results tag). Quoted numbers come from `numbers.json` (keys in `NUMBERS_KEYS.md`); a table and
the text read the same value because both are built from the same summary rows.

## Tables

| Base name | Content and notes |
| --- | --- |
| `numbers.json` `datasets.<ds>.*` | dataset counts from `datasets/<ds>/summary.json` |
| `table3_main` | dataset x method at the figure setting; the 95% interval over partitions is the column "95% CI over partitions"; the last column is compute ms per frame at batch 1 |
| `table_baselines` | fused score, gate, best-F1 verify-all, CTD-style, betting p-values, pooled precision, per-class |
| `table_delta` | delta = 0.1, 0.05, 0.01 |
| `table_paired` | paired cost differences (also `numbers.json` `per_dataset.<ds>.paired.*`) |
| `table_feasibility` | share of splits with a valid setting at the evaluation targets; the full map is `feasibility_map.csv` |
| `table_required_n` and `required_n_theory.csv` | left: smallest n by target; right: theory sizes for m = 1,729, 171, 99, 1 |
| `table_group_risk` | share of test groups over alpha and beta |
| `table_class_risk` | class-wise realised risks (D-Fire) |
| `table_prevalence` | 100%, 10%, 1% of the event frames kept |
| `table4_ablations` | detector, seeds, VLM size and family, view, thresholds, testing procedure, p-value family; values quoted in the text are `ablation.*` |
| `table_diagnostics` and `table_diagnostics_checks` | AUROC and no-answer share for every verifier found, effective hypotheses; paraphrase test and batch-consistency check |
| `table_shift` | every `cctv_gun_shift*` dataset (the three rotations separately) and the per-video scenario; violation share and no-valid-setting share at each k |
| `table5_latency` | detector batch 1 and serving batch; VLM batch 1 (CPU preparation included), serving batch 16 and scoring batch, calls per second |
| `table17_gpu_time` | compute ms per frame at the main targets, batch 1 and batch 16, per dataset and method; same numbers as `latency.gpu_ms.*` and `latency.gpu_ms_batched.*` |
| `table_sensitivity` | one row per sensitivity folder (`results_unit`, `results_group`, `results_unfiltered`, `results_iou03`, `results_hoeffding`), dataset and method; a folder that was not found is a single row marked missing |
| `table3_main` | the Precision and Recall columns; the violation share on the 300-unit subsample is `numbers.json` `per_dataset.<ds>.<m>_violation_sub_pct` |

## Figures

| Content | Base name | Written by | Folder |
| --- | --- | --- | --- |
| validity | `fig_validity.pdf` / `.png` | `rcc figures` | `$WORK_ROOT/figures/<det>__<vlm>__<view>/` |
| cost | `fig_cost.pdf` / `.png` | `rcc figures` | same |
| feasibility | `fig_feasibility.pdf` / `.png` | `rcc report` (needs `feasibility.csv`) | the report folder |
| ncal | `fig_ncal.pdf` / `.png` | `rcc figures` | the figures folder |
| shift | `fig_shift.pdf` / `.png` | `rcc figures` | the figures folder; one row of panels per held-out source (MGD, USRT, UCF), never pooled |
| qualitative | `fig_qualitative.png` / `.pdf` | `rcc qualitative` | `$WORK_ROOT/results/<ds>/<det>/<vlm>/<view>/figures/` |

`rcc qualitative` also writes `fig_qualitative.json` (selected setting, number of candidates in each of the four rows) and
`fig_qualitative_failures.csv` (the failure rows shown in rows 3 and 4 with an empty `group` column). Sort the rows by hand by filling `group`; the
number of distinct labels becomes `qualitative.failure_groups` on the next `rcc report`. A filled file is never overwritten.

## Other files of `rcc report`

| File | Content |
| --- | --- |
| `numbers.json` | every quoted number; the report exits with status 1 and lists the missing paths if a required key of `NUMBERS_KEYS.md` is absent |
| `missing.txt` | expected results that were not found (one per line) |
| `feasibility_map.csv`, `required_n.csv` | the full feasibility map and the required calibration sizes (when `feasibility.csv` exists) |
| `required_n_theory.csv` | theory sizes; `numbers.json` `required_n_theory` (list) and `required_n_theory_map` (keys) |

## Machine-readable list

Files that `rcc report` always writes (checked against the synthetic demo by `tests/test_report_numbers.py`):

<!-- REPORT-FILES-BEGIN -->
report: table3_main.md
report: table3_main.tex
report: table4_ablations.md
report: table4_ablations.tex
report: table5_latency.md
report: table5_latency.tex
report: table17_gpu_time.md
report: table17_gpu_time.tex
report: table_shift.md
report: table_shift.tex
report: table_baselines.md
report: table_baselines.tex
report: table_delta.md
report: table_delta.tex
report: table_paired.md
report: table_paired.tex
report: table_feasibility.md
report: table_feasibility.tex
report: table_required_n.md
report: table_required_n.tex
report: table_group_risk.md
report: table_group_risk.tex
report: table_class_risk.md
report: table_class_risk.tex
report: table_prevalence.md
report: table_prevalence.tex
report: table_diagnostics.md
report: table_diagnostics.tex
report: table_diagnostics_checks.md
report: table_diagnostics_checks.tex
report: table_sensitivity.md
report: table_sensitivity.tex
report: required_n_theory.csv
report: numbers.json
report: missing.txt
<!-- REPORT-FILES-END -->
