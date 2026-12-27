"""`rcc report`: the paper's tables and headline numbers from the evaluation outputs.

Reads, under $WORK_ROOT:
    results/<ds>/<det>/<vlm>/<view>/summary.csv          (rcc evaluate)
    results/<ds>/<det>/<vlm>/<view>/{paired_cost,feasibility,required_n,effective_hypotheses}.csv, diagnostics.json,
        meta.json, prevalence/summary.csv                (rcc evaluate)
    results/<ds>/<det>/<vlm>/<view>/shift/summary.csv    (rcc shift; datasets named cctv_gun_shift*)
    bench/<ds>/<det>__<vlm>__<view>.json                 (rcc bench)
    candidates/<ds>/<det>/meta.json                      (rcc extract; recall ceiling)
Writes to $WORK_ROOT/report/ (or --out), each table as Markdown and LaTeX (booktabs only):
    table3_main          dataset x method at the figure setting (alpha, beta, n, delta) of experiment.yaml
    table4_ablations     detector, VLM size, view, threshold variants, testing procedure, p-value family
    table5_latency       detector and VLM latency
    table_shift          dataset-shift study (old domain -> new domain, recalibration, per-video design)
    table_baselines      fused score, two-threshold gate, best-F1 verify-all, CTD-style, betting p-values,
                         pooled-precision risk, per-class variant
    table_delta          delta = 0.1 / 0.05 / 0.01
    table_paired         paired cost differences with bootstrap intervals over partitions
    table_feasibility    share of splits with a valid setting at the evaluation targets; table_required_n
    table_group_risk     share of test groups (videos) whose realised risk exceeds the target
    table_class_risk     class-wise realised risks
    table_prevalence     rare-event sensitivity
    table_diagnostics    AUROC of detector score and VLM probability, no-answer share, effective hypotheses
    feasibility_map.csv, required_n.csv, required_n_theory.csv, fig_feasibility.{pdf,png}
    numbers.json         every quoted number (docs/NUMBERS_KEYS.md lists every key)
    missing.txt          expected results that were not found

Violation % is the share of ALL splits in which the finite-population risk of the selected setting on the whole
test reservoir exceeded a target (a split with no valid setting deploys nothing and counts as no violation, as in
Proposition 1), with a 95% interval from a bootstrap over partitions. Risks, precision, recall and VLM calls are
means over the splits where the method returned a setting.
"""
from __future__ import annotations

import glob
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from ..calib.pvalues import required_n
from ..utils import LOG, candidates_dir, load_json, results_root, work_root
from .design import deltas, main_delta
from . import report_numbers as v1
from .methods import GUARANTEED

MAIN_METHODS = ("det_f1", "det_empirical", "fixed_band", "cascade_empirical", "det_ltt", "verify_all",
                "ours_bonf", "ours_pt")
BASELINE_METHODS = ("verify_all", "best_f1_gate_all", "gate_ltt", "fused_ltt", "ctd_adapted", "ours_bonf",
                    "ours_bonf_wsr", "ours_pt", "ours_pt_wsr", "ours_pt_prec", "ours_per_class")
DELTA_METHODS = ("det_ltt", "verify_all", "ours_bonf", "ours_pt")
DETECTORS = ("yolo26s", "yolo26m", "rfdetr-s", "rfdetr-m")
VLMS = ("qwen3vl-2b", "qwen3vl-4b", "qwen3vl-8b", "qwen3vl-30b-a3b")   # VLM size (Qwen3-VL)
VLM_FAMILIES = ("qwen3vl-4b", "qwen35-4b", "gemma4-e4b")              # 4B-class models of three families
DETECTOR_SEEDS = ("yolo26s", "yolo26s-seed1", "yolo26s-seed2")       # same detector, three training seeds
VIEWS = ("crop", "crop_scene", "crop_scene_def")
DATASET_ORDER = ("sh17", "dfire", "cctv_gun")
SHIFT_DATASET = "cctv_gun_shift"
SHIFT_METHODS_SHOWN = ("det_ltt", "verify_all", "ours_bonf", "ours_pt", "ours_transfer")

LABELS_MD = {
    "det_f1": "B1 Detector, best F1", "det_empirical": "B2 Detector, empirical", "det_ltt": "B3 Detector + LTT",
    "verify_all": "B4 Verify all + LTT", "fixed_band": "B5 Fixed band", "cascade_empirical": "Cascade, empirical",
    "ours_bonf": "Cascade + LTT (ours)", "ours_pt": "Cascade + Pareto LTT (ours)",
    "ours_lo_only": "Ours, no direct alerts", "ours_hi_only": "Ours, verify all below τ_hi",
    "ours_transfer": "Old-domain shortlist (ours)",
    "fused_ltt": "Fused score s*p + LTT", "gate_ltt": "Two thresholds (gate) + LTT",
    "best_f1_gate_all": "Verify all above best-F1 threshold + LTT", "ours_bonf_wsr": "Cascade + betting LTT (ours)",
    "ours_pt_wsr": "Cascade + betting Pareto LTT (ours)", "ctd_adapted": "CTD-style single threshold + LTT",
    "ours_pt_prec": "Cascade + Pareto LTT, pooled precision (ours)", "ours_per_class": "Cascade, per-class LTT (ours)",
}
DATASET_LABELS = {"sh17": "SH17", "dfire": "D-Fire", "cctv_gun": "CCTV-Gun", SHIFT_DATASET: "CCTV-Gun shift"}
VIEW_LABELS = {"crop": "crop", "crop_scene": "crop + scene", "crop_scene_def": "crop + scene + definition"}
SCENARIO_LABELS = {"source_to_source": "old domain → old domain", "source_to_target": "old domain → new domain",
                   "target_recal": "recalibrated on new domain", "target_one_video": "recalibrated on one new video"}
DASH = "–"
TEXT_COLS = ("dataset", "method", "block", "setting", "scenario", "model", "kind", "backend", "pair", "target", "run", "check")


def _is_shift(ds: str) -> bool:
    return str(ds).startswith(SHIFT_DATASET)


def _label(ds: str) -> str:
    return DATASET_LABELS.get(ds, ds.replace("cctv_gun_shift", "CCTV-Gun shift").replace("_", " "))


# ------------------------------------------------------------------ loading
def _ds_sort_key(ds: str):
    return (DATASET_ORDER.index(ds) if ds in DATASET_ORDER else len(DATASET_ORDER), ds)


def collect_files(root: Path, rel: str, results: str = "results") -> pd.DataFrame:
    """All CSVs matching results/<ds>/<det>/<vlm>/<view>/<rel>, with the four folder names as columns."""
    parts = []
    for f in sorted(glob.glob(str(root / results / "*" / "*" / "*" / "*" / rel))):
        p = Path(f)
        base = p.parent
        for _ in range(len(Path(rel).parts) - 1):
            base = base.parent
        view, vlm, det, ds = base.name, base.parent.name, base.parent.parent.name, base.parent.parent.parent.name
        try:
            df = pd.read_csv(p)
        except (OSError, pd.errors.EmptyDataError):
            continue
        df["dataset"], df["detector"], df["vlm"], df["view"] = ds, det, vlm, view
        parts.append(df)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def collect_summaries(root: Path, shift: bool = False, results: str = "results") -> pd.DataFrame:
    """All summary.csv files, with dataset/detector/vlm/view taken from the folder names."""
    return collect_files(root, "shift/summary.csv" if shift else "summary.csv", results)


def collect_json(root: Path, name: str, results: str = "results") -> dict:
    out = {}
    for f in sorted(glob.glob(str(root / results / "*" / "*" / "*" / "*" / name))):
        base = Path(f).parent
        try:
            out[(base.parent.parent.parent.name, base.parent.parent.name, base.parent.name, base.name)] = load_json(f)
        except (OSError, json.JSONDecodeError):
            LOG.warning("Unreadable file %s", f)
    return out


def collect_bench(root: Path) -> tuple[dict, dict]:
    """(detector -> latency dict, vlm -> latency dict) from bench/*/*.json; first file found wins."""
    det_lat, vlm_lat = {}, {}
    for f in sorted(glob.glob(str(root / "bench" / "*" / "*.json"))):
        name = Path(f).stem.split("__")
        if len(name) != 3:
            continue
        det, vlm, _view = name
        try:
            b = load_json(f)
        except (OSError, json.JSONDecodeError):
            LOG.warning("Unreadable bench file %s", f)
            continue
        if "detector" in b and det not in det_lat:
            det_lat[det] = {**b["detector"], "gpu": b.get("gpu")}
        if "vlm" in b and vlm != "none" and vlm not in vlm_lat:
            vlm_lat[vlm] = {**b["vlm"], "gpu": b.get("gpu")}
    return det_lat, vlm_lat


def recall_ceiling(ds: str, det: str) -> float | None:
    p = candidates_dir(ds, det) / "meta.json"
    if not p.exists():
        return None
    v = load_json(p).get("pool_recall_ceiling")
    return None if v is None else float(v)


def pick(df: pd.DataFrame, alpha: float, beta: float | None, n_cal: int | None = None,
         delta: float | None = None) -> pd.DataFrame:
    if df.empty:
        return df
    d = df[np.isclose(df.alpha.astype(float), alpha)]
    if beta is None:
        d = d[d.beta.isna()]
    else:
        d = d[np.isclose(d.beta.astype(float).fillna(-1), beta)]
    if n_cal is not None:
        d = d[d.n_cal_target == n_cal]
    if delta is not None and "delta" in d.columns:
        d = d[np.isclose(d.delta.astype(float), delta)]
    return d


def _at_delta(df: pd.DataFrame, delta: float) -> pd.DataFrame:
    return df[np.isclose(df.delta.astype(float), delta)] if (not df.empty and "delta" in df.columns) else df


def _n_for(d: pd.DataFrame, n_cal: int) -> int | None:
    """The requested calibration size if present, else the largest available."""
    if d.empty:
        return None
    ns = sorted(int(n) for n in d.n_cal_target.dropna().unique())
    return n_cal if n_cal in ns else (ns[-1] if ns else None)


# ------------------------------------------------------------------ formatting
def _num(v) -> float | None:
    if v is None:
        return None
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) or math.isinf(v) else v


def _fmt(v, digits: int, scale: float = 1.0) -> str:
    v = _num(v)
    return DASH if v is None else f"{v * scale:,.{digits}f}"


def _ci(lo, hi, digits: int = 1, scale: float = 100.0) -> str:
    lo, hi = _num(lo), _num(hi)
    return DASH if lo is None or hi is None else f"{lo * scale:.{digits}f} to {hi * scale:.{digits}f}"


def _tex_escape(s: str) -> str:
    """Escape LaTeX specials, then turn the few Unicode symbols we use into math."""
    out = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"),
                 ("{", r"\{"), ("}", r"\}")):
        out = out.replace(a, b)
    for a, b in (("τ\\_hi", r"$\tau_{hi}$"), ("†", r"$^\dagger$"), ("→", r"$\rightarrow$"), ("–", "--"),
                 ("α", r"$\alpha$"), ("β", r"$\beta$"), ("δ", r"$\delta$"), ("τ", r"$\tau$")):
        out = out.replace(a, b)
    return out


def write_table(rows: list[dict], cols: list[tuple[str, str, str]], out: Path, name: str, caption: str,
                notes: str = "") -> list[Path]:
    """cols: (key, markdown header, LaTeX header). Cells must already be strings."""
    out.mkdir(parents=True, exist_ok=True)
    md = [f"**{caption}**", "", "| " + " | ".join(c[1] for c in cols) + " |",
          "| " + " | ".join("---" for _ in cols) + " |"]
    for r in rows:
        md.append("| " + " | ".join(str(r.get(c[0], DASH)) for c in cols) + " |")
    if notes:
        md += ["", notes]
    md_path = out / f"{name}.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    spec = "".join("l" if c[0] in TEXT_COLS else "r" for c in cols)
    tex = [r"\begin{table}[t]", r"\centering", r"\caption{" + _tex_escape(caption) + "}",
           r"\label{tab:" + name + "}", r"\small", r"\begin{tabular}{" + spec + "}", r"\toprule",
           " & ".join(c[2] for c in cols) + r" \\", r"\midrule"]
    prev_group = None
    for r in rows:
        group = r.get("_group")
        if prev_group is not None and group != prev_group:
            tex.append(r"\midrule")
        prev_group = group
        tex.append(" & ".join(_tex_escape(r.get(c[0], DASH)) for c in cols) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    if notes:
        tex.append(r"\par\smallskip\parbox{\linewidth}{\footnotesize " + _tex_escape(notes) + "}")
    tex.append(r"\end{table}")
    tex_path = out / f"{name}.tex"
    tex_path.write_text("\n".join(tex) + "\n", encoding="utf-8")
    return [md_path, tex_path]


# ------------------------------------------------------------------ tables
def _method_label(m: str) -> str:
    return LABELS_MD.get(m, m) + ("†" if m in GUARANTEED else "")


def _gpu_ms(det: str, vlm: str, calls_per_1k, det_lat: dict, vlm_lat: dict) -> float | None:
    if det not in det_lat or vlm not in vlm_lat:
        return None
    c = _num(calls_per_1k)
    d, v = _num(det_lat[det].get("mean_ms")), _num(vlm_lat[vlm].get("mean_ms"))
    if c is None or d is None or v is None:
        return None
    return d + c / 1000.0 * v


def _cell_row(ds: str, m: str, n, r) -> dict:
    return {"dataset": _label(ds), "method": _method_label(m), "n": str(n),
            "violation": _fmt(r.violation_rate, 1, 100), "viol_ci": _ci(r.get("violation_ci_lo"), r.get("violation_ci_hi")),
            "infeasible": _fmt(r.infeasible_rate, 1, 100),
            "r_fa": _fmt(r.R_FA_mean, 3), "r_miss": _fmt(r.R_miss_mean, 3),
            "precision": _fmt(r.precision_mean, 3), "recall": _fmt(r.recall_mean, 3),
            "calls": _fmt(r.calls_per_1k_mean, 1)}


def table_main(summ: pd.DataFrame, alpha: float, beta: float | None, n_cal: int, det: str, vlm: str, view: str,
               det_lat: dict, vlm_lat: dict, missing: list[str], bench: dict | None = None) -> list[dict]:
    rows = []
    base = summ[(summ.detector == det) & (summ.vlm == vlm) & (summ.view == view)] if not summ.empty else summ
    datasets = sorted({d for d in (base.dataset.unique() if not base.empty else []) if not _is_shift(d)}, key=_ds_sort_key)
    for ds in DATASET_ORDER:
        if ds not in datasets:
            missing.append(f"main results: {ds}/{det}/{vlm}/{view}")
    for ds in datasets:
        d_all = pick(base[base.dataset == ds], alpha, beta)
        n = _n_for(d_all, n_cal)
        if n != n_cal:
            missing.append(f"main results: {ds} has no n={n_cal}; used n={n}")
        d = d_all[d_all.n_cal_target == n] if n is not None else d_all.iloc[0:0]
        for m in MAIN_METHODS:
            r = d[d.method == m]
            if r.empty:
                missing.append(f"main results: {ds}/{det} method {m}")
                continue
            r = r.iloc[0]
            dl = {det: (((bench or {}).get("det_by_ds") or {}).get(ds, {}).get(det) or det_lat.get(det))} if (det_lat or bench) else {}
            dl = {k: v for k, v in dl.items() if v}
            vl = {vlm: (((bench or {}).get("vlm_by_ds") or {}).get(ds, {}).get(vlm) or vlm_lat.get(vlm))} if (vlm_lat or bench) else {}
            vl = {k: v for k, v in vl.items() if v}
            gpu = _gpu_ms(det, vlm, r.calls_per_1k_mean, dl, vl) if m not in ("det_f1", "det_empirical", "det_ltt") \
                else (_num(dl.get(det, {}).get("mean_ms")) if det in dl else None)
            if _num(r.infeasible_rate) == 1.0:
                gpu = None
            rows.append({"_group": ds, **_cell_row(ds, m, n, r), "gpu_ms": _fmt(gpu, 2), "_raw": r.to_dict()})
    return rows


def table_baselines(summ: pd.DataFrame, alpha: float, beta: float | None, n_cal: int, det: str, vlm: str, view: str,
                    missing: list[str]) -> list[dict]:
    rows = []
    base = summ[(summ.detector == det) & (summ.vlm == vlm) & (summ.view == view)] if not summ.empty else summ
    for ds in sorted({d for d in (base.dataset.unique() if not base.empty else []) if not _is_shift(d)}, key=_ds_sort_key):
        d_all = pick(base[base.dataset == ds], alpha, beta)
        n = _n_for(d_all, n_cal)
        d = d_all[d_all.n_cal_target == n] if n is not None else d_all.iloc[0:0]
        for m in BASELINE_METHODS:
            r = d[d.method == m]
            if r.empty:
                if m != "ours_per_class" or ds == "dfire":
                    missing.append(f"baselines: {ds}/{det} method {m}")
                continue
            rows.append({"_group": ds, **_cell_row(ds, m, n, r.iloc[0]), "_raw": r.iloc[0].to_dict()})
    return rows


ABLATION_COLS = [("block", "Ablation", "Ablation"), ("setting", "Setting", "Setting"), ("dataset", "Dataset", "Dataset"),
                 ("method", "Method", "Method"), ("violation", "Violation (%)", r"Viol.\ (\%)"),
                 ("infeasible", "Infeasible (%)", r"Infeas.\ (\%)"), ("calls", "VLM calls / 1,000 frames", "Calls/1k"),
                 ("precision", "Precision", "Prec."), ("recall", "Recall", "Rec.")]


def table_ablations(summ: pd.DataFrame, alpha: float, beta: float | None, n_cal: int, det: str, vlm: str, view: str,
                    missing: list[str]) -> list[dict]:
    rows: list[dict] = []
    datasets = sorted({d for d in (summ.dataset.unique() if not summ.empty else []) if not _is_shift(d)} | set(DATASET_ORDER),
                      key=_ds_sort_key)

    def add(block: str, setting: str, ds: str, d_det: str, d_vlm: str, d_view: str, methods):
        sub = summ[(summ.dataset == ds) & (summ.detector == d_det) & (summ.vlm == d_vlm) & (summ.view == d_view)] \
            if not summ.empty else summ
        if sub.empty:
            missing.append(f"ablation '{block}: {setting}': {ds}/{d_det}/{d_vlm}/{d_view}")
            return
        d_all = pick(sub, alpha, beta)
        n = _n_for(d_all, n_cal)
        d = d_all[d_all.n_cal_target == n] if n is not None else d_all.iloc[0:0]
        for m in methods:
            r = d[d.method == m]
            if r.empty:
                missing.append(f"ablation '{block}: {setting}': {ds}/{d_det} method {m}")
                continue
            r = r.iloc[0]
            rows.append({"_group": block, "block": block, "setting": setting, "dataset": _label(ds),
                         "method": _method_label(m), "violation": _fmt(r.violation_rate, 1, 100),
                         "infeasible": _fmt(r.infeasible_rate, 1, 100), "calls": _fmt(r.calls_per_1k_mean, 1),
                         "precision": _fmt(r.precision_mean, 3), "recall": _fmt(r.recall_mean, 3),
                         "_block": block, "_setting": setting, "_ds": ds, "_det": d_det, "_vlm": d_vlm, "_view": d_view,
                         "_method": m, "_raw": r.to_dict()})

    ours = ("ours_bonf", "ours_pt")
    for d_det in DETECTORS:
        for ds in datasets:
            add("Detector", d_det, ds, d_det, vlm, view, ours)
    for d_vlm in VLMS:
        for ds in datasets:
            add("VLM size", d_vlm, ds, det, d_vlm, view, ours)
    for d_vlm in VLM_FAMILIES:
        for ds in datasets:
            add("VLM family", d_vlm, ds, det, d_vlm, view, ours)
    if det == DETECTOR_SEEDS[0]:
        for d_det in DETECTOR_SEEDS:
            for ds in datasets:
                add("Detector training seed", d_det, ds, d_det, vlm, view, ours)
    for d_view in VIEWS:
        for ds in datasets:
            add("VLM input", VIEW_LABELS.get(d_view, d_view), ds, det, vlm, d_view, ours)
    for ds in datasets:
        add("Thresholds", "three vs restricted", ds, det, vlm, view, ("ours_bonf", "ours_lo_only", "ours_hi_only"))
    for ds in datasets:
        add("Testing procedure", "Bonferroni vs Pareto", ds, det, vlm, view, ours)
    for ds in datasets:
        add("P-value family", "Hoeffding-Bentkus vs betting", ds, det, vlm, view,
            ("ours_bonf", "ours_bonf_wsr", "ours_pt", "ours_pt_wsr"))
    return rows


def table_latency(det_lat: dict, vlm_lat: dict, missing: list[str], bench: dict | None = None) -> list[dict]:
    """Table XVI. Detector: batch-1 mean and p95, ms per frame at the serving batch. VLM: batch-1 mean and p95 (CPU image
    preparation included), ms per candidate at the serving batch (16) and at the scoring batch, calls per second at the scoring batch."""
    rows = []
    bench = bench or {"det": {}, "vlm": {}}
    pooled_det = {**{k: v for k, v in bench.get("det", {}).items()}}
    pooled_vlm = {**{k: v for k, v in bench.get("vlm", {}).items()}}

    def det_row(name, b):
        return {"_group": "detector", "kind": "Detector", "model": name, "backend": str(b.get("backend") or DASH),
                "mean_ms": _fmt(b.get("mean_ms"), 2), "p95_ms": _fmt(b.get("p95_ms"), 2),
                "serving_ms": _fmt(b.get("batch_ms_per_frame"), 2), "scoring_ms": DASH, "throughput": DASH}

    for det in DETECTORS:
        if det not in pooled_det:
            missing.append(f"latency: detector {det}")
            continue
        rows.append(det_row(det, pooled_det[det]))
    for vlm in dict.fromkeys(VLMS + VLM_FAMILIES):
        if vlm not in pooled_vlm:
            missing.append(f"latency: VLM {vlm}")
            continue
        b = pooled_vlm[vlm]
        rows.append({"_group": "vlm", "kind": "VLM verifier", "model": vlm,
                     "backend": f"vLLM, serving batch {b.get('serving_batch_size') or DASH}, scoring batch {b.get('scoring_batch_size') or DASH}",
                     "mean_ms": _fmt(b.get("mean_ms"), 1), "p95_ms": _fmt(b.get("p95_ms"), 1),
                     "serving_ms": _fmt(b.get("serving_batch_ms_per_candidate"), 1),
                     "scoring_ms": _fmt(b.get("scoring_batch_ms_per_candidate"), 1),
                     "throughput": _fmt(b.get("scoring_throughput_per_s"), 1)})
    for name in sorted(set(pooled_det) - set(DETECTORS)):
        rows.append(det_row(name, pooled_det[name]))
    return rows


def table_gpu_time(lat: dict, missing: list[str]) -> list[dict]:
    """Table XVII from the latency block of numbers.json: compute ms per frame at the figure setting for every method,
    at batch 1 and with batched serving, per dataset (the same numbers as latency.gpu_ms.* and latency.gpu_ms_batched.*)."""
    rows = []
    for m in MAIN_METHODS + ("best_f1_gate_all", "gate_ltt", "fused_ltt", "ctd_adapted", "ours_bonf_wsr", "ours_pt_wsr"):
        row = {"_group": "main" if m in MAIN_METHODS else "baseline", "method": _method_label(m)}
        have = False
        for ds in DATASET_ORDER:
            b1 = ((lat.get("gpu_ms") or {}).get(ds) or {}).get(m)
            b16 = ((lat.get("gpu_ms_batched") or {}).get(ds) or {}).get(m)
            row[f"{ds}_b1"], row[f"{ds}_b16"] = _fmt(b1, 1), _fmt(b16, 1)
            have = have or b1 is not None
        if have:
            rows.append(row)
    if not rows:
        missing.append("GPU time table: no latency benchmark or no feasible method")
    return rows


def table_sensitivity(sens: dict, missing: list[str]) -> list[dict]:
    """One row per sensitivity folder, dataset and method; a folder that was not found gives one row marked missing."""
    rows = []
    labels = {"unit": "Other calibration unit", "group": "Coarse group unit", "unfiltered": "Pool without leakage filter",
              "iou03": "Matching at IoU 0.3", "hoeffding": "Hoeffding p-value"}
    for tag, e in sens.items():
        if e.get("status") != "ok":
            missing.append(f"sensitivity run: results_{tag}/ not found")
            rows.append({"_group": tag, "run": labels.get(tag, tag), "dataset": f"folder results_{tag} missing", "method": DASH,
                         "violation": DASH, "infeasible": DASH, "calls": DASH, "recall_ceiling": DASH, "calls_diff": DASH})
            continue
        for ds in DATASET_ORDER:
            row = e.get(ds)
            if not row:
                continue
            for m in ("det_ltt", "verify_all", "ours_bonf", "ours_pt"):
                if row.get(f"{m}_calls_per_1k") is None and row.get(f"{m}_violation_pct") is None:
                    continue
                rows.append({"_group": f"{tag}/{ds}", "run": labels.get(tag, tag), "dataset": _label(ds), "method": _method_label(m),
                             "violation": _fmt(row.get(f"{m}_violation_pct"), 1), "infeasible": _fmt(row.get(f"{m}_infeasible_pct"), 1),
                             "calls": _fmt(row.get(f"{m}_calls_per_1k"), 1),
                             "recall_ceiling": _fmt(row.get("recall_ceiling"), 3) if m == "ours_bonf" else DASH,
                             "calls_diff": _fmt(row.get("ours_bonf_calls_diff_vs_main"), 1) if m == "ours_bonf" else DASH})
    return rows


def table_shift(shift: pd.DataFrame, alpha: float, beta: float | None, n_cal: int, missing: list[str]) -> list[dict]:
    if shift.empty:
        missing.append(f"shift study: results/{SHIFT_DATASET}*/*/*/*/shift/summary.csv")
        return []
    rows = []
    for ds in sorted(shift.dataset.unique()):
        d = pick(shift[shift.dataset == ds], alpha, beta)
        for scen in SCENARIO_LABELS:
            s = d[d.scenario == scen]
            if s.empty:
                missing.append(f"shift study: {ds} scenario {scen}")
                continue
            if scen in ("target_recal", "target_one_video"):
                ks = sorted(int(k) for k in s.k_target.dropna().unique())
                groups = [(k, s[s.k_target == k]) for k in ks]
            else:
                n = _n_for(s, n_cal)
                groups = [(n, s[s.n_cal_target == n])]
            for k, g in groups:
                for m in SHIFT_METHODS_SHOWN:
                    r = g[g.method == m]
                    if r.empty:
                        continue
                    r = r.iloc[0]
                    rows.append({"_group": f"{ds}/{scen}", "dataset": _label(ds), "scenario": SCENARIO_LABELS[scen],
                                 "n": str(k), "method": _method_label(m),
                                 "violation": _fmt(r.violation_rate, 1, 100),
                                 "viol_ci": _ci(r.get("violation_ci_lo"), r.get("violation_ci_hi")),
                                 "infeasible": _fmt(r.infeasible_rate, 1, 100),
                                 "calls": _fmt(r.calls_per_1k_mean, 1), "_raw": r.to_dict()})
    return rows


def table_delta(summ: pd.DataFrame, alpha, beta, n_cal, det, vlm, view, missing) -> list[dict]:
    rows = []
    if summ.empty or "delta" not in summ.columns:
        return rows
    base = summ[(summ.detector == det) & (summ.vlm == vlm) & (summ.view == view)]
    for ds in sorted({d for d in base.dataset.unique() if not _is_shift(d)}, key=_ds_sort_key):
        d_all = pick(base[base.dataset == ds], alpha, beta)
        n = _n_for(d_all, n_cal)
        for delta in sorted(d_all.delta.unique(), reverse=True):
            d = d_all[(d_all.n_cal_target == n) & np.isclose(d_all.delta, delta)]
            for m in DELTA_METHODS:
                r = d[d.method == m]
                if r.empty:
                    continue
                r = r.iloc[0]
                rows.append({"_group": ds, "dataset": _label(ds), "method": _method_label(m), "delta": f"{delta:g}",
                             "n": str(n), "violation": _fmt(r.violation_rate, 1, 100),
                             "viol_ci": _ci(r.get("violation_ci_lo"), r.get("violation_ci_hi")),
                             "infeasible": _fmt(r.infeasible_rate, 1, 100), "calls": _fmt(r.calls_per_1k_mean, 1),
                             "_raw": r.to_dict()})
    return rows


def table_paired(paired: pd.DataFrame, alpha, beta, n_cal, delta, det, vlm, view, missing) -> list[dict]:
    rows = []
    if paired.empty:
        missing.append("paired cost differences: paired_cost.csv")
        return rows
    p = paired[(paired.detector == det) & (paired.vlm == vlm) & (paired.view == view)]
    p = _at_delta(p, delta)
    for ds in sorted({d for d in p.dataset.unique() if not _is_shift(d)}, key=_ds_sort_key):
        d_all = pick(p[p.dataset == ds], alpha, beta)
        n = _n_for(d_all, n_cal)
        d = d_all[d_all.n_cal_target == n]
        for _, r in d.iterrows():
            rows.append({"_group": ds, "dataset": _label(ds), "pair": f"{LABELS_MD.get(r.method_a, r.method_a)} vs "
                         f"{LABELS_MD.get(r.method_b, r.method_b)}", "n": str(n),
                         "feas_a": _fmt(r.feasible_a, 1, 100), "feas_b": _fmt(r.feasible_b, 1, 100),
                         "n_both": _fmt(r.n_both, 0), "calls_a": _fmt(r.get("calls_a"), 1), "calls_b": _fmt(r.get("calls_b"), 1),
                         "reduction": _fmt(r.get("reduction_pct"), 1),
                         "red_ci": _ci(r.get("reduction_lo"), r.get("reduction_hi"), 1, 1.0), "_raw": r.to_dict()})
    return rows


def table_feasibility(feas: pd.DataFrame, req: pd.DataFrame, exp: dict, n_cal: int, delta: float, det, vlm, view,
                      missing) -> tuple[list[dict], list[dict]]:
    rows, rrows = [], []
    if feas.empty:
        missing.append("feasibility map: feasibility.csv")
        return rows, rrows
    f = _at_delta(feas[(feas.detector == det) & (feas.vlm == vlm) & (feas.view == view)], delta)
    for ds in sorted({d for d in f.dataset.unique() if not _is_shift(d)}, key=_ds_sort_key):
        fd = f[f.dataset == ds]
        n = _n_for(fd, n_cal)
        for a in exp["targets"]["alpha"]:
            for b in exp["targets"]["beta"]:
                if b is None:
                    continue
                cell = fd[(fd.n_cal_target == n) & np.isclose(fd.alpha, a) & np.isclose(fd.beta, b)]
                row = {"_group": ds, "dataset": _label(ds), "target": f"α = {a:g}, β = {b:g}", "n": str(n),
                       "_ds": ds, "_a": float(a), "_b": float(b)}
                for m, key in (("ours_bonf", "feas_ours"), ("det_ltt", "feas_det")):
                    r = cell[cell.method == m]
                    row[key] = _fmt(r.feasible_rate.iloc[0], 1, 100) if len(r) else DASH
                    row[key + "_ci"] = _ci(r.feasible_ci_lo.iloc[0], r.feasible_ci_hi.iloc[0]) if len(r) else DASH
                rows.append(row)
    if not req.empty:
        q = _at_delta(req[(req.detector == det) & (req.vlm == vlm) & (req.view == view)], delta)
        q = q[q.method == "ours_bonf"]
        for ds in sorted({d for d in q.dataset.unique() if not _is_shift(d)}, key=_ds_sort_key):
            for _, r in q[q.dataset == ds].iterrows():
                if not any(np.isclose(r.alpha, a) for a in exp["targets"]["alpha"]):
                    continue
                rrows.append({"_group": ds, "dataset": _label(ds), "target": f"α = {r.alpha:g}, β = {r.beta:g}",
                              "_ds": ds, "_a": float(r.alpha), "_b": float(r.beta),
                              "n50": _fmt(r.n_feasible_50, 0), "n90": _fmt(r.n_feasible_90, 0),
                              "largest": _fmt(r.largest_n_tried, 0)})
    return rows, rrows


def required_n_theory(deltas_: list[float], ms=(1729, 171, 99, 1), alphas=(0.05, 0.1, 0.2), ratios=(0.25, 0.5)) -> pd.DataFrame:
    """Calibration size at which the HB p-value for an empirical risk of ratio x alpha reaches delta / m."""
    rows = []
    for a in alphas:
        for r in ratios:
            for d in deltas_:
                for m in ms:
                    rows.append({"alpha": a, "empirical_risk": a * r, "delta": d, "hypotheses": m,
                                 "required_n": required_n(a, a * r, d, m)})
    return pd.DataFrame(rows)


def table_group_risk(main_rows, base_summ, alpha, beta, n_cal, delta, det, vlm, view) -> list[dict]:
    rows = []
    if base_summ.empty or "grp_fa_exceed_mean" not in base_summ.columns:
        return rows
    b = base_summ[(base_summ.detector == det) & (base_summ.vlm == vlm) & (base_summ.view == view)]
    for ds in sorted({d for d in b.dataset.unique() if not _is_shift(d)}, key=_ds_sort_key):
        d_all = pick(b[b.dataset == ds], alpha, beta)
        n = _n_for(d_all, n_cal)
        d = d_all[d_all.n_cal_target == n]
        for m in ("det_ltt", "verify_all", "ours_bonf", "ours_pt"):
            r = d[d.method == m]
            if r.empty:
                continue
            r = r.iloc[0]
            rows.append({"_group": ds, "dataset": _label(ds), "method": _method_label(m), "n": str(n),
                         "groups": _fmt(r.get("n_test_groups_mean"), 0),
                         "fa_over": _fmt(r.get("grp_fa_exceed_mean"), 1, 100),
                         "miss_over": _fmt(r.get("grp_miss_exceed_mean"), 1, 100),
                         "fa_q90": _fmt(r.get("grp_fa_q90_mean"), 3), "miss_q90": _fmt(r.get("grp_miss_q90_mean"), 3),
                         "_raw": r.to_dict()})
    return rows


def table_class_risk(base_summ, alpha, beta, n_cal, det, vlm, view) -> list[dict]:
    rows = []
    if base_summ.empty:
        return rows
    cols = sorted(c for c in base_summ.columns if c.startswith("R_FA_c") and c.endswith("_mean"))
    if not cols:
        return rows
    ks = [c[len("R_FA_c"):-len("_mean")] for c in cols]
    b = base_summ[(base_summ.detector == det) & (base_summ.vlm == vlm) & (base_summ.view == view)]
    for ds in sorted({d for d in b.dataset.unique() if not _is_shift(d)}, key=_ds_sort_key):
        d_all = pick(b[b.dataset == ds], alpha, beta)
        if d_all.get(cols[0]) is None or d_all[cols[0]].isna().all():
            continue
        n = _n_for(d_all, n_cal)
        d = d_all[d_all.n_cal_target == n]
        for m in ("ours_bonf", "ours_pt", "ours_per_class"):
            r = d[d.method == m]
            if r.empty:
                continue
            r = r.iloc[0]
            for k in ks:
                rows.append({"_group": f"{ds}/{m}", "dataset": _label(ds), "method": _method_label(m), "class": f"class {k}",
                             "r_fa": _fmt(r.get(f"R_FA_c{k}_mean"), 3), "r_miss": _fmt(r.get(f"R_miss_c{k}_mean"), 3),
                             "violation": _fmt(r.violation_rate, 1, 100), "calls": _fmt(r.calls_per_1k_mean, 1),
                             "_raw": {"class": k, **r.to_dict()}})
    return rows


def table_prevalence(prev: pd.DataFrame, alpha, beta, det, vlm, view, delta) -> list[dict]:
    rows = []
    if prev.empty:
        return rows
    p = prev[(prev.detector == det) & (prev.vlm == vlm) & (prev.view == view)]
    for ds in sorted({d for d in p.dataset.unique() if not _is_shift(d)}, key=_ds_sort_key):
        d_all = _at_delta(pick(p[p.dataset == ds], alpha, beta), delta)
        n = _n_for(d_all, 1000)
        for f in sorted(d_all.prevalence.unique(), reverse=True):
            for m in sorted(d_all.method.unique()):
                r = d_all[(d_all.prevalence == f) & (d_all.method == m) & (d_all.n_cal_target == n)]
                if r.empty:
                    continue
                r = r.iloc[0]
                rows.append({"_group": ds, "dataset": _label(ds), "method": _method_label(m), "n": str(n),
                             "share": f"{100 * f:g}", "violation": _fmt(r.violation_rate, 1, 100),
                             "infeasible": _fmt(r.infeasible_rate, 1, 100), "calls": _fmt(r.calls_per_1k_mean, 1),
                             "_raw": {"prevalence": float(f), **r.to_dict()}})
    return rows


def table_diagnostics(diag: dict, eff: pd.DataFrame, n_cal: int, det, vlm, view) -> list[dict]:
    """One row per dataset and verifier (every VLM run found for the detector and view), main verifier first."""
    rows = []
    items = [kv for kv in diag.items() if kv[0][1] == det and kv[0][3] == view and not _is_shift(kv[0][0])]
    order = list(dict.fromkeys((vlm,) + VLMS + VLM_FAMILIES))
    items.sort(key=lambda kv: (_ds_sort_key(kv[0][0]), order.index(kv[0][2]) if kv[0][2] in order else len(order), kv[0][2]))
    for (ds, d, v, w), dg in items:
        e = eff[(eff.dataset == ds) & (eff.detector == d) & (eff.vlm == v) & (eff.view == w)] if not eff.empty else eff
        n = _n_for(e, n_cal) if not e.empty else None
        en = e[e.n_cal_target == n] if n is not None else e
        rows.append({"_group": ds, "dataset": _label(ds), "model": v, "cands": _fmt(dg.get("candidates"), 0),
                     "auroc_s": _fmt(dg.get("auroc_s"), 3), "auroc_p": _fmt(dg.get("auroc_p"), 3),
                     "auroc_fused": _fmt(dg.get("auroc_fused"), 3),
                     "auroc_p_hi": _fmt(dg.get("auroc_p_within_s_ge_0.3"), 3),
                     "no_answer": _fmt(dg.get("no_answer_share"), 2, 100),
                     "eff_sets": _fmt(en.n_alert_sets.mean() if len(en) and "n_alert_sets" in en else None, 0),
                     "eff_loss": _fmt(en.n_loss_vectors.mean() if len(en) else None, 0),
                     "grid": _fmt(en.grid_size.iloc[0] if len(en) else None, 0), "n": str(n) if n else DASH})
    return rows


def table_diagnostic_checks(dg: dict, missing: list[str]) -> list[dict]:
    """Paraphrase test (SH17) and batch-consistency check, from numbers.json diagnostics.*."""
    rows = []
    if dg.get("paraphrase_candidates") is None:
        missing.append("diagnostics: paraphrase test (diagnostics/paraphrase_sh17_*.json)")
    else:
        rows.append({"_group": "para", "check": "Prompt wording (default prompt)", "dataset": "SH17", "n": _fmt(dg.get("paraphrase_candidates"), 0),
                     "auroc": _fmt(dg.get("paraphrase_default_auroc"), 3), "change": DASH, "agree": DASH, "maxdiff": DASH, "no_answer": DASH})
        for name, v in sorted((dg.get("paraphrase") or {}).items()):
            rows.append({"_group": "para", "check": f"Prompt wording ({name})", "dataset": "SH17", "n": _fmt(dg.get("paraphrase_candidates"), 0),
                         "auroc": _fmt(v.get("auroc_vlm_p"), 3), "change": _fmt(v.get("auroc_change_vs_default"), 3),
                         "agree": _fmt(v.get("decision_agreement_at_0.5"), 1, 100), "maxdiff": _fmt(v.get("max_abs_diff_p"), 3),
                         "no_answer": _fmt(v.get("no_answer_share"), 2, 100)})
    if not dg.get("batch"):
        missing.append("diagnostics: batch-consistency check (diagnostics/batch_check_*.json)")
    for ds in DATASET_ORDER:
        b = (dg.get("batch") or {}).get(ds)
        if b:
            rows.append({"_group": "batch", "check": f"Batch 1 vs batch {int(b['batch_size_compared']) if b.get('batch_size_compared') else DASH}",
                         "dataset": _label(ds), "n": _fmt(b.get("n"), 0), "auroc": DASH, "change": DASH, "agree": DASH,
                         "maxdiff": _fmt(b.get("max_abs_diff_p"), 4), "no_answer": DASH})
    return rows


# ------------------------------------------------------------------ numbers
def _pct(v) -> float | None:
    v = _num(v)
    return None if v is None else round(100.0 * v, 2)


def _method_entries(e: dict, m: str, raw: dict) -> None:
    e[f"{m}_violation_pct"] = _pct(raw.get("violation_rate"))
    e[f"{m}_violation_ci_lo_pct"] = _pct(raw.get("violation_ci_lo"))
    e[f"{m}_violation_ci_hi_pct"] = _pct(raw.get("violation_ci_hi"))
    e[f"{m}_violation_cp_lo_pct"] = _pct(raw.get("violation_cp_lo"))
    e[f"{m}_violation_cp_hi_pct"] = _pct(raw.get("violation_cp_hi"))
    e[f"{m}_violation_sub_pct"] = _pct(raw.get("violation_sub_rate"))
    e[f"{m}_violation_pool_pct"] = _pct(raw.get("violation_pool_rate"))
    e[f"{m}_violation_given_feasible_pct"] = _pct(raw.get("violation_given_feasible"))
    e[f"{m}_n_cal_mean"] = _num(raw.get("n_cal_mean"))
    e[f"{m}_infeasible_pct"] = _pct(raw.get("infeasible_rate"))
    e[f"{m}_calls_per_1k"] = _num(raw.get("calls_per_1k_mean"))
    e[f"{m}_precision"] = _num(raw.get("precision_mean"))
    e[f"{m}_recall"] = _num(raw.get("recall_mean"))
    e[f"{m}_R_FA"] = _num(raw.get("R_FA_mean"))
    e[f"{m}_R_miss"] = _num(raw.get("R_miss_mean"))


def _shift_stats(raw: dict, with_n: bool = True) -> dict:
    inf = _pct(raw.get("infeasible_rate"))
    return {"n": (None if raw.get("n_cal_target") is None else int(raw["n_cal_target"])) if with_n else None,
            "violation_pct": _pct(raw.get("violation_rate")), "violation_ci_lo_pct": _pct(raw.get("violation_ci_lo")),
            "violation_ci_hi_pct": _pct(raw.get("violation_ci_hi")), "infeasible_pct": inf,
            "valid_pct": None if inf is None else round(100.0 - inf, 2), "calls_per_1k": _num(raw.get("calls_per_1k_mean")),
            "R_FA": _num(raw.get("R_FA_mean")), "R_miss": _num(raw.get("R_miss_mean"))}


def shift_numbers(shift_rows: list[dict]) -> dict:
    """One shift dataset: scenario -> method -> statistics; recalibration and one_video are keyed by k as well.
    Reports the violation share and the valid share (100 - infeasible) at every k; no minimal-k statistic."""
    shift: dict = {}
    names = {"target_recal": "recalibration", "target_one_video": "one_video"}
    for r in shift_rows:
        raw = r["_raw"]
        scen, m = raw["scenario"], raw["method"]
        if scen in names:
            k = int(raw["k_target"])
            e = _shift_stats(raw)
            e["n"] = k
            shift.setdefault(names[scen], {}).setdefault(m, {})[str(k)] = e
        else:
            shift.setdefault(scen, {})[m] = _shift_stats(raw)
    return shift


def headline_numbers(main_rows: list[dict], shift_rows: list[dict], settings: dict, det: str) -> dict:
    per: dict[str, dict] = {}
    for r in main_rows:
        raw = r["_raw"]
        _method_entries(per.setdefault(raw["dataset"], {}), raw["method"], raw)
    for ds, e in per.items():
        e["recall_ceiling"] = recall_ceiling(ds, det)
        ours, va = e.get("ours_bonf_calls_per_1k"), e.get("verify_all_calls_per_1k")
        feasible = (e.get("ours_bonf_infeasible_pct") is not None and e["ours_bonf_infeasible_pct"] < 100
                    and e.get("verify_all_infeasible_pct") is not None and e["verify_all_infeasible_pct"] < 100)
        e["call_reduction_vs_verify_all_pct"] = (round(100.0 * (1 - ours / va), 2)
                                                 if feasible and ours is not None and va not in (None, 0) else None)

    def collect(key):
        return [e[key] for e in per.values() if e.get(key) is not None]

    def rng(key):
        v = collect(key)
        return {"min": min(v) if v else None, "max": max(v) if v else None}

    overall = {
        "ours_bonf_violation_pct": rng("ours_bonf_violation_pct"),
        "ours_pt_violation_pct": rng("ours_pt_violation_pct"),
        "det_f1_violation_pct": rng("det_f1_violation_pct"),
        "det_empirical_violation_pct": rng("det_empirical_violation_pct"),
        "cascade_empirical_violation_pct": rng("cascade_empirical_violation_pct"),
        "call_reduction_vs_verify_all_pct": rng("call_reduction_vs_verify_all_pct"),
        "ours_bonf_infeasible_pct": rng("ours_bonf_infeasible_pct"),
        "datasets": sorted(per, key=_ds_sort_key),
    }
    return {"settings": settings, "per_dataset": per, "overall": overall, "shift": shift_numbers(shift_rows),
            "note": "Violation % is over all splits (finite-population risk on the whole test reservoir); other means "
                    "are over feasible splits. call_reduction_vs_verify_all_pct = 1 - calls(ours_bonf) / calls(verify_all) "
                    "over the splits in which both returned a setting, with a bootstrap interval over partitions "
                    "(per_dataset.<ds>.paired)."}


def augment_numbers(numbers: dict, base_rows, delta_rows, paired_rows, feas_rows, req_rows, group_rows, class_rows,
                    prev_rows, diag: dict, eff: pd.DataFrame, meta: dict, det, vlm, view, n_cal, alpha, beta) -> None:
    per = numbers["per_dataset"]
    ds_of = lambda raw: raw["dataset"]  # noqa: E731
    for r in base_rows:
        raw = r["_raw"]
        _method_entries(per.setdefault(ds_of(raw), {}), raw["method"], raw)
    for r in delta_rows:
        raw = r["_raw"]
        e = per.setdefault(raw["dataset"], {}).setdefault("delta_sensitivity", {}).setdefault(f"{raw['delta']:g}", {})
        e[raw["method"]] = {"violation_pct": _pct(raw.get("violation_rate")), "violation_ci_lo_pct": _pct(raw.get("violation_ci_lo")),
                            "violation_ci_hi_pct": _pct(raw.get("violation_ci_hi")),
                            "infeasible_pct": _pct(raw.get("infeasible_rate")), "calls_per_1k": _num(raw.get("calls_per_1k_mean"))}
    for r in paired_rows:
        raw = r["_raw"]
        e = per.setdefault(raw["dataset"], {}).setdefault("paired", {})
        e[f"{raw['method_a']}_vs_{raw['method_b']}"] = {
            "reduction_pct": _num(raw.get("reduction_pct")), "reduction_ci_lo_pct": _num(raw.get("reduction_lo")),
            "reduction_ci_hi_pct": _num(raw.get("reduction_hi")), "diff_calls_per_1k": _num(raw.get("diff")),
            "diff_ci_lo": _num(raw.get("diff_lo")), "diff_ci_hi": _num(raw.get("diff_hi")),
            "n_both_feasible": _num(raw.get("n_both")), "feasible_a_pct": _pct(raw.get("feasible_a")),
            "feasible_b_pct": _pct(raw.get("feasible_b")), "n": int(raw["n_cal_target"])}
        if raw["method_a"] == "ours_bonf" and raw["method_b"] == "verify_all":
            e2 = per[raw["dataset"]]
            e2["call_reduction_vs_verify_all_pct"] = _num(raw.get("reduction_pct"))
            e2["call_reduction_vs_verify_all_ci_lo_pct"] = _num(raw.get("reduction_lo"))
            e2["call_reduction_vs_verify_all_ci_hi_pct"] = _num(raw.get("reduction_hi"))
    red = [e["call_reduction_vs_verify_all_pct"] for e in per.values() if e.get("call_reduction_vs_verify_all_pct") is not None]
    numbers["overall"]["call_reduction_vs_verify_all_pct"] = {"min": min(red) if red else None, "max": max(red) if red else None}
    for r in group_rows:
        raw = r["_raw"]
        per.setdefault(raw["dataset"], {}).setdefault("group_risk", {})[raw["method"]] = {
            "test_groups_mean": _num(raw.get("n_test_groups_mean")),
            "share_groups_fa_over_alpha_pct": _pct(raw.get("grp_fa_exceed_mean")),
            "share_groups_miss_over_beta_pct": _pct(raw.get("grp_miss_exceed_mean")),
            "group_fa_q90": _num(raw.get("grp_fa_q90_mean")), "group_miss_q90": _num(raw.get("grp_miss_q90_mean"))}
    for r in class_rows:
        raw = r["_raw"]
        per.setdefault(raw["dataset"], {}).setdefault("class_risk", {}).setdefault(raw["method"], {})[f"class_{raw['class']}"] = {
            "R_FA": _num(raw.get(f"R_FA_c{raw['class']}_mean")), "R_miss": _num(raw.get(f"R_miss_c{raw['class']}_mean"))}
    for r in feas_rows:
        e = per.setdefault(r["_ds"], {}).setdefault("feasibility", {})
        e[v1.target_key(r["_a"], r["_b"])] = {"ours_bonf_feasible_pct": _num(r["feas_ours"].replace(DASH, "nan")),
                                              "det_ltt_feasible_pct": _num(r["feas_det"].replace(DASH, "nan"))}
    for r in req_rows:
        per.setdefault(r["_ds"], {}).setdefault("required_n", {})[v1.target_key(r["_a"], r["_b"])] = {
            "n_feasible_50": _num(r["n50"].replace(DASH, "nan")), "n_feasible_90": _num(r["n90"].replace(DASH, "nan")),
            "largest_n_tried": _num(r["largest"].replace(DASH, "nan"))}
    for (ds, d, v, w), dg in diag.items():
        if (d, v, w) == (det, vlm, view) and ds in per:
            per[ds]["diagnostics"] = {k: _num(x) for k, x in dg.items()}
            e = eff[(eff.dataset == ds) & (eff.detector == d) & (eff.vlm == v) & (eff.view == w)] if not eff.empty else eff
            if len(e):
                per[ds]["effective_hypotheses"] = {
                    str(int(n)): {"grid_size": int(g.grid_size.iloc[0]),
                                  "alert_sets_mean": _num(g.n_alert_sets.mean()) if "n_alert_sets" in g else None,
                                  "alert_sets_min": _num(g.n_alert_sets.min()) if "n_alert_sets" in g else None,
                                  "alert_sets_max": _num(g.n_alert_sets.max()) if "n_alert_sets" in g else None,
                                  "loss_vectors_mean": _num(g.n_loss_vectors.mean())}
                    for n, g in e.groupby("n_cal_target")}
    prev: dict = {}
    for r in prev_rows:
        raw = r["_raw"]
        prev.setdefault(raw["dataset"], {}).setdefault(f"{raw['prevalence']:g}", {})[raw["method"]] = {
            "violation_pct": _pct(raw.get("violation_rate")), "infeasible_pct": _pct(raw.get("infeasible_rate")),
            "calls_per_1k": _num(raw.get("calls_per_1k_mean"))}
    numbers["prevalence"] = prev
    numbers["design"] = meta


_DS_BY_LABEL: dict = {}


def _ds_key(label: str) -> str:
    return _DS_BY_LABEL.get(label, label)


# ------------------------------------------------------------------ figures
def fig_feasibility(feas: pd.DataFrame, out: Path, delta: float, n_cal: int, det, vlm, view) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f = _at_delta(feas[(feas.detector == det) & (feas.vlm == vlm) & (feas.view == view) & (feas.method == "ours_bonf")], delta)
    dss = sorted({d for d in f.dataset.unique() if not _is_shift(d)}, key=_ds_sort_key)
    if not dss:
        return []
    fig, axes = plt.subplots(1, len(dss), figsize=(3.4 * len(dss) + 0.6, 3.0), squeeze=False)
    for ax, ds in zip(axes[0], dss):
        fd = f[f.dataset == ds]
        n = _n_for(fd, n_cal)
        piv = fd[fd.n_cal_target == n].pivot(index="alpha", columns="beta", values="feasible_rate").sort_index()
        im = ax.imshow(100 * piv.values, vmin=0, vmax=100, cmap="Blues", origin="lower", aspect="auto")
        ax.set_xticks(range(len(piv.columns)), [f"{b:g}" for b in piv.columns], fontsize=7)
        ax.set_yticks(range(len(piv.index)), [f"{a:g}" for a in piv.index], fontsize=7)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                ax.text(j, i, f"{100 * piv.values[i, j]:.0f}", ha="center", va="center", fontsize=6.5,
                        color="white" if piv.values[i, j] > 0.6 else "#0b0b0b")
        ax.set_xlabel("Miss target β")
        ax.set_ylabel("False-alert target α")
        ax.set_title(f"{_label(ds)} (n = {n})", fontsize=9)
    fig.suptitle(f"Splits with a valid setting (%), cascade + LTT, δ = {delta:g}", fontsize=9.5, x=0.01, ha="left")
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="%")
    paths = []
    for ext in ("pdf", "png"):
        p = out / f"fig_feasibility.{ext}"
        fig.savefig(p, bbox_inches="tight", dpi=300)
        paths.append(p)
    plt.close(fig)
    return paths


# ------------------------------------------------------------------ entry point
MAIN_COLS = [("dataset", "Dataset", "Dataset"), ("method", "Method", "Method"), ("n", "n", "$n$"),
             ("violation", "Violation (%)", r"Viol.\ (\%)"), ("viol_ci", "95% CI over partitions", r"95\% CI"),
             ("infeasible", "Infeasible (%)", r"Infeas.\ (\%)"),
             ("r_fa", "R_FA", r"$R_{FA}$"), ("r_miss", "R_miss", r"$R_{miss}$"), ("precision", "Precision", "Prec."),
             ("recall", "Recall", "Rec."), ("calls", "VLM calls / 1,000 frames", "Calls/1k"),
             ("gpu_ms", "Compute ms / frame (batch 1, CPU preparation included)", "ms/frame")]
BASE_COLS = MAIN_COLS[:-1]
LAT_COLS = [("kind", "Stage", "Stage"), ("model", "Model", "Model"), ("backend", "Backend", "Backend"),
            ("mean_ms", "Batch-1 mean (ms)", "Mean (ms)"), ("p95_ms", "Batch-1 p95 (ms)", "p95 (ms)"),
            ("serving_ms", "Serving batch (ms per frame / candidate)", "Serving (ms)"),
            ("scoring_ms", "Scoring batch (ms per candidate)", "Scoring (ms)"),
            ("throughput", "Throughput at scoring batch (calls/s)", "Calls/s")]
GPU_COLS = [("method", "Method", "Method")] + [
    (f"{ds}_{b}", f"{DATASET_LABELS[ds]}, {'batch 1' if b == 'b1' else 'batch 16'} (ms/frame)",
     f"{DATASET_LABELS[ds]} {'b1' if b == 'b1' else 'b16'}") for ds in DATASET_ORDER for b in ("b1", "b16")]
SENS_COLS = [("run", "Sensitivity run", "Run"), ("dataset", "Dataset", "Dataset"), ("method", "Method", "Method"),
             ("violation", "Violation (%)", r"Viol.\ (\%)"), ("infeasible", "Infeasible (%)", r"Infeas.\ (\%)"),
             ("calls", "VLM calls / 1,000 units", "Calls/1k"), ("recall_ceiling", "Recall ceiling", "Recall ceil."),
             ("calls_diff", "Cascade + LTT calls vs main run", r"$\Delta$ calls")]
SHIFT_COLS = [("dataset", "Dataset", "Dataset"), ("scenario", "Scenario", "Scenario"),
              ("n", "Calibration frames", "$n$"), ("method", "Method", "Method"),
              ("violation", "Violation (%)", r"Viol.\ (\%)"), ("viol_ci", "95% CI", r"95\% CI"),
              ("infeasible", "Infeasible (%)", r"Infeas.\ (\%)"), ("calls", "VLM calls / 1,000 frames", "Calls/1k")]
DELTA_COLS = [("dataset", "Dataset", "Dataset"), ("method", "Method", "Method"), ("delta", "δ", r"$\delta$"),
              ("n", "n", "$n$"), ("violation", "Violation (%)", r"Viol.\ (\%)"), ("viol_ci", "95% CI", r"95\% CI"),
              ("infeasible", "Infeasible (%)", r"Infeas.\ (\%)"), ("calls", "VLM calls / 1,000 frames", "Calls/1k")]
PAIR_COLS = [("dataset", "Dataset", "Dataset"), ("pair", "Comparison (A vs B)", "A vs B"), ("n", "n", "$n$"),
             ("feas_a", "A feasible (%)", "A feas.\\ (\\%)"), ("feas_b", "B feasible (%)", "B feas.\\ (\\%)"),
             ("n_both", "Splits with both", "Both"), ("calls_a", "A calls/1k", "A calls/1k"),
             ("calls_b", "B calls/1k", "B calls/1k"), ("reduction", "Reduction of A vs B (%)", "Reduction (\\%)"),
             ("red_ci", "95% CI over partitions", "95\\% CI")]
FEAS_COLS = [("dataset", "Dataset", "Dataset"), ("target", "Targets", "Targets"), ("n", "n", "$n$"),
             ("feas_ours", "Cascade + LTT feasible (%)", "Cascade feas.\\ (\\%)"), ("feas_ours_ci", "95% CI", "95\\% CI"),
             ("feas_det", "Detector + LTT feasible (%)", "Detector feas.\\ (\\%)")]
REQ_COLS = [("dataset", "Dataset", "Dataset"), ("target", "Targets", "Targets"),
            ("n50", "Smallest n, valid in >= 50% of splits", "$n_{50}$"),
            ("n90", "Smallest n, valid in >= 90% of splits", "$n_{90}$"), ("largest", "Largest n tried", "Max $n$")]
GROUP_COLS = [("dataset", "Dataset", "Dataset"), ("method", "Method", "Method"), ("n", "n", "$n$"),
              ("groups", "Test groups", "Groups"), ("fa_over", "Groups over α (%)", r"Over $\alpha$ (\%)"),
              ("miss_over", "Groups over β (%)", r"Over $\beta$ (\%)"), ("fa_q90", "90th pct group R_FA", "Q90 FA"),
              ("miss_q90", "90th pct group R_miss", "Q90 miss")]
CLASS_COLS = [("dataset", "Dataset", "Dataset"), ("method", "Method", "Method"), ("class", "Class", "Class"),
              ("r_fa", "R_FA", r"$R_{FA}$"), ("r_miss", "R_miss", r"$R_{miss}$"), ("violation", "Violation (%)", r"Viol.\ (\%)"),
              ("calls", "VLM calls / 1,000 frames", "Calls/1k")]
PREV_COLS = [("dataset", "Dataset", "Dataset"), ("method", "Method", "Method"), ("share", "Events kept (%)", "Kept (\\%)"),
             ("n", "n", "$n$"), ("violation", "Violation (%)", r"Viol.\ (\%)"),
             ("infeasible", "Infeasible (%)", r"Infeas.\ (\%)"), ("calls", "VLM calls / 1,000 frames", "Calls/1k")]
CHECK_COLS = [("check", "Check", "Check"), ("dataset", "Dataset", "Dataset"), ("n", "Candidates", "Cands."),
              ("auroc", "AUROC of p", "AUROC $p$"), ("change", "Change vs default", "Change"),
              ("agree", "Same decision at 0.5 (%)", r"Agree (\%)"), ("maxdiff", "Largest |p difference|", r"Max $|\Delta p|$"),
              ("no_answer", "No Yes/No answer (%)", r"No answer (\%)")]
DIAG_COLS = [("dataset", "Dataset", "Dataset"), ("model", "Verifier", "Verifier"), ("cands", "Pool candidates", "Cands."),
             ("auroc_s", "AUROC of s", "AUROC $s$"),
             ("auroc_p", "AUROC of p", "AUROC $p$"), ("auroc_fused", "AUROC of s*p", "AUROC $sp$"),
             ("auroc_p_hi", "AUROC of p, s >= 0.3", "AUROC $p$, $s\\geq 0.3$"),
             ("no_answer", "No Yes/No answer (%)", "No answer (\\%)"), ("n", "n", "$n$"),
             ("eff_sets", "Distinct alert sets", "Alert sets"), ("eff_loss", "Distinct loss vectors", "Loss vec."),
             ("grid", "Grid size", "Grid")]


def report(exp: dict, out: Path | None = None, det: str = "yolo26s", vlm: str = "qwen3vl-4b",
           view: str = "crop_scene_def") -> dict:
    root = work_root()
    tag = exp.get("results_tag")
    out = Path(out) if out else root / ("report" if not tag else f"report_{tag}")
    out.mkdir(parents=True, exist_ok=True)
    fig = exp.get("figures", {})
    alpha, beta, n_cal = float(fig.get("alpha", 0.1)), fig.get("beta", 0.2), int(fig.get("n_cal", 1000))
    beta = None if beta is None else float(beta)
    delta = main_delta(exp)
    results = results_root(exp.get("results_tag")).name  # results/ or results_<tag>/
    summ_all = collect_summaries(root, results=results)
    summ = _at_delta(summ_all, delta)
    shift = _at_delta(collect_summaries(root, shift=True, results=results), delta)
    paired = collect_files(root, "paired_cost.csv", results)
    feas = collect_files(root, "feasibility.csv", results)
    req = collect_files(root, "required_n.csv", results)
    eff = collect_files(root, "effective_hypotheses.csv", results)
    prev = collect_files(root, "prevalence/summary.csv", results)
    diag = collect_json(root, "diagnostics.json", results)
    metas = collect_json(root, "meta.json", results)
    det_lat, vlm_lat = collect_bench(root)
    bench = v1.collect_bench(root)
    missing: list[str] = []
    if summ.empty:
        missing.append(f"no {results}/*/*/*/*/summary.csv under {root}")
    for ds in set(summ.dataset.unique()) if not summ.empty else []:
        _DS_BY_LABEL[_label(ds)] = ds

    setting = f"α = {alpha:g}, β = {beta if beta is not None else 'none'}, δ = {delta:g}"
    note = ("† calibrated with a finite-sample guarantee. Violation: share of all splits in which the risk of the selected "
            "setting on the whole test reservoir exceeded its target (should be at most δ for † methods); the interval is a "
            "bootstrap over partitions. Other columns are means over splits where the method returned a setting; "
            "– means no setting in any split or no measurement.")
    main_rows = table_main(summ, alpha, beta, n_cal, det, vlm, view, det_lat, vlm_lat, missing, bench)
    paths = write_table(main_rows, MAIN_COLS, out, "table3_main",
                        f"Main results ({det}, {vlm}, {VIEW_LABELS.get(view, view)}; {setting}, n = {n_cal})", note)
    abl_rows = table_ablations(summ, alpha, beta, n_cal, det, vlm, view, missing)
    paths += write_table(abl_rows, ABLATION_COLS, out, "table4_ablations",
                         f"Ablations of the calibrated cascade ({setting}, n = {n_cal})", note)
    lat_rows = table_latency(det_lat, vlm_lat, missing, bench)
    gpus = sorted({str(b.get("gpu")) for b in list(bench["det"].values()) + list(bench["vlm"].values()) if b.get("gpu")})
    paths += write_table(lat_rows, LAT_COLS, out, "table5_latency",
                         "Measured latency" + (f" on {', '.join(gpus)}" if gpus else ""),
                         "Detector: latency per frame at batch 1 and ms per frame at the serving batch. VLM: latency per verification "
                         "call at batch 1 (crop, scene, JPEG and base64 preparation on the CPU included), ms per candidate at the "
                         "serving batch (16) and at the scoring batch size (64; 32 for 8B and 30B-A3B), calls per second at the scoring batch.")
    shift_rows = table_shift(shift, alpha, beta, n_cal, missing)
    paths += write_table(shift_rows, SHIFT_COLS, out, "table_shift",
                         f"Dataset-shift study on CCTV-Gun ({setting})",
                         note + " Old domain: the source datasets the detector was trained on; new domain: the held-out "
                                "target dataset. The last scenario calibrates on frames of ONE target video and tests on all "
                                "other target videos.")
    base_rows = table_baselines(summ, alpha, beta, n_cal, det, vlm, view, missing)
    paths += write_table(base_rows, BASE_COLS, out, "table_baselines",
                         f"Policy families and p-values ({det}, {vlm}; {setting}, n = {n_cal})",
                         note + " ours_pt_prec: violation is judged on the pooled-precision risk (expected false alerts "
                                "above α times expected alerts), the others on the frame-averaged false-alert proportion.")
    delta_rows = table_delta(summ_all, alpha, beta, n_cal, det, vlm, view, missing)
    paths += write_table(delta_rows, DELTA_COLS, out, "table_delta",
                         f"Sensitivity to δ (α = {alpha:g}, β = {beta if beta is not None else 'none'}, n = {n_cal})", note)
    pair_rows = table_paired(paired, alpha, beta, n_cal, delta, det, vlm, view, missing)
    paths += write_table(pair_rows, PAIR_COLS, out, "table_paired",
                         f"Paired cost differences ({setting}, n = {n_cal})",
                         "Computed over the splits in which both methods returned a setting; feasibility of each method is "
                         "shown beside the cost. Reduction = 1 - sum(calls A) / sum(calls B). Interval: bootstrap over partitions.")
    feas_rows, req_rows = table_feasibility(feas, req, exp, n_cal, delta, det, vlm, view, missing)
    paths += write_table(feas_rows, FEAS_COLS, out, "table_feasibility",
                         f"Share of splits with a valid setting (δ = {delta:g}, n = {n_cal})",
                         "Learn then Test with Bonferroni; the full (alpha, beta) grid is in feasibility_map.csv.")
    paths += write_table(req_rows, REQ_COLS, out, "table_required_n",
                         f"Calibration size needed to certify the targets (δ = {delta:g})",
                         "Smallest calibration size among those tried at which the cascade + LTT found a valid setting in "
                         "at least 50% (90%) of splits; – means not reached at the largest size allowed.")
    group_rows = table_group_risk(main_rows, summ, alpha, beta, n_cal, delta, det, vlm, view)
    paths += write_table(group_rows, GROUP_COLS, out, "table_group_risk",
                         f"Per-group realised risk of the selected setting ({setting}, n = {n_cal})",
                         "Share of test groups (videos, clips; one frame per group where no video key exists) whose realised "
                         "false-alert (miss) proportion exceeds α (β); mean over splits.")
    class_rows = table_class_risk(summ, alpha, beta, n_cal, det, vlm, view)
    paths += write_table(class_rows, CLASS_COLS, out, "table_class_risk",
                         f"Class-wise realised risks ({setting}, n = {n_cal})",
                         "Shared setting for all classes (ours_bonf, ours_pt) against one calibration per class with δ/C each.")
    prev_rows = table_prevalence(prev, alpha, beta, det, vlm, view, delta)
    paths += write_table(prev_rows, PREV_COLS, out, "table_prevalence",
                         f"Rare-event sensitivity ({setting})",
                         "Every frame without events is kept; the stated share of the frames with events is kept.")
    diag_rows = table_diagnostics(diag, eff, n_cal, det, vlm, view)
    paths += write_table(diag_rows, DIAG_COLS, out, "table_diagnostics",
                         f"Verifier diagnostics and effective hypotheses ({det}, every verifier found)",
                         "AUROC over all pool candidates (true = matched to a ground-truth object). Distinct alert sets: "
                         "settings of the grid with different alert sets on a calibration set (mean over splits at n); the "
                         "Bonferroni correction always uses the full grid.")

    theory = required_n_theory(deltas(exp))
    theory.to_csv(out / "required_n_theory.csv", index=False)
    if not feas.empty:
        feas.to_csv(out / "feasibility_map.csv", index=False)
        req.to_csv(out / "required_n.csv", index=False)
        paths += fig_feasibility(feas, out, delta, n_cal, det, vlm, view)

    settings = {"alpha": alpha, "beta": beta, "delta": delta, "n_cal": n_cal, "detector": det, "vlm": vlm, "view": view}
    numbers = headline_numbers(main_rows, shift_rows, settings, det)
    shift_by: dict = {}
    for ds in sorted({r["_raw"]["dataset"] for r in shift_rows}):
        shift_by[ds] = shift_numbers([r for r in shift_rows if r["_raw"]["dataset"] == ds])
    design_meta = {"deltas": deltas(exp), "main_delta": delta, "partitions": None, "draws_per_partition": None,
                   "splits_per_n": None, "allowed_n": {}}
    for (ds, d, v, w), m in metas.items():
        if (d, v, w) == (det, vlm, view) and isinstance(m, dict) and "design" in m:
            dz = m["design"]
            design_meta["partitions"], design_meta["draws_per_partition"] = dz.get("partitions"), dz.get("draws")
            design_meta["allowed_n"][ds] = dz.get("allowed_n")
            if ds in numbers["per_dataset"]:
                numbers["per_dataset"][ds]["pool"] = {k: m.get(k) for k in ("frames", "candidates", "groups", "unit", "grid_size")}
    if design_meta["partitions"] is not None and design_meta["draws_per_partition"] is not None:
        design_meta["splits_per_n"] = int(design_meta["partitions"]) * int(design_meta["draws_per_partition"])
    augment_numbers(numbers, base_rows, delta_rows, [{"_raw": r.to_dict()} for _, r in
                    _paired_main(paired, alpha, beta, n_cal, delta, det, vlm, view).iterrows()],
                    feas_rows, req_rows, group_rows, class_rows, prev_rows, diag, eff, design_meta, det, vlm, view,
                    n_cal, alpha, beta)
    numbers["required_n_theory"] = [
        {k: (None if (isinstance(v, float) and math.isnan(v)) else v) for k, v in r.items()}
        for r in theory.to_dict("records")]
    existing_tags = {tag_: collect_summaries(root, results=f"results_{tag_}") for tag_ in v1.SENS_TAGS
                     if (root / f"results_{tag_}").exists()}
    existing_tags = {t_: _at_delta(sdf, delta) for t_, sdf in existing_tags.items()}
    shift_exact = shift_numbers([r for r in shift_rows if r["_raw"]["dataset"] == SHIFT_DATASET])
    numbers = v1.build_numbers(
        numbers, root=root, results=results, exp=exp, det=det, vlm=vlm, view=view, alpha=alpha, beta=beta, n_cal=n_cal,
        delta=delta, diag=diag, summ_by_tag=existing_tags, abl_rows=abl_rows, feas=feas, theory=theory,
        recall_fn=recall_ceiling, shift_by_dataset=shift_by, shift_exact=shift_exact, summ=summ)
    lat = numbers["latency"]
    gpu_rows = table_gpu_time(lat, missing)
    paths += write_table(gpu_rows, GPU_COLS, out, "table17_gpu_time",
                         f"Compute time per frame at the main targets ({setting}, n = {n_cal})",
                         "Detector latency plus VLM calls per frame times the VLM latency, both measured, CPU image preparation "
                         "included. b1: batch 1 for both stages; b16: detector at the serving batch and VLM at batch 16. "
                         "Detector-only methods use the detector time alone; – means no setting in any split or no benchmark. "
                         "The same numbers are in numbers.json latency.gpu_ms.* and latency.gpu_ms_batched.*.")
    sens_rows = table_sensitivity(numbers["sensitivity"], missing)
    paths += write_table(sens_rows, SENS_COLS, out, "table_sensitivity",
                         f"Sensitivity runs ({setting}, n = {n_cal})",
                         "Each run is a separate results folder (results_unit, results_group, results_unfiltered, results_iou03, "
                         "results_hoeffding). A run whose folder was not found is listed as missing; its values are not zero.")
    chk_rows = table_diagnostic_checks(numbers["diagnostics"], missing)
    paths += write_table(chk_rows, CHECK_COLS, out, "table_diagnostics_checks",
                         "Prompt-wording and batch-consistency checks of the verifier",
                         "Paraphrase test on SH17 pool candidates; batch check compares p_j at batch 1 with the scoring batch and a permuted batch.")
    (out / "numbers.json").write_text(json.dumps(numbers, indent=2), encoding="utf-8")
    (out / "missing.txt").write_text("\n".join(missing) + ("\n" if missing else ""), encoding="utf-8")
    if missing:
        LOG.warning("%d expected results are missing; see %s", len(missing), out / "missing.txt")
    for p in paths:
        LOG.info("Table: %s", p)
    LOG.info("Numbers: %s", out / "numbers.json")
    absent = v1.missing_required(numbers)
    if absent:
        print(f"rcc report: {len(absent)} required numbers.json keys are absent (docs/NUMBERS_KEYS.md):")
        for k in absent:
            print("  " + k)
        raise SystemExit(1)
    null_blocks = sorted(k for k, v in numbers.get("status", {}).items() if v == "missing")
    if null_blocks:
        LOG.warning("Blocks without input files (keys present, values null): %s", ", ".join(null_blocks))
    return numbers


def _paired_main(paired: pd.DataFrame, alpha, beta, n_cal, delta, det, vlm, view) -> pd.DataFrame:
    """Paired rows at the figure setting, one n per dataset (the requested size, else the largest available)."""
    if paired.empty:
        return paired
    p = _at_delta(paired[(paired.detector == det) & (paired.vlm == vlm) & (paired.view == view)], delta)
    parts = []
    for ds, g in p.groupby("dataset"):
        d_all = pick(g, alpha, beta)
        n = _n_for(d_all, n_cal)
        parts.append(d_all[d_all.n_cal_target == n])
    return pd.concat(parts, ignore_index=True) if parts else p.iloc[0:0]
