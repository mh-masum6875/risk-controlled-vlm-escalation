"""Command line: `python -m rccascade <command> ...` (or `rcc <command>` after `pip install -e .`).

Pipeline per dataset:
    prepare -> [audit] -> train -> extract -> count -> score (+ score-merge) -> evaluate -> figures
Extras: shift, bench, qualitative, download-weights, demo (GPU-free synthetic run).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

from .utils import (LOG, candidates_dir, dataset_config, detectors_config, experiment_config, experiment_tag, load_json,
                    read_table, results_root, setup_logging, vlm_config, weights_dir, work_root)


def _beta(x: str):
    return None if x.lower() in ("none", "null", "") else float(x)


def _experiment(path: str | None) -> dict:
    """Experiment config plus its results tag: any config other than configs/experiment.yaml writes
    to results_<tag>/ (e.g. configs/experiment_group.yaml -> results_group/), never over results/."""
    exp = experiment_config(path)
    tag = experiment_tag(path, exp)
    if tag:
        exp = {**exp, "results_tag": tag}
        LOG.info("Experiment config %s: results go to %s", path, results_root(tag))
    return exp


def cmd_prepare(a):
    from .data.prepare import prepare
    prepare(dataset_config(a.dataset), limit=a.limit, workers=a.workers, link_mode=a.link_mode, skip_export=a.skip_export,
            leakage_filter=False if a.no_leakage_filter else None)


def cmd_make_unfiltered(a):
    from .data.unfiltered import make_unfiltered
    cfg = dataset_config(a.dataset)
    res = make_unfiltered(cfg["name"], cfg["classes"], name=a.name, link=not a.no_link_detectors)
    print(f"{a.name or cfg['name'] + '_unfiltered'}: pool {res['pool_main']} -> {res['pool_unfiltered']} frames "
          f"({res['pool_frames_added']} leaking frames kept)")


def cmd_audit(a):
    from .data.audit import audit, audit_heads
    cfg = dataset_config(a.dataset)
    if a.level == "head":
        audit_heads(cfg["name"], n_per_class=a.n, seed=a.seed, split=a.split or "pool")
    else:
        audit(cfg["name"], cfg["classes"], n=a.n, split=a.split or "pool", seed=a.seed)


def cmd_audit_score(a):
    from .data.audit import audit_heads_score, audit_score
    if a.key:
        out = Path(a.out) if a.out else Path(a.key).with_name("audit_score.json")
        res = audit_heads_score(a.key, a.a, a.b, out_json=out)
        # log lines go to stdout too, so the JSON is printed last: everything from the first "{" on is the document
        LOG.info("Audit statistics written to %s (rcc report reads datasets/sh17/audit_heads/audit_score.json)", out)
        print(json.dumps(res, indent=2))
    else:
        audit_score(a.csv)


def cmd_train(a):
    from .detect.train import train
    det_cfg = detectors_config()["detectors"][a.detector]
    train(dataset_config(a.dataset), a.detector, det_cfg, device=a.device, smoke=a.smoke)


def cmd_extract(a):
    from .detect.extract import extract
    extract(dataset_config(a.dataset), a.detector, detectors_config()["extract"], device=a.device,
            splits=tuple(a.splits), limit=a.limit)


def cmd_count(a):
    cfg = dataset_config(a.dataset)
    meta = load_json(candidates_dir(cfg["name"], a.detector) / "meta.json")
    cands = read_table(candidates_dir(cfg["name"], a.detector) / "candidates.parquet")
    n = int((cands.split == "pool").sum())
    print(f"{cfg['name']}/{a.detector}: {meta['frames']} frames, {n} pool candidates "
          f"({meta.get('pool_candidates_per_frame', 0):.2f}/frame), recall ceiling {meta.get('pool_recall_ceiling')}")
    for rate in (10, 25, 50):
        print(f"  at {rate} candidates/s one VLM pass takes about {n / rate / 3600:.1f} GPU-hours")


def cmd_score(a):
    from .vlm.score import score
    score(dataset_config(a.dataset), a.detector, a.vlm, a.view, vlm_config(), backend_name=a.backend,
          shard=a.shard, num_shards=a.num_shards, limit=a.limit)


def cmd_score_merge(a):
    from .vlm.score import merge
    merge(dataset_config(a.dataset)["name"], a.detector, a.vlm, a.view)


def cmd_evaluate(a):
    from .eval.run import run
    run(dataset_config(a.dataset), a.detector, a.vlm, a.view, _experiment(a.experiment),
        methods=a.methods, n_splits=a.n_splits)


def cmd_shift(a):
    from .eval.shift import run_shift
    run_shift(dataset_config(a.dataset), a.detector, a.vlm, a.view, _experiment(a.experiment),
              methods=a.methods, n_splits=a.n_splits)


def cmd_figures(a):
    import pandas as pd
    from .eval.plots import make_all
    exp = _experiment(a.experiment)
    root = results_root(exp.get("results_tag"))
    files = [Path(p) for p in glob.glob(str(root / "*" / a.detector / a.vlm / a.view / "splits.*"))]
    if not files:
        raise SystemExit(f"No results under {root}/*/{a.detector}/{a.vlm}/{a.view}")
    splits = pd.concat([read_table(f) for f in files], ignore_index=True)
    shift_files = [Path(p) for p in glob.glob(str(root / "*" / a.shift_detector / a.vlm / a.view / "shift" / "splits.*"))]
    shift = pd.concat([read_table(f) for f in shift_files], ignore_index=True) if shift_files else None
    tag = exp.get("results_tag")
    out = Path(a.out) if a.out else work_root() / ("figures" if not tag else f"figures_{tag}") / f"{a.detector}__{a.vlm}__{a.view}"
    for p in make_all(splits, out, exp, shift):
        LOG.info("Figure: %s", p)


def cmd_report(a):
    from .eval.report import report
    report(_experiment(a.experiment), Path(a.out) if a.out else None, det=a.detector, vlm=a.vlm, view=a.view)


def cmd_qualitative(a):
    from .eval.qualitative import qualitative
    qualitative(dataset_config(a.dataset)["name"], a.detector, a.vlm, a.view, a.alpha, _beta(a.beta), a.n_cal,
                tag=_experiment(a.experiment).get("results_tag") if a.experiment else None)


def cmd_bench(a):
    from .bench.latency import bench
    bench(dataset_config(a.dataset), a.detector, a.vlm, a.view, device=a.device, skip_detector=a.skip_detector)


def cmd_download(a):
    """Fetch weights on the login node (compute nodes may have no internet)."""
    weights = weights_dir()
    weights.mkdir(parents=True, exist_ok=True)
    os.chdir(weights)  # Ultralytics and RF-DETR save into the current folder; jobs read from here
    dets = detectors_config()["detectors"]
    if not a.skip_detectors:
        from ultralytics import YOLO
        for name, d in dets.items():
            if d["family"] == "yolo":
                YOLO(d["weights"])
                LOG.info("Downloaded %s", d["weights"])
        # Ultralytics' AMP check loads a small model and plotting needs a font; fetch both now,
        # because compute nodes may be offline (which file the check uses depends on the version)
        for extra in ("yolo26n.pt", "yolo11n.pt"):
            try:
                YOLO(extra)
            except Exception as e:  # noqa: BLE001
                LOG.warning("Could not fetch %s (%s)", extra, e)
        try:
            from ultralytics.utils.checks import check_font
            check_font("Arial.ttf")
        except Exception as e:  # noqa: BLE001
            LOG.warning("Could not fetch the plotting font (%s)", e)
        try:
            import rfdetr
            for name, d in dets.items():
                if d["family"] == "rfdetr":
                    getattr(rfdetr, d["model_class"])()
                    LOG.info("Downloaded %s pretrained weights", d["model_class"])
        except Exception as e:  # noqa: BLE001
            LOG.warning("RF-DETR weights not downloaded: %s", e)
    if not a.skip_vlms:
        from huggingface_hub import snapshot_download
        for name, m in vlm_config()["models"].items():
            if a.vlms and name not in a.vlms:
                continue
            snapshot_download(m["hf_id"])
            LOG.info("Downloaded %s", m["hf_id"])


def cmd_demo(a):
    import numpy as np
    import pandas as pd
    from .calib.grid import build_grid
    from .calib.tables import build_tables
    from .eval.plots import make_all
    from .eval.run import evaluate_tables, summarize
    from .eval.synthetic import make_pool, make_shift_pool

    exp = experiment_config(a.experiment)
    exp = {**exp, "n_splits": a.n_splits}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    grid = build_grid(exp["grid"]["tau"], exp["grid"]["tau_v"], exp["grid"].get("include_never", True))
    cands, frames, p = make_pool(a.frames, seed=0)
    t = build_tables(cands, frames, p, grid)
    LOG.info("Synthetic pool: %d frames, %d candidates, grid of %d settings", len(frames), len(cands), len(grid))
    df = evaluate_tables(t, exp, tag={"dataset": "synthetic", "detector": "synthetic", "vlm": "synthetic", "view": "-"})
    df.to_csv(out / "splits.csv.gz", index=False)
    summ = summarize(df)
    summ.to_csv(out / "summary.csv", index=False)
    from .eval.shift import SHIFT_METHODS, target_recalibration
    cs, fs, ps = make_shift_pool(seed=1)
    ts = build_tables(cs, fs, ps, grid)
    src, tgt = np.flatnonzero(ts.domains == "source"), np.flatnonzero(ts.domains == "target")
    exp_s = {**exp, "calibration_sizes": [1000]}
    tag = {"dataset": "synthetic", "detector": "synthetic", "vlm": "synthetic", "view": "-"}
    parts = [evaluate_tables(ts, exp_s, SHIFT_METHODS, {**tag, "scenario": "source_to_target"}, src, tgt)]
    parts += target_recalibration(ts, exp, src, tgt, list(SHIFT_METHODS) + ["ours_transfer"], tag)
    shift = pd.concat(parts, ignore_index=True)
    summarize(shift).to_csv(out / "shift_summary.csv", index=False)
    for pth in make_all(df, out / "figures", exp, shift):
        LOG.info("Figure: %s", pth)
    key = summ[(summ.alpha == exp["figures"]["alpha"]) & (summ.n_cal_target == exp["figures"]["n_cal"])]
    cols = ["method", "beta", "infeasible_rate", "violation_rate", "R_FA_mean", "R_miss_mean", "calls_per_1k_mean"]
    print(key[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rcc", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help_):
        sp = sub.add_parser(name, help=help_)
        sp.set_defaults(fn=fn)
        return sp

    def ds(sp):
        sp.add_argument("--dataset", required=True, help="sh17 | dfire | cctv_gun | cctv_gun_shift or a yaml path")

    def dvv(sp):
        ds(sp)
        sp.add_argument("--detector", required=True)
        sp.add_argument("--vlm", required=True)
        sp.add_argument("--view", default="crop_scene_def")

    sp = add("prepare", cmd_prepare, "build manifest, groups and YOLO/COCO exports")
    ds(sp)
    sp.add_argument("--limit", type=int)
    sp.add_argument("--workers", type=int, default=8)
    sp.add_argument("--link-mode", choices=["symlink", "hardlink", "copy"])
    sp.add_argument("--skip-export", action="store_true")
    sp.add_argument("--no-leakage-filter", action="store_true", help="keep pool frames that duplicate detector-training frames")

    sp = add("make-unfiltered", cmd_make_unfiltered, "derive <ds>_unfiltered (pool without the leakage filter) from a prepared dataset")
    ds(sp)
    sp.add_argument("--name", help="derived dataset name (default: <dataset>_unfiltered, matching configs/datasets/<dataset>_unfiltered.yaml)")
    sp.add_argument("--no-link-detectors", action="store_true", help="do not link the trained detectors of the main dataset")

    sp = add("audit", cmd_audit, "draw a random sample of labelled frames for hand-checking")
    ds(sp)
    sp.add_argument("--n", type=int, default=200, help="heads per rule class (head level) or frames (frame level)")
    sp.add_argument("--level", choices=["head", "frame"], default="head")
    sp.add_argument("--split", help="default: pool")
    sp.add_argument("--seed", type=int, default=0)

    sp = add("audit-score", cmd_audit_score, "agreement rate from a filled audit.csv")
    sp.add_argument("--csv", help="frame-level audit.csv")
    sp.add_argument("--key", help="head-level key.csv (with --a and --b)")
    sp.add_argument("--a")
    sp.add_argument("--b")
    sp.add_argument("--out", help="JSON output (default: audit_score.json next to key.csv)")

    sp = add("train", cmd_train, "fine-tune a detector")
    ds(sp)
    sp.add_argument("--detector", required=True, help="key in configs/detectors.yaml")
    sp.add_argument("--device", default="0")
    sp.add_argument("--smoke", action="store_true", help="1 epoch on a small fraction, to test the setup")

    sp = add("extract", cmd_extract, "run the detector and save candidates")
    ds(sp)
    sp.add_argument("--detector", required=True)
    sp.add_argument("--device", default="0")
    sp.add_argument("--splits", nargs="+", default=["pool"])
    sp.add_argument("--limit", type=int)

    sp = add("count", cmd_count, "candidate counts and a VLM time estimate")
    ds(sp)
    sp.add_argument("--detector", required=True)

    sp = add("score", cmd_score, "score candidates with a VLM (resumable, shardable)")
    dvv(sp)
    sp.add_argument("--backend", choices=["vllm", "hf"])
    sp.add_argument("--shard", type=int, default=0)
    sp.add_argument("--num-shards", type=int, default=1)
    sp.add_argument("--limit", type=int)

    sp = add("score-merge", cmd_score_merge, "join score parts into scores.parquet")
    dvv(sp)

    for name, fn, h in (("evaluate", cmd_evaluate, "calibration/test splits for all methods"),
                        ("shift", cmd_shift, "camera-shift study")):
        sp = add(name, fn, h)
        dvv(sp)
        sp.add_argument("--experiment")
        sp.add_argument("--methods", nargs="+")
        sp.add_argument("--n-splits", type=int)

    sp = add("figures", cmd_figures, "paper figures from all datasets' results")
    sp.add_argument("--detector", required=True)
    sp.add_argument("--vlm", required=True)
    sp.add_argument("--view", default="crop_scene_def")
    sp.add_argument("--shift-detector", default="yolo26s")
    sp.add_argument("--experiment")
    sp.add_argument("--out")

    sp = add("report", cmd_report, "paper tables (Markdown + LaTeX) and headline numbers from all results")
    sp.add_argument("--experiment")
    sp.add_argument("--out")
    sp.add_argument("--detector", default="yolo26s", help="detector for the main table")
    sp.add_argument("--vlm", default="qwen3vl-4b")
    sp.add_argument("--view", default="crop_scene_def")

    sp = add("qualitative", cmd_qualitative, "crop grid of what the VLM caught and missed")
    dvv(sp)
    sp.add_argument("--alpha", type=float, default=0.1)
    sp.add_argument("--beta", default="0.2")
    sp.add_argument("--n-cal", type=int, default=1000, help="falls back to the largest feasible size below it")
    sp.add_argument("--experiment", help="read results_<tag>/ of a non-default experiment config")

    sp = add("bench", cmd_bench, "detector and VLM latency")
    ds(sp)
    sp.add_argument("--detector", required=True)
    sp.add_argument("--vlm")
    sp.add_argument("--view", default="crop_scene_def")
    sp.add_argument("--device", default="0")
    sp.add_argument("--skip-detector", action="store_true", help="VLM only (for the rcc-vlm environment)")

    sp = add("download-weights", cmd_download, "pre-download detector and VLM weights (login node)")
    sp.add_argument("--vlms", nargs="+")
    sp.add_argument("--skip-detectors", action="store_true")
    sp.add_argument("--skip-vlms", action="store_true")

    sp = add("demo", cmd_demo, "GPU-free end-to-end run on a synthetic pool")
    sp.add_argument("--out", default="outputs/synthetic_demo")
    sp.add_argument("--frames", type=int, default=8000)
    sp.add_argument("--n-splits", type=int, default=50)
    sp.add_argument("--experiment")
    from .bench.commands import register as register_gpu   # GPU-side protocol: freeze-prompts, bench-equiv, ...
    register_gpu(sub)
    return p


def main(argv=None) -> None:
    setup_logging()
    args = build_parser().parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
