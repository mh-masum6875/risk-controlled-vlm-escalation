"""`rcc extract`: run a trained detector over the pool and save alert-class candidates.

Every alert-class detection with score >= extract.conf becomes a candidate. Candidates are matched
one-to-one to ground-truth boxes of the same class (IoU >= iou_match, highest score first), which
fixes `is_true` once for all thresholds. Frames keep their number of ground-truth alert objects.
"""
from __future__ import annotations

import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from ..boxes import as_boxes, greedy_match, iou_matrix, nms
from ..data.manifest import read_manifest
from ..utils import (LOG, candidates_dir, chunks, dataset_dir, detector_dir, load_json, progress, save_json,
                     weights_dir, working_dir, write_table)


def split_tag(splits) -> str:
    """'' for the pool (the main files); 'det_val' etc. for any run without the pool, so a
    development-split extraction never overwrites the pool candidates (cand_ids restart at 0)."""
    splits = tuple(splits)
    return "" if "pool" in splits else "_" + "_".join(sorted(splits))


def candidate_files(ds: str, det: str, splits=("pool",)) -> tuple[Path, Path, Path]:
    """(candidates, frames, meta) paths for an extraction over `splits`."""
    d = candidates_dir(ds, det)
    t = split_tag(splits)
    return d / f"candidates{t}.parquet", d / f"frames{t}.parquet", d / f"meta{t}.json"


def describe_yolo_head(model) -> dict:
    """What the detection head is. Never raises: the attribute layout differs between versions."""
    out: dict = {}
    try:
        head = model.model.model[-1]
        out["head_class"] = type(head).__name__
        out["end2end"] = getattr(head, "end2end", None)
        out["has_one2one_branch"] = any(hasattr(head, a) for a in ("one2one", "one2one_cv2", "one2one_cv3"))
        out["head_max_det"] = getattr(head, "max_det", None)
    except Exception as e:  # noqa: BLE001
        out["error"] = f"could not inspect the head: {e!r}"
    return out


def set_yolo_end2end(model, value: bool | None) -> None:
    """Switch the YOLO26 head between its end-to-end (NMS-free) and NMS output when the config asks for it.
    value None leaves the default. Raises if the head has no such switch, so a setting is never silently ignored."""
    if value is None:
        return
    head = model.model.model[-1]
    if not hasattr(head, "end2end"):
        raise RuntimeError(f"yolo_end2end={value} requested but the {type(head).__name__} head has no 'end2end' switch")
    head.end2end = bool(value)
    LOG.info("YOLO head end2end set to %s", bool(value))


def probe_yolo_head(model, paths: list[str], device: str, conf: float = 0.05, max_det: int = 300,
                    half: bool = True, imgsz: int = 640) -> dict:
    """Does Ultralytics' `iou` argument change the output? Predict the same frames with iou=0.7 and iou=1.0
    (1.0 suppresses nothing) and compare detection counts. Equal counts mean no NMS is applied by the head
    (end-to-end head) at these settings; fewer detections at 0.7 mean NMS is applied."""
    counts = {}
    for iou in (0.7, 1.0):
        res = model.predict(source=paths, conf=conf, iou=iou, max_det=max_det, imgsz=imgsz, device=device,
                            half=half, verbose=False)
        counts[iou] = [int(len(r.boxes)) for r in res]
    a, b = np.asarray(counts[0.7]), np.asarray(counts[1.0])
    out = {"probe_frames": len(paths), "mean_dets_iou0.7": float(a.mean()) if len(a) else None,
           "mean_dets_iou1.0": float(b.mean()) if len(b) else None,
           "frames_where_iou_matters": int((a != b).sum()) if len(a) else 0}
    out["nms_applied_by_head"] = bool(out["frames_where_iou_matters"] > 0)
    return out


class Runner:
    """Thin wrapper giving YOLO and RF-DETR the same predict interface.

    `weights` overrides info['weights'] (e.g. a TensorRT engine); `rfdetr_optimize` overrides the config."""

    def __init__(self, info: dict, ex_cfg: dict, device: str = "0", weights: str | None = None,
                 rfdetr_optimize: bool | None = None):
        self.family = info["family"]
        self.cfg = ex_cfg
        self.device = device
        self.class_offset = 0
        self.weights = weights or info["weights"]
        if self.family == "yolo":
            from ultralytics import YOLO
            self.model = YOLO(self.weights)
            if not str(self.weights).endswith((".engine", ".onnx")):
                set_yolo_end2end(self.model, ex_cfg.get("yolo_end2end"))
        else:
            import rfdetr
            cls = getattr(rfdetr, info["model_class"])
            with working_dir(weights_dir()):  # in case the class also wants its base checkpoint
                if hasattr(cls, "from_checkpoint"):
                    self.model = cls.from_checkpoint(self.weights)
                else:
                    self.model = cls(pretrain_weights=self.weights)
            opt = ex_cfg.get("rfdetr_optimize", False) if rfdetr_optimize is None else rfdetr_optimize
            if hasattr(self.model, "optimize_for_inference") and opt:
                self.model.optimize_for_inference()

    def predict(self, paths: list[str], conf: float) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """`paths` are file paths or preloaded PIL images (the latency benchmark passes PIL images)."""
        out = []
        if self.family == "yolo":
            res = self.model.predict(source=paths, conf=conf, iou=self.cfg.get("ultralytics_iou", self.cfg.get("nms_iou", 0.7)),
                                     max_det=self.cfg.get("max_det", 100), imgsz=self.cfg.get("imgsz", 640),
                                     device=self.device, half=self.cfg.get("half", True), verbose=False)
            for r in res:
                b = r.boxes
                out.append((b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)))
        else:
            ims = [p if isinstance(p, Image.Image) else Image.open(p).convert("RGB") for p in paths]
            dets = self.model.predict(ims, threshold=conf)
            if not isinstance(dets, list):
                dets = [dets]
            for d in dets:
                out.append((np.asarray(d.xyxy, float).reshape(-1, 4), np.asarray(d.confidence, float),
                            np.asarray(d.class_id, int) + self.class_offset))
        return out


def candidates_from_pred(b: np.ndarray, s: np.ndarray, c: np.ndarray, alert_ids, conf: float, cand_nms: float,
                         top_k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Raw detections of one frame -> candidates: alert classes with score >= conf, class-wise NMS at
    `cand_nms` (applied to every detector, so the candidate rule is identical), highest scores first, top_k.
    Used by extraction, by `rcc bench-equiv` and inside the timed region of `rcc bench`."""
    keep = np.isin(c, list(alert_ids)) & (s >= conf)
    b, s, c = b[keep], s[keep], c[keep]
    sel: list = []
    for k in np.unique(c):
        idx = np.flatnonzero(c == k)
        sel.extend(idx[nms(b[idx], s[idx], cand_nms)])
    sel = np.asarray(sel, int)
    sel = sel[np.argsort(-s[sel], kind="stable")][:top_k]
    return b[sel], s[sel], c[sel]


GROUP_COLUMNS = ("video_key", "scene_key", "coarse_group", "has_video_key", "has_scene_key", "dup_cluster")


def frame_record(fr: dict, fidx: int, alert_ids, gc: np.ndarray) -> dict:
    """One row of frames.parquet from a manifest record.

    Besides the basic columns it carries the manifest group columns the evaluation reads (video_key, scene_key,
    coarse_group, has_video_key, has_scene_key, dup_cluster) and the ground-truth count of every alert class,
    n_gt_c<k> (k = class index), so that per-class risks need no manifest at evaluation time. A manifest written
    before v1 lacks the group columns: a singleton key per frame is used and has_video_key is False."""
    alert_ids = sorted(int(k) for k in alert_ids)
    gc = np.asarray(gc, dtype=int)
    row = {"frame_idx": fidx, "frame_id": fr["frame_id"], "image": fr["image"],
           "width": fr["width"], "height": fr["height"], "split": fr["split"],
           "group": fr["group"], "domain": fr.get("domain", "source"),
           "source": fr["source"], "n_gt": int(np.isin(gc, alert_ids).sum())}
    singleton = f"frame:{fr['frame_id']}"
    row["video_key"] = fr.get("video_key") or singleton
    row["has_video_key"] = bool(fr.get("has_video_key", False))
    row["scene_key"] = fr.get("scene_key") or row["video_key"]
    row["has_scene_key"] = bool(fr.get("has_scene_key", row["has_video_key"]))
    row["coarse_group"] = str(fr.get("coarse_group") or fr["group"])
    row["dup_cluster"] = int(fr["dup_cluster"]) if fr.get("dup_cluster") is not None else -1
    for k in alert_ids:
        row[f"n_gt_c{k}"] = int((gc == k).sum())
    return row


def infer_class_offset(runner: Runner, frames: list[dict], n: int = 64) -> int:
    """Pick the class-id offset (-1, 0, +1) that best agrees with GT on det_val frames."""
    sample = [f for f in frames if f["boxes"]][:n]
    if not sample:
        return 0
    agree = Counter()
    for fr, (b, s, c) in zip(sample, runner.predict([f["image"] for f in sample], conf=0.3)):
        gt = np.array([x[:4] for x in fr["boxes"]])
        gc = np.array([int(x[4]) for x in fr["boxes"]])
        if len(b) == 0:
            continue
        ious = iou_matrix(b, gt)
        for i in range(len(b)):
            j = int(np.argmax(ious[i]))
            if ious[i, j] >= 0.5:
                for off in (-1, 0, 1):
                    agree[off] += int(c[i] + off == gc[j])
    best = max((0, -1, 1), key=lambda o: (agree[o], o == 0))
    LOG.info("Class-id agreement on det_val by offset: %s -> using %+d", dict(agree), best)
    return best


def match_frame(b: np.ndarray, s: np.ndarray, c: np.ndarray, gt: np.ndarray, gc: np.ndarray,
                iou_match: float) -> np.ndarray:
    """Ground-truth index matched to each candidate of one frame (-1 if none): same class,
    IoU >= iou_match, one-to-one, greedy by decreasing score."""
    matched = np.full(len(b), -1)
    for k in np.unique(c):
        pi = np.flatnonzero(c == k)
        gi = np.flatnonzero(gc == k)
        if len(gi):
            m = greedy_match(b[pi], s[pi], gt[gi], iou_match)
            matched[pi] = np.where(m >= 0, gi[np.maximum(m, 0)], -1)
    return matched


def rematch(cands: pd.DataFrame, ds: str, iou_match: float) -> pd.DataFrame:
    """Recompute is_true/gt_idx at another IoU threshold from the manifest boxes.

    Candidates and their VLM scores do not change, only which of them count as true, so a
    sensitivity run (experiment config `iou_match: 0.3`) needs no GPU work.
    """
    man = {f["frame_id"]: f for f in read_manifest(dataset_dir(ds) / "manifest.jsonl")}
    gt_idx = np.full(len(cands), -1)
    for fid, idx in cands.groupby("frame_id", sort=False).indices.items():
        boxes = man[fid]["boxes"]
        if not boxes:
            continue
        gt = as_boxes([x[:4] for x in boxes])
        gc = np.array([int(x[4]) for x in boxes], dtype=int)
        sub = cands.iloc[idx]
        gt_idx[idx] = match_frame(sub[["x1", "y1", "x2", "y2"]].to_numpy(float), sub.score.to_numpy(float),
                                  sub.cls.to_numpy(int), gt, gc, iou_match)
    out = cands.copy()
    out["gt_idx"] = gt_idx
    out["is_true"] = gt_idx >= 0
    LOG.info("Re-matched candidates at IoU %.2f: %d true (was %d).", iou_match, int(out.is_true.sum()),
             int(cands.is_true.sum()))
    return out


def extract(ds_cfg: dict, det_name: str, ex_cfg: dict, device: str = "0", splits=("pool",),
            limit: int | None = None) -> None:
    ds = ds_cfg["name"]
    info = load_json(detector_dir(ds, det_name) / "detector.json")
    classes = ds_cfg["classes"]
    alert_ids = {classes.index(c) for c in ds_cfg["alert_classes"]}
    iou_match = float(ds_cfg.get("iou_match", 0.5))
    conf = float(ex_cfg.get("conf", 0.05))
    top_k = int(ex_cfg.get("top_k", 30))
    cand_nms = float(ex_cfg.get("candidate_nms_iou", 0.7))

    frames = read_manifest(dataset_dir(ds) / "manifest.jsonl")
    runner = Runner(info, ex_cfg, device)
    head_info: dict = {}
    if info["family"] == "yolo" and getattr(runner, "model", None) is not None:
        head_info = describe_yolo_head(runner.model)
        probe_paths = [f["image"] for f in frames if f["split"] in splits][:int(ex_cfg.get("probe_frames", 32))]
        if probe_paths:
            try:
                head_info.update(probe_yolo_head(runner.model, probe_paths, device, conf=conf,
                                                 max_det=int(ex_cfg.get("max_det", 100)),
                                                 half=bool(ex_cfg.get("half", True)), imgsz=int(ex_cfg.get("imgsz", 640))))
            except Exception as e:  # noqa: BLE001
                head_info["probe_error"] = repr(e)
        LOG.info("YOLO head: %s", head_info)
    if info["family"] == "rfdetr":
        runner.class_offset = infer_class_offset(runner, [f for f in frames if f["split"] == "det_val"])

    todo = [f for f in frames if f["split"] in splits]
    if limit:
        todo = todo[:limit]
    cand_rows, frame_rows = [], []
    t0 = time.time()
    batch = int(ex_cfg.get("batch", 16))
    for group in progress(list(chunks(todo, batch)), desc="extract"):
        preds = runner.predict([f["image"] for f in group], conf)
        for fr, (b, s, c) in zip(group, preds):
            fidx = len(frame_rows)
            gt = as_boxes([x[:4] for x in fr["boxes"]]) if fr["boxes"] else np.zeros((0, 4))
            gc = np.array([int(x[4]) for x in fr["boxes"]], dtype=int)
            frame_rows.append(frame_record(fr, fidx, alert_ids, gc))
            b, s, c = candidates_from_pred(b, s, c, alert_ids, conf, cand_nms, top_k)
            matched = match_frame(b, s, c, gt, gc, iou_match)
            for i in range(len(b)):
                cand_rows.append({"frame_idx": fidx, "frame_id": fr["frame_id"], "split": fr["split"],
                                  "cls": int(c[i]), "score": float(s[i]), "x1": float(b[i, 0]), "y1": float(b[i, 1]),
                                  "x2": float(b[i, 2]), "y2": float(b[i, 3]), "is_true": bool(matched[i] >= 0),
                                  "gt_idx": int(matched[i])})
    elapsed = time.time() - t0
    cands = pd.DataFrame(cand_rows)
    if cands.empty:
        cands = pd.DataFrame(columns=["frame_idx", "frame_id", "split", "cls", "score", "x1", "y1", "x2", "y2", "is_true", "gt_idx"])
    cands.insert(0, "cand_id", np.arange(len(cands)))
    fdf = pd.DataFrame(frame_rows)
    cand_path, frame_path, meta_path = candidate_files(ds, det_name, splits)
    write_table(cands, cand_path)
    write_table(fdf, frame_path)
    meta = {"dataset": ds, "detector": det_name, "conf": conf, "iou_match": iou_match, "top_k": top_k,
            "class_offset": runner.class_offset, "splits": list(splits), "frames": len(fdf),
            "candidates": len(cands), "seconds": elapsed, "limit": limit, "head": head_info,
            "weights": getattr(runner, "weights", info.get("weights")), "ultralytics_iou": ex_cfg.get("ultralytics_iou", ex_cfg.get("nms_iou", 0.7)),
            "candidate_nms_iou": cand_nms, "yolo_end2end_setting": ex_cfg.get("yolo_end2end"),
            "rfdetr_optimize": bool(ex_cfg.get("rfdetr_optimize", False))}
    for sp in splits:
        f_sp = fdf[fdf.split == sp]
        c_sp = cands[cands.split == sp]
        n_gt = int(f_sp.n_gt.sum())
        meta[f"{sp}_recall_ceiling"] = float(c_sp.is_true.sum() / n_gt) if n_gt else None
        meta[f"{sp}_candidates_per_frame"] = float(len(c_sp) / max(1, len(f_sp)))
        meta[f"{sp}_true_fraction"] = float(c_sp.is_true.mean()) if len(c_sp) else None
    save_json(meta, meta_path)
    LOG.info("Candidates: %s", meta)
