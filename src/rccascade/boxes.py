"""Box utilities (xyxy, pixel coordinates)."""
from __future__ import annotations

import numpy as np


def as_boxes(b) -> np.ndarray:
    b = np.asarray(b, dtype=np.float64)
    return b.reshape(-1, 4)


def area(b: np.ndarray) -> np.ndarray:
    b = as_boxes(b)
    return np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)


def intersection(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = as_boxes(a), as_boxes(b)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    return np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    inter = intersection(a, b)
    union = area(a)[:, None] + area(b)[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def overlap_coefficient(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """|A∩B| / min(|A|, |B|): 1 when one box contains the other."""
    inter = intersection(a, b)
    denom = np.minimum(area(a)[:, None], area(b)[None, :])
    return np.where(denom > 0, inter / np.maximum(denom, 1e-12), 0.0)


def greedy_match(pred: np.ndarray, scores: np.ndarray, gt: np.ndarray, thr: float) -> np.ndarray:
    """One-to-one greedy matching, highest score first (COCO style).

    Returns, for each prediction, the index of its matched GT box or -1.
    """
    pred, gt = as_boxes(pred), as_boxes(gt)
    out = np.full(len(pred), -1, dtype=np.int64)
    if len(pred) == 0 or len(gt) == 0:
        return out
    ious = iou_matrix(pred, gt)
    taken = np.zeros(len(gt), dtype=bool)
    for i in np.argsort(-np.asarray(scores), kind="stable"):
        row = np.where(taken, -1.0, ious[i])
        j = int(np.argmax(row))
        if row[j] >= thr:
            out[i] = j
            taken[j] = True
    return out


def nms(boxes: np.ndarray, scores: np.ndarray, thr: float) -> np.ndarray:
    """Plain NMS; returns kept indices sorted by score."""
    boxes = as_boxes(boxes)
    order = np.argsort(-np.asarray(scores), kind="stable")
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        ious = iou_matrix(boxes[i:i + 1], boxes[order[1:]])[0]
        order = order[1:][ious < thr]
    return np.asarray(keep, dtype=np.int64)


def clip_boxes(b: np.ndarray, w: int, h: int) -> np.ndarray:
    b = as_boxes(b).copy()
    b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0, w)
    b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0, h)
    return b


def yolo_to_xyxy(cx, cy, bw, bh, w, h):
    return ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)
