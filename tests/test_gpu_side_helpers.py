"""Shared fakes for tests/test_gpu_side_*.py (no GPU, no models)."""
import hashlib

import numpy as np
from PIL import Image

from rccascade.data.manifest import write_manifest
from rccascade.utils import dataset_dir, detector_dir, save_json

DS_CFG = {
    "name": "toy", "classes": ["alert", "other"], "alert_classes": ["alert"], "iou_match": 0.5, "camera": "test",
    "vlm_prompts": {"alert": {"question": "Is it an alert?", "definition": "A test object."}},
}
VCFG = {"models": {"fake": {"hf_id": "none", "backend": "vllm", "batch_size": 7, "chat_template_kwargs": {}}},
        "crop": {}, "scene": {}, "seed": 0,
        "paraphrases": {"toy": {"alert": [
            {"name": "pa", "invert": False, "question": "Is this an alert object?", "definition": "A test object."},
            {"name": "pb", "invert": True, "question": "Is this NOT an alert?", "definition": "A test object."}]}},
        "bench": {"band": [0.2, 0.8], "band_strata": 4, "n_candidates": 16, "warmup_calls": 2, "serving_batch": 4,
                  "n_frames_e2e": 20, "seed": 0}}


def make_dataset(tmp_path, n=60, n_det_val=15):
    """n pool frames then n_det_val det_val frames; one true alert on most frames."""
    rng = np.random.default_rng(0)
    frames = []
    for i in range(n + n_det_val):
        p = tmp_path / "img" / f"{i}.jpg"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)).save(p)
        boxes = [[10.0 + i % 5, 10.0, 50.0, 60.0, 0]] if i % 3 else []
        boxes.append([90.0, 20.0, 130.0, 80.0, 1])
        frames.append({"frame_id": f"toy/{i}", "image": str(p), "width": 160, "height": 120, "source": "toy",
                       "split": "pool" if i < n else "det_val", "group": f"g{i // 2}", "domain": "source",
                       "dup_cluster": i, "boxes": boxes})
    write_manifest(frames, dataset_dir("toy") / "manifest.jsonl")
    save_json({"family": "yolo", "weights": "none"}, detector_dir("toy", "fake") / "detector.json")
    return frames


class FakeRunner:
    def __init__(self, info, ex_cfg, device="0", **kw):
        self.class_offset = 0

    def predict(self, paths, conf):
        out = []
        for p in paths:
            i = int(str(p).rsplit("/", 1)[-1].split(".")[0])
            b, s, c = [[140.0, 90.0, 158.0, 118.0]], [0.3 + 0.01 * (i % 10)], [0]
            if i % 3:
                b.append([10.0 + i % 5, 10.0, 50.0, 60.0])
                s.append(0.5 + 0.005 * (i % 60))
                c.append(0)
            b.append([90.0, 20.0, 130.0, 80.0])
            s.append(0.9)
            c.append(1)
            out.append((np.array(b), np.array(s), np.array(c)))
        return out


def _p_from_conv(conv, noise=0.0):
    url = conv[0]["content"][0]["image_url"]["url"]
    text = conv[0]["content"][-1]["text"]
    h = int(hashlib.md5((url + text).encode()).hexdigest()[:6], 16) / 0xFFFFFF
    return min(1.0, max(0.0, h + noise))


class FakeVLM:
    """Deterministic p from image + prompt. nan_every: every k-th answer has neither Yes nor No.
    batch_noise: added to p when more than one conversation is in the call (a batch-composition effect)."""
    uses_urls = True
    info = {"dtype": "fake"}

    def __init__(self, nan_every=0, batch_noise=0.0):
        self.nan_every, self.batch_noise, self.calls, self.sizes = nan_every, batch_noise, 0, []

    def score(self, conversations):
        self.sizes.append(len(conversations))
        res = []
        for conv in conversations:
            self.calls += 1
            if self.nan_every and self.calls % self.nan_every == 0:
                res.append({"p_yes": float("nan"), "lp_yes": -float("inf"), "lp_no": -float("inf"), "top_token": "Maybe"})
                continue
            p = _p_from_conv(conv, self.batch_noise if len(conversations) > 1 else 0.0)
            res.append({"p_yes": p, "lp_yes": float(np.log(max(p, 1e-6))), "lp_no": float(np.log(max(1 - p, 1e-6))),
                        "top_token": "Yes" if p >= 0.5 else "No"})
        return res
