"""`rcc train`: fine-tune a YOLO26 or RF-DETR detector on a prepared dataset."""
from __future__ import annotations

import os
import random
import shutil
from datetime import datetime, timezone
from pathlib import Path

from ..utils import LOG, dataset_dir, detector_dir, resolve_weights, save_json, weights_dir, working_dir


def seed_everything(seed: int, deterministic: bool = True) -> dict:
    """Identical seed and determinism handling for every detector.

    Seeds python, numpy and torch (CPU and CUDA) and, with `deterministic`, asks torch for deterministic
    kernels (warn_only, so an op without a deterministic version warns instead of crashing a 10 h job).
    Returns what was set, which is stored in detector.json."""
    state = {"seed": int(seed), "deterministic": bool(deterministic)}
    os.environ.setdefault("PYTHONHASHSEED", str(int(seed)))
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:  # pragma: no cover
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.use_deterministic_algorithms(True, warn_only=True)
        state["torch"] = torch.__version__
    except ImportError:
        state["torch"] = None
    return state


def train(ds_cfg: dict, det_name: str, det_cfg: dict, device: str = "0", smoke: bool = False) -> Path:
    ds = ds_cfg["name"]
    out = detector_dir(ds, det_name)
    out.mkdir(parents=True, exist_ok=True)
    args = dict(det_cfg.get("train_args", {}))
    family = det_cfg["family"]
    seed = int(args.get("seed", 0))
    deterministic = bool(args.get("deterministic", True))
    seed_state = seed_everything(seed, deterministic)
    seed_passed = None
    if family == "yolo":
        from ultralytics import YOLO

        if smoke:
            args.update(epochs=1, fraction=0.05, patience=0)
        # inside weights_dir(): the AMP check and font files fetched by download-weights are found offline
        with working_dir(weights_dir()):
            _last = out / "run" / "weights" / "last.pt"
            _resume = __import__("os").environ.get("RCC_RESUME") == "1" and _last.exists()
            model = YOLO(str(_last) if _resume else resolve_weights(det_cfg["weights"]))
            model.train(**({"resume": True} if _resume else {}), data=str(dataset_dir(ds) / "yolo" / "data.yaml"), project=str(out), name="run",
                        exist_ok=True, device=device, **args)
        seed_passed = "seed" in args
        best = Path(getattr(model.trainer, "best", out / "run" / "weights" / "best.pt"))
        final = out / "best.pt"
    elif family == "rfdetr":
        import rfdetr

        if smoke:
            args.update(epochs=1)
            LOG.warning("RF-DETR smoke run still uses the full training set for one epoch.")
        cls = getattr(rfdetr, det_cfg["model_class"])
        # RF-DETR looks for its pretrained checkpoint in the current folder (downloading it if absent)
        with working_dir(weights_dir()):
            model = cls()
            # `deterministic` is a YOLO argument; for RF-DETR it is applied by seed_everything above.
            rf_args = {k: v for k, v in args.items() if k != "deterministic"}
            kw = dict(dataset_dir=str(dataset_dir(ds) / "coco"), output_dir=str(out / "run"),
                      device=_torch_device(device))
            try:
                model.train(**kw, **rf_args)
                seed_passed = "seed" in rf_args
            except (TypeError, ValueError) as e:
                if "seed" not in rf_args or "seed" not in str(e):
                    raise
                # this RF-DETR version has no seed training argument: the global seeding above still applies
                LOG.warning("RF-DETR rejected the seed argument (%s); training with global seeding only.", e)
                rf_args.pop("seed")
                model.train(**kw, **rf_args)
                seed_passed = False
        best = out / "run" / "checkpoint_best_total.pth"
        if not best.exists():
            best = out / "run" / "checkpoint_best_ema.pth"
        final = out / "best.pth"
    else:
        raise ValueError(f"Unknown detector family {family}")
    if not best.exists():
        raise FileNotFoundError(f"Training finished but no best checkpoint at {best}")
    shutil.copy2(best, final)
    info = {"dataset": ds, "detector": det_name, "family": family, "weights": str(final),
            "model_class": det_cfg.get("model_class"), "base_weights": det_cfg.get("weights"),
            "classes": ds_cfg["classes"], "train_args": args, "smoke": smoke, "seeding": seed_state,
            "seed_passed_to_trainer": seed_passed,
            "trained_at": datetime.now(timezone.utc).isoformat()}
    save_json(info, out / "detector.json")
    LOG.info("Saved %s", final)
    return final


def _torch_device(device: str) -> str:
    return "cpu" if device == "cpu" else f"cuda:{device}" if device.isdigit() else device
