"""Shared helpers: config loading, table I/O, logging, progress bars."""
from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np
import pandas as pd
import yaml

LOG = logging.getLogger("rccascade")
PACKAGE_ROOT = Path(__file__).resolve().parents[2]  # repo root (…/RiskControlledCascade)
CONFIG_DIR = Path(os.environ.get("RCC_CONFIG_DIR", PACKAGE_ROOT / "configs"))  # install with `pip install -e .`


def setup_logging(level: int = logging.INFO) -> None:
    if LOG.handlers:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    LOG.addHandler(handler)
    LOG.setLevel(level)


# ---------------------------------------------------------------- configs
_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def expand_env(value: Any) -> Any:
    """Expand ${VAR} and ${VAR:-default} inside strings, recursively."""
    if isinstance(value, str):
        def repl(m: re.Match) -> str:
            name, default = m.group(1), m.group(2)
            env = os.environ.get(name)
            if env is not None:
                return env
            if default is not None:
                return default
            raise KeyError(f"Environment variable {name} is not set (used in {value!r}).")
        return _ENV.sub(repl, value)
    if isinstance(value, dict):
        return {k: expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env(v) for v in value]
    return value


def load_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return expand_env(yaml.safe_load(f) or {})


def dataset_config(name_or_path: str) -> dict:
    p = Path(name_or_path)
    if not p.suffix:
        p = CONFIG_DIR / "datasets" / f"{name_or_path}.yaml"
    cfg = load_yaml(p)
    cfg.setdefault("name", p.stem)
    return cfg


def detectors_config() -> dict:
    return load_yaml(CONFIG_DIR / "detectors.yaml")


def vlm_config() -> dict:
    return load_yaml(CONFIG_DIR / "vlm.yaml")


def experiment_config(path: str | Path | None = None) -> dict:
    return load_yaml(path or CONFIG_DIR / "experiment.yaml")


def work_root() -> Path:
    # absolute, so paths stay valid while a library call runs inside working_dir()
    return Path(os.environ.get("WORK_ROOT", "./work")).expanduser().absolute()


def data_root() -> Path:
    return Path(os.environ.get("DATA_ROOT", "./data")).expanduser().absolute()


def weights_dir() -> Path:
    """Pretrained detector weights fetched by `rcc download-weights` (login node)."""
    return work_root() / "weights"


def resolve_weights(name: str) -> str:
    """A bare file name such as yolo26s.pt is taken from weights_dir() when it is there."""
    p = Path(name)
    if not p.is_absolute() and len(p.parts) == 1 and (weights_dir() / p).exists():
        return str(weights_dir() / p)
    return name


@contextmanager
def working_dir(path: str | Path) -> Iterator[Path]:
    """Run a block inside `path`. Ultralytics and RF-DETR look for (and download) their
    pretrained files in the current folder, so model construction and training run inside
    weights_dir(); this lets offline compute nodes find the files fetched on the login node."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    prev = os.getcwd()
    os.chdir(path)
    try:
        yield path
    finally:
        os.chdir(prev)


# ---------------------------------------------------------------- paths
def dataset_dir(ds: str) -> Path:
    return work_root() / "datasets" / ds


def detector_dir(ds: str, det: str) -> Path:
    return work_root() / "detectors" / ds / det


def candidates_dir(ds: str, det: str) -> Path:
    return work_root() / "candidates" / ds / det


def scores_dir(ds: str, det: str, vlm: str, view: str) -> Path:
    return work_root() / "vlm_scores" / ds / det / vlm / view


def results_root(tag: str | None = None) -> Path:
    """`results/` for the main protocol; `results_<tag>/` for any other experiment config, so
    sensitivity runs never overwrite the main results."""
    return work_root() / ("results" if not tag else f"results_{tag}")


def results_dir(ds: str, det: str, vlm: str, view: str, tag: str | None = None) -> Path:
    return results_root(tag) / ds / det / vlm / view


def experiment_tag(path: str | Path | None, exp: dict) -> str | None:
    """Results tag of an experiment config: its `results_tag` key, else the file name without
    `experiment_` (configs/experiment_group.yaml -> group). The default config has no tag, and a
    config with `results_tag: null` reads and writes the main results/ folder whatever its name."""
    if "results_tag" in exp:
        return str(exp["results_tag"]) if exp["results_tag"] else None
    if not path:
        return None
    stem = Path(path).stem
    if stem == "experiment":
        return None
    return stem[len("experiment_"):] if stem.startswith("experiment_") and len(stem) > 11 else stem


# ---------------------------------------------------------------- tables
def _has_parquet() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


def write_table(df: pd.DataFrame, path: str | Path) -> Path:
    """Write a table as parquet if pyarrow is installed, otherwise as .csv.gz.

    `path` should end in .parquet; the returned path is the file actually written.
    """
    pq, csv = _table_paths(path)
    pq.parent.mkdir(parents=True, exist_ok=True)
    if _has_parquet():
        df.to_parquet(pq, index=False)
        return pq
    df.to_csv(csv, index=False)
    return csv


def _table_paths(path: str | Path) -> tuple[Path, Path]:
    """(x.parquet, x.csv.gz) for x, x.parquet or x.csv.gz."""
    path = Path(path)
    name = path.name
    for ext in (".csv.gz", ".parquet"):
        if name.endswith(ext):
            name = name[: -len(ext)]
            break
    return path.with_name(name + ".parquet"), path.with_name(name + ".csv.gz")


def read_table(path: str | Path) -> pd.DataFrame:
    pq, csv = _table_paths(path)
    if pq.exists() and _has_parquet():
        return pd.read_parquet(pq)
    if csv.exists():
        return pd.read_csv(csv)
    if pq.exists():
        raise ImportError(f"{pq} needs pyarrow to read; install it with `pip install pyarrow`.")
    raise FileNotFoundError(f"No table at {pq} or {csv}")


def table_exists(path: str | Path) -> bool:
    pq, csv = _table_paths(path)
    return pq.exists() or csv.exists()


def save_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"Not JSON serialisable: {type(o)}")


# ---------------------------------------------------------------- progress
def progress(it: Iterable, total: int | None = None, desc: str = "", every: float = 30.0) -> Iterator:
    """tqdm if available, else a log line every `every` seconds."""
    try:
        from tqdm import tqdm
        yield from tqdm(it, total=total, desc=desc, mininterval=5.0)
        return
    except ImportError:
        pass
    t0 = last = time.time()
    for i, x in enumerate(it, 1):
        yield x
        now = time.time()
        if now - last > every:
            rate = i / max(now - t0, 1e-9)
            tail = f"/{total}" if total else ""
            LOG.info("%s %d%s (%.1f/s)", desc, i, tail, rate)
            last = now


def chunks(seq: list, size: int) -> Iterator[list]:
    for i in range(0, len(seq), size):
        yield seq[i:i + size]
