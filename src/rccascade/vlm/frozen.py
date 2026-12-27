"""Prompt freezing.

Prompts, views, crop parameters and answer parsing are developed on the detector checkpoint-selection split
(det_val) with Qwen3-VL-4B-Instruct and then frozen. `rcc freeze-prompts` writes `prompts_frozen.json`
(in $WORK_ROOT) with a SHA-256 hash of all of them BEFORE any pool frame is scored. Then:

  * `rcc score` on the pool refuses to run without the file, or when the current configs/code no longer
    reproduce the frozen hash;
  * every score file records the hash (parts/HASH marker, meta_shard*.json, scores_meta.json);
  * `load_scores` (used by `rcc evaluate`) refuses scores whose hash differs from the frozen file.

The hash covers: every dataset's alert-class prompts and the text rendered for every view; the crop and
scene parameters; the JPEG quality; the answer-parsing rule (Yes/No variants, normalisation, top-k, one
token, temperature 0); the per-model answer-affecting settings (checkpoint id, chat-template arguments,
top_logprobs); the paraphrase prompts; and a SHA-256 of the source code of the functions that build the
views, the prompts and parse the answer (so a code edit also changes the hash).

Set RCC_ALLOW_UNFROZEN=1 to bypass the checks (tests and throw-away experiments only; the score files then
record the hash 'unfrozen' and must not be used for the paper).
"""
from __future__ import annotations

import datetime as _dt
import glob
import hashlib
import inspect
import json
import os
import shutil
from pathlib import Path

from ..utils import CONFIG_DIR, LOG, dataset_config, load_json, save_json, work_root

FROZEN_NAME = "prompts_frozen.json"
ALLOW_ENV = "RCC_ALLOW_UNFROZEN"
UNFROZEN = "unfrozen"


class FrozenPromptError(RuntimeError):
    """Raised when scoring or evaluation would break the prompt-freezing protocol."""


def frozen_path() -> Path:
    env = os.environ.get("RCC_FROZEN_PATH")
    return Path(env).expanduser() if env else work_root() / FROZEN_NAME


def allow_unfrozen() -> bool:
    return os.environ.get(ALLOW_ENV, "0") not in ("", "0", "false", "False")


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()


def _src(*fns) -> dict:
    out = {}
    for fn in fns:
        try:
            out[fn.__name__] = hashlib.sha256(inspect.getsource(fn).encode("utf-8")).hexdigest()
        except (OSError, TypeError):  # source not available (frozen app): fall back to the qualified name
            out[fn.__name__] = "nosource:" + fn.__qualname__
    return out


# the answer-parsing rule, written out so a reader of prompts_frozen.json can see it
PARSING = {
    "answer_token": "first generated token only (max_tokens=1), greedy (temperature=0)",
    "candidates_considered": "top_logprobs tokens of that first position (default 20)",
    "yes_variants": "tokens equal to 'yes' after normalisation",
    "no_variants": "tokens equal to 'no' after normalisation",
    "normalisation": "strip whitespace, strip the characters .,!: from both ends, lower-case",
    "p_yes": "exp(lse(yes)) / (exp(lse(yes)) + exp(lse(no))) over the logprobs of the variants",
    "only_yes_present": 1.0, "only_no_present": 0.0,
    "neither_present": "NaN, stored as no_answer=True; evaluation uses p=0.5 for these",
}


def build_dataset_spec(ds_cfg: dict, views, build_text) -> dict:
    classes = list(ds_cfg["classes"])
    alert = list(ds_cfg["alert_classes"])
    camera = ds_cfg.get("camera", "surveillance")
    prompts = {c: ds_cfg["vlm_prompts"][c] for c in alert}
    rendered = {v: {c: build_text(v, prompts[c], camera) for c in alert} for v in views}
    return {"classes": classes, "alert_classes": alert, "camera": camera, "vlm_prompts": prompts, "rendered": rendered}


def build_shared_spec(vcfg: dict) -> dict:
    from .prompts import VIEWS, build_messages, build_text
    from .score import _conversation, _norm, yes_probability
    from .views import crop_view, scene_view, to_data_url

    models = {}
    for name, m in sorted(vcfg.get("models", {}).items()):
        models[name] = {"hf_id": m.get("hf_id"), "chat_template_kwargs": m.get("chat_template_kwargs") or {},
                        "top_logprobs": int(m.get("top_logprobs", 20)),
                        "limit_mm_per_prompt": (m.get("vllm_kwargs") or {}).get("limit_mm_per_prompt")}
    return {"views": list(VIEWS), "crop": vcfg.get("crop", {}), "scene": vcfg.get("scene", {}),
            "jpeg_quality_default": inspect.signature(to_data_url).parameters["quality"].default,
            "parsing": PARSING, "models": models, "paraphrases": vcfg.get("paraphrases", {}),
            "seed": vcfg.get("seed", 0),
            "code": _src(crop_view, scene_view, to_data_url, build_text, build_messages, _conversation, _norm,
                         yes_probability)}


def build_spec(vcfg: dict, ds_cfgs: dict) -> dict:
    from .prompts import VIEWS, build_text
    return {"shared": build_shared_spec(vcfg),
            "datasets": {n: build_dataset_spec(c, VIEWS, build_text) for n, c in sorted(ds_cfgs.items())}}


def hashes(spec: dict) -> dict:
    """{'hash': global, 'shared': ..., 'datasets': {name: ...}}."""
    return {"hash": _sha(spec), "shared": _sha(spec["shared"]),
            "datasets": {n: _sha(d) for n, d in spec["datasets"].items()}}


def dataset_names_in_configs() -> list:
    return sorted(Path(p).stem for p in glob.glob(str(CONFIG_DIR / "datasets" / "*.yaml")))


def pool_scoring_exists() -> list:
    """Existing pool score part files (scoring before freezing breaks the protocol)."""
    return sorted(glob.glob(str(work_root() / "vlm_scores" / "*" / "*" / "*" / "*" / "parts" / "*")))


def freeze(vcfg: dict, ds_cfgs: dict, path: Path | None = None, force: bool = False) -> dict:
    path = Path(path) if path else frozen_path()
    spec = build_spec(vcfg, ds_cfgs)
    h = hashes(spec)
    if path.exists():
        old = load_json(path)
        if old.get("hash") == h["hash"]:
            LOG.info("Prompts already frozen with the same hash %s (%s).", h["hash"][:12], path)
            return old
        if not force:
            raise FrozenPromptError(
                f"{path} exists with hash {old.get('hash', '?')[:12]} but the current configs hash to "
                f"{h['hash'][:12]}. Something changed after freezing. Revert it, or (only if no pool frame has "
                f"been scored with the old prompts) rerun with --force.")
        shutil.copy2(path, path.with_suffix(".json.bak-" + _dt.datetime.now().strftime("%Y%m%d%H%M%S")))
    elif pool_scoring_exists() and not force:
        raise FrozenPromptError(
            "Pool frames have already been scored (score parts exist) but no prompts_frozen.json was written "
            "first, so these scores cannot be called pre-registered. Use --force to freeze anyway and treat "
            "the affected experiments as exploratory.")
    doc = {**h, "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(), "developed_on": "det_val",
           "developed_with": "qwen3vl-4b", "spec": spec}
    save_json(doc, path)
    LOG.info("Froze prompts: hash %s -> %s (datasets: %s)", h["hash"][:12], path, ", ".join(spec["datasets"]))
    return doc


def load_frozen(path: Path | None = None) -> dict:
    path = Path(path) if path else frozen_path()
    if not path.exists():
        raise FrozenPromptError(
            f"{path} not found. Develop prompts on det_val, then run `python -m rccascade freeze-prompts` "
            f"BEFORE scoring any pool frame.")
    doc = load_json(path)
    if _sha(doc["spec"]) != doc["hash"]:
        raise FrozenPromptError(f"{path} was edited after freezing: its content no longer matches its hash.")
    return doc


def check_for_scoring(ds_cfg: dict, vcfg: dict, path: Path | None = None) -> dict:
    """Return {'hash', 'ds_hash', 'path'} if the current configs and code reproduce the frozen spec for this
    dataset; raise FrozenPromptError otherwise."""
    from .prompts import VIEWS, build_text
    doc = load_frozen(path)
    name = ds_cfg["name"]
    if name not in doc["datasets"]:
        raise FrozenPromptError(f"Dataset '{name}' was not part of the frozen spec ({sorted(doc['datasets'])}). "
                                f"Freeze again BEFORE scoring any pool frame.")
    cur_shared = _sha(build_shared_spec(vcfg))
    if cur_shared != doc["shared"]:
        raise FrozenPromptError("Views, crop/scene parameters, answer parsing, model settings, paraphrases or the "
                                "source of the view/prompt/parsing code changed since freezing "
                                f"(frozen {doc['shared'][:12]}, now {cur_shared[:12]}).")
    cur_ds = _sha(build_dataset_spec(ds_cfg, VIEWS, build_text))
    if cur_ds != doc["datasets"][name]:
        raise FrozenPromptError(f"The prompts of dataset '{name}' changed since freezing "
                                f"(frozen {doc['datasets'][name][:12]}, now {cur_ds[:12]}).")
    return {"hash": doc["hash"], "ds_hash": cur_ds, "path": str(path or frozen_path())}


def check_scores_hash(score_hash: str | None) -> None:
    """Evaluation guard: the hash recorded with a set of scores must equal the frozen file's hash."""
    if allow_unfrozen():
        return
    doc = load_frozen()
    if score_hash != doc["hash"]:
        raise FrozenPromptError(f"These VLM scores were produced with prompt hash {str(score_hash)[:12]} but the "
                                f"frozen hash is {doc['hash'][:12]}: refusing to evaluate. Rescore, or set "
                                f"{ALLOW_ENV}=1 for a throw-away run.")


def freeze_cli(datasets: list | None = None, force: bool = False) -> dict:
    from ..utils import vlm_config
    names = datasets or dataset_names_in_configs()
    return freeze(vlm_config(), {n: dataset_config(n) for n in names}, force=force)
