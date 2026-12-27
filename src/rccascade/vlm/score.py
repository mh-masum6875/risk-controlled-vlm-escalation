"""`rcc score`: ask a VLM about every candidate once and cache P(yes).

P(yes) = softmax over the first generated token restricted to Yes/No variants:
    p = exp(lse(yes)) / (exp(lse(yes)) + exp(lse(no)))
Scores are written in resumable part files; `rcc score-merge` joins them into scores.parquet.
Two backends: vLLM (default, fast, batched) and Hugging Face transformers (batch 1, for checking).
"""
from __future__ import annotations

import math
import os
import time
from collections import Counter, OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from ..detect.extract import candidate_files, split_tag
from ..utils import (LOG, chunks, load_json, progress, read_table, save_json, scores_dir, table_exists, work_root,
                     write_table)
from .frozen import UNFROZEN, FrozenPromptError, allow_unfrozen, check_for_scoring, check_scores_hash
from .prompts import build_messages, build_text, uses_scene
from .views import crop_view, scene_view, to_data_url

YES, NO = ("yes",), ("no",)


def _norm(tok: str) -> str:
    return tok.strip().strip(".,!:").lower()


def _lse(xs: list[float]) -> float:
    if not xs:
        return -math.inf
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def yes_probability(token_logprobs: list[tuple[str, float]]) -> tuple[float, float, float]:
    """(p_yes, logprob_yes, logprob_no) from the first-token top-k list; p is NaN if neither appears."""
    ly = _lse([lp for t, lp in token_logprobs if _norm(t) in YES])
    ln = _lse([lp for t, lp in token_logprobs if _norm(t) in NO])
    if ly == -math.inf and ln == -math.inf:
        return math.nan, ly, ln
    if ln == -math.inf:
        return 1.0, ly, ln
    if ly == -math.inf:
        return 0.0, ly, ln
    return 1.0 / (1.0 + math.exp(ln - ly)), ly, ln


def gpu_info() -> dict:
    """{'name', 'capability', 'total_gb', 'count'} of GPU 0, or {} without CUDA."""
    try:
        import torch
        if not torch.cuda.is_available():
            return {}
        p = torch.cuda.get_device_properties(0)
        return {"name": p.name, "capability": [p.major, p.minor], "total_gb": p.total_memory / 2 ** 30,
                "count": torch.cuda.device_count()}
    except Exception:  # noqa: BLE001
        return {}


def resolve_dtype(mcfg: dict, info: dict) -> str | None:
    """vLLM dtype. RCC_VLLM_DTYPE overrides the config; otherwise float16 on GPUs without bf16 (compute
    capability < 8, e.g. the Tesla V100S fallback) and the model default (bf16) elsewhere."""
    env = os.environ.get("RCC_VLLM_DTYPE")
    if env:
        return env
    if mcfg.get("dtype"):
        return str(mcfg["dtype"])
    cap = info.get("capability")
    return "float16" if cap and cap[0] < 8 else None


def gpu_fit_check(mcfg: dict, tp: int, info: dict, util: float) -> None:
    """Fail early, with advice, when a model with a known weight size cannot fit on the GPUs of this job
    (e.g. the 61 GB Qwen3-VL-30B-A3B on two 32 GB V100S)."""
    need = mcfg.get("weights_gb")
    if not need or not info:
        return
    have = info["total_gb"] * tp * util
    if have < float(need):
        raise SystemExit(
            f"{mcfg['hf_id']} needs about {need} GB for weights alone, but {tp} x {info['name']} "
            f"({info['total_gb']:.0f} GB each, utilisation {util}) give {have:.0f} GB. Use gpu-a100 with 2 GPUs, or on "
            f"32 GB cards request more GPUs (e.g. RCC_TP=4 and sbatch --gpus=4), or skip this task.")


class VLLMBackend:
    uses_urls = True

    def __init__(self, mcfg: dict, seed: int = 0):
        from vllm import LLM, SamplingParams

        info = gpu_info()
        tp = int(os.environ.get("RCC_TP") or mcfg.get("tensor_parallel_size", 1))
        util = float(os.environ.get("RCC_GPU_MEM_UTIL") or mcfg.get("gpu_memory_utilization", 0.85))
        kwargs = dict(model=mcfg["hf_id"], limit_mm_per_prompt={"image": 2},
                      max_model_len=int(mcfg.get("max_model_len", 4096)),
                      gpu_memory_utilization=util,
                      tensor_parallel_size=tp, seed=seed,
                      trust_remote_code=True)
        dtype = resolve_dtype(mcfg, info)
        if dtype:
            kwargs["dtype"] = dtype
        kwargs.update(mcfg.get("vllm_kwargs", {}) or {})
        if info and info["count"] < kwargs["tensor_parallel_size"]:
            raise SystemExit(f"{mcfg['hf_id']} needs {kwargs['tensor_parallel_size']} GPUs (tensor_parallel_size) but "
                             f"this job sees {info['count']}: resubmit with --gpus={kwargs['tensor_parallel_size']}.")
        gpu_fit_check(mcfg, kwargs["tensor_parallel_size"], info, util)
        try:
            import vllm
            vver = vllm.__version__
        except Exception:  # noqa: BLE001
            vver = None
        self.info = {"gpu": info.get("name"), "gpu_total_gb": info.get("total_gb"), "dtype": kwargs.get("dtype", "auto"),
                     "tensor_parallel_size": kwargs["tensor_parallel_size"], "vllm": vver}
        LOG.info("vLLM backend: %s", self.info)
        self.llm = LLM(**kwargs)
        self.sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=int(mcfg.get("top_logprobs", 20)))
        # e.g. {enable_thinking: false} for hybrid-thinking models (Qwen3.5), so the first generated
        # token is the answer and not the start of a reasoning block
        self.chat_kwargs = dict(mcfg.get("chat_template_kwargs") or {})

    def score(self, conversations: list[list[dict]]) -> list[dict]:
        extra = {"chat_template_kwargs": self.chat_kwargs} if self.chat_kwargs else {}
        outs = self.llm.chat(conversations, sampling_params=self.sp, use_tqdm=False, **extra)
        res = []
        for o in outs:
            comp = o.outputs[0]
            top: list[tuple[str, float]] = []
            if comp.logprobs:
                for tok_id, lp in comp.logprobs[0].items():
                    top.append((lp.decoded_token if lp.decoded_token is not None else str(tok_id), float(lp.logprob)))
            p, ly, ln = yes_probability(top)
            res.append({"p_yes": p, "lp_yes": ly, "lp_no": ln, "top_token": comp.text})
        return res


class HFBackend:
    uses_urls = False

    def __init__(self, mcfg: dict, seed: int = 0):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        torch.manual_seed(seed)
        self.torch = torch
        gi = gpu_info()
        dtype = resolve_dtype(mcfg, gi) or "auto"
        self.info = {"gpu": gi.get("name"), "dtype": dtype, "backend": "hf"}
        self.processor = AutoProcessor.from_pretrained(mcfg["hf_id"])
        self.model = AutoModelForImageTextToText.from_pretrained(mcfg["hf_id"], torch_dtype=dtype, device_map="auto").eval()
        tok = self.processor.tokenizer
        self.yes_ids = sorted({tok.encode(v, add_special_tokens=False)[0] for v in ("Yes", " Yes", "yes", " yes")})
        self.no_ids = sorted({tok.encode(v, add_special_tokens=False)[0] for v in ("No", " No", "no", " no")})
        self.tok = tok
        self.chat_kwargs = dict(mcfg.get("chat_template_kwargs") or {})

    def score(self, conversations: list[list[dict]]) -> list[dict]:
        torch = self.torch
        res = []
        for conv in conversations:
            inputs = self.processor.apply_chat_template(conv, tokenize=True, add_generation_prompt=True,
                                                        return_dict=True, return_tensors="pt",
                                                        **self.chat_kwargs).to(self.model.device)
            with torch.no_grad():
                logits = self.model(**inputs).logits[0, -1].float()
            lp = torch.log_softmax(logits, -1)
            ly = float(torch.logsumexp(lp[self.yes_ids], 0))
            ln = float(torch.logsumexp(lp[self.no_ids], 0))
            res.append({"p_yes": 1.0 / (1.0 + math.exp(ln - ly)), "lp_yes": ly, "lp_no": ln,
                        "top_token": self.tok.decode([int(lp.argmax())])})
        return res


def make_backend(name: str, mcfg: dict, seed: int = 0):
    return {"vllm": VLLMBackend, "hf": HFBackend}[name](mcfg, seed)


class _ImageCache:
    def __init__(self, size: int = 64):
        self.size, self.items = size, OrderedDict()

    def get(self, path: str) -> Image.Image:
        if path in self.items:
            self.items.move_to_end(path)
            return self.items[path]
        im = Image.open(path).convert("RGB")
        self.items[path] = im
        if len(self.items) > self.size:
            self.items.popitem(last=False)
        return im


def _conversation(backend, text: str, crop: Image.Image, scene: Image.Image | None) -> list[dict]:
    images = [crop] + ([scene] if scene is not None else [])
    if backend.uses_urls:
        return build_messages(text, [to_data_url(im) for im in images])
    content = [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": text}]
    return [{"role": "user", "content": content}]


def prepare_conversation(backend, row: dict, img: Image.Image, text: str, view: str, ccfg: dict, scfg: dict) -> list[dict]:
    """Image preparation for one candidate (crop, outlined scene, JPEG/base64 or PIL) -> chat messages.
    The same function is used for scoring, diagnostics and the timed region of the latency benchmark."""
    box = (row["x1"], row["y1"], row["x2"], row["y2"])
    crop = crop_view(img, box, **ccfg)
    scene = scene_view(img, box, **scfg) if uses_scene(view) else None
    return _conversation(backend, text, crop, scene)


def score_rows(backend, rows: list[dict], image_of: dict, texts: dict, view: str, ccfg: dict, scfg: dict, bs: int,
               cache: "_ImageCache | None" = None) -> pd.DataFrame:
    """Score candidate rows in batches of `bs`; returns cand_id, p_yes, lp_yes, lp_no, top_token in row order.
    `texts` maps class index -> prompt text. No files are written (diagnostics use this)."""
    cache = cache or _ImageCache()
    outs = []
    for batch in chunks(rows, bs):
        convs = [prepare_conversation(backend, r, cache.get(image_of[r["frame_idx"]]), texts[int(r["cls"])], view, ccfg, scfg)
                 for r in batch]
        df = pd.DataFrame(backend.score(convs))
        df.insert(0, "cand_id", [r["cand_id"] for r in batch])
        outs.append(df)
    return pd.concat(outs, ignore_index=True) if outs else pd.DataFrame(columns=["cand_id", "p_yes", "lp_yes", "lp_no", "top_token"])


def split_scores_dir(ds: str, det: str, vlm_name: str, view: str, splits=("pool",)) -> Path:
    """Pool scores live where they always did; development-split scores (det_val) in vlm_scores_det_val/."""
    if "pool" in splits:
        return scores_dir(ds, det, vlm_name, view)
    return work_root() / f"vlm_scores{split_tag(splits)}" / ds / det / vlm_name / view


def _resolve_hash(ds_cfg: dict, vcfg: dict, splits, out: Path) -> dict:
    """Prompt-freezing gate. Pool scoring needs prompts_frozen.json and a matching hash; development splits
    (det_val) are scored with the live configs and record hash 'dev'. A resumed run must keep the hash."""
    if "pool" not in splits:
        return {"hash": "dev", "ds_hash": None, "path": None}
    if allow_unfrozen():
        LOG.warning("RCC_ALLOW_UNFROZEN is set: scoring WITHOUT frozen prompts (not usable for the paper).")
        return {"hash": UNFROZEN, "ds_hash": None, "path": None}
    chk = check_for_scoring(ds_cfg, vcfg)
    marker = out / "parts" / "HASH"
    if marker.exists() and marker.read_text().strip() != chk["hash"]:
        raise FrozenPromptError(f"{out / 'parts'} holds scores made with prompt hash {marker.read_text().strip()[:12]}, "
                                f"not the frozen {chk['hash'][:12]}: delete those parts or restore the frozen prompts.")
    return chk


def score(ds_cfg: dict, det: str, vlm_name: str, view: str, vcfg: dict, backend_name: str | None = None,
          shard: int = 0, num_shards: int = 1, limit: int | None = None, splits=("pool",)) -> Path:
    ds = ds_cfg["name"]
    splits = tuple(splits)
    mcfg = vcfg["models"][vlm_name]
    backend_name = backend_name or mcfg.get("backend", "vllm")
    out = split_scores_dir(ds, det, vlm_name, view, splits)
    frozen = _resolve_hash(ds_cfg, vcfg, splits, out)   # refuses before any GPU work
    cand_path, frame_path, _ = candidate_files(ds, det, splits)
    if not table_exists(cand_path):
        raise FileNotFoundError(f"No candidates at {cand_path}: run `rcc extract --splits {' '.join(splits)}` first.")
    cands = read_table(cand_path)
    frames = read_table(frame_path)
    cands = cands[cands.split.isin(splits)]
    cands = cands[cands.cand_id % num_shards == shard]

    parts = out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    (parts / "HASH").write_text(frozen["hash"])
    done: set[int] = set()
    for p in sorted(parts.glob(f"shard{shard:03d}_*")):
        done.update(read_table(p).cand_id.tolist())
    todo = cands[~cands.cand_id.isin(done)].sort_values(["frame_idx", "cand_id"])
    if limit:
        todo = todo.head(limit)
    LOG.info("Scoring %d candidates (%d already cached) with %s / %s on shard %d/%d (splits %s, prompt hash %s)",
             len(todo), len(done), vlm_name, view, shard, num_shards, "+".join(splits), frozen["hash"][:12])
    if todo.empty:
        return out

    classes = ds_cfg["classes"]
    camera = ds_cfg.get("camera", "surveillance")
    texts = {i: build_text(view, ds_cfg["vlm_prompts"][c], camera) for i, c in enumerate(classes)
             if c in ds_cfg["alert_classes"]}
    image_of = frames.set_index("frame_idx").image.to_dict()
    ccfg, scfg = vcfg.get("crop", {}), vcfg.get("scene", {})
    backend = make_backend(backend_name, mcfg, seed=int(vcfg.get("seed", 0)))
    cache = _ImageCache()
    bs = int(mcfg.get("batch_size", vcfg.get("batch_size", 64)))
    n_parts = len(list(parts.glob(f"shard{shard:03d}_*")))
    t0, n_done, n_missing, n_one_sided = time.time(), 0, 0, 0
    tokens: Counter = Counter()
    rows = todo.to_dict("records")
    for batch in progress(list(chunks(rows, bs)), desc="score"):
        convs = []
        for r in batch:
            convs.append(prepare_conversation(backend, r, cache.get(image_of[r["frame_idx"]]), texts[int(r["cls"])],
                                              view, ccfg, scfg))
        res = backend.score(convs)
        df = pd.DataFrame(res)
        df.insert(0, "cand_id", [r["cand_id"] for r in batch])
        n_missing += int(df.p_yes.isna().sum())
        has_y, has_n = np.isfinite(df.lp_yes.to_numpy(float)), np.isfinite(df.lp_no.to_numpy(float))
        n_one_sided += int((has_y ^ has_n).sum())
        tokens.update(df.top_token.astype(str).tolist())
        write_table(df, parts / f"shard{shard:03d}_{n_parts:06d}.parquet")
        n_parts += 1
        n_done += len(batch)
    secs = time.time() - t0
    save_json({"dataset": ds, "detector": det, "vlm": vlm_name, "hf_id": mcfg["hf_id"], "view": view,
               "backend": backend_name, "shard": shard, "num_shards": num_shards, "scored": n_done,
               "splits": list(splits), "seconds": secs, "candidates_per_second": n_done / max(secs, 1e-9),
               "missing_yes_no": n_missing, "no_answer_share": n_missing / max(1, n_done),
               "one_sided_share": n_one_sided / max(1, n_done),
               "first_token_top10": tokens.most_common(10), "prompts": texts,
               "prompts_hash": frozen["hash"], "prompts_ds_hash": frozen["ds_hash"],
               "frozen_file": frozen["path"], "batch_size": bs, "backend_info": getattr(backend, "info", {})},
              out / f"meta_shard{shard:03d}.json")
    LOG.info("Scored %d candidates in %.0f s (%.1f/s); %d (%.2f%%) without Yes/No in the top tokens",
             n_done, secs, n_done / max(secs, 1e-9), n_missing, 100 * n_missing / max(1, n_done))
    return out


def merge(ds: str, det: str, vlm_name: str, view: str, splits=("pool",)) -> Path:
    splits = tuple(splits)
    out = split_scores_dir(ds, det, vlm_name, view, splits)
    files = sorted((out / "parts").glob("shard*"))
    if not files:
        raise FileNotFoundError(f"No score parts in {out / 'parts'}")
    metas = [load_json(p) for p in sorted(out.glob("meta_shard*.json"))]
    hashes = {m.get("prompts_hash") for m in metas}
    marker = out / "parts" / "HASH"
    if marker.exists():
        hashes.add(marker.read_text().strip())
    if len(hashes) > 1:
        raise FrozenPromptError(f"Score parts in {out} were made with different prompt hashes {sorted(map(str, hashes))}.")
    score_hash = next(iter(hashes)) if hashes else None
    df = pd.concat([read_table(f) for f in files], ignore_index=True).drop_duplicates("cand_id", keep="last")
    cand_path, _, _ = candidate_files(ds, det, splits)
    cands = read_table(cand_path)
    need = set(cands[cands.split.isin(splits)].cand_id.tolist())
    missing = need - set(df.cand_id.tolist())
    if missing:
        LOG.warning("%d candidates have no VLM score yet (run the remaining shards).", len(missing))
    df["no_answer"] = df.p_yes.isna()
    df["p_yes"] = df.p_yes.fillna(0.5)
    has_y, has_n = np.isfinite(df.lp_yes.to_numpy(float)), np.isfinite(df.lp_no.to_numpy(float))
    tokens = Counter(df.top_token.astype(str).tolist()) if "top_token" in df else Counter()
    path = write_table(df.sort_values("cand_id"), out / "scores.parquet")
    save_json({"dataset": ds, "detector": det, "vlm": vlm_name, "view": view, "splits": list(splits),
               "n_scored": int(len(df)), "n_missing_scores": len(missing),
               "no_answer_share": float(df.no_answer.mean()), "one_sided_share": float((has_y ^ has_n).mean()),
               "first_token_top10": tokens.most_common(10), "prompts_hash": score_hash,
               "backend_info": (metas[0].get("backend_info") if metas else None),
               "hf_id": (metas[0].get("hf_id") if metas else None)}, out / "scores_meta.json")
    LOG.info("Merged %d scores -> %s (%.2f%% without a Yes/No answer)", len(df), path, 100 * df.no_answer.mean())
    return path


def load_scores(ds: str, det: str, vlm_name: str, view: str, splits=("pool",), check: bool = True) -> pd.DataFrame:
    """Merged scores. With `check`, refuses scores whose prompt hash differs from prompts_frozen.json."""
    p = split_scores_dir(ds, det, vlm_name, view, splits) / "scores.parquet"
    if not table_exists(p):
        raise FileNotFoundError(f"Run `rcc score-merge` first: {p}")
    if check and "pool" in splits and not allow_unfrozen():
        meta_path = p.parent / "scores_meta.json"
        score_hash = load_json(meta_path).get("prompts_hash") if meta_path.exists() else None
        check_scores_hash(score_hash)
    return read_table(p)
