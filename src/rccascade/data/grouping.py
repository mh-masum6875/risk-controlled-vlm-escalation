"""Group frames so near-duplicates and frames of one video never split across calibration and test.

* Perceptual hash (DCT pHash, same algorithm as the `imagehash` package) finds near-duplicate frames.
* An optional per-source regex maps file names to a video key (`grouping.regex`) and a scene key
  (`grouping.scene_regex`).
* A coarse pHash group (Hamming <= `coarse_hamming`, default 10) is stored
  next to the fine near-duplicate cluster (<= `max_hamming`, default 4). Clusters that hold more than
  `cluster_guard_fraction` (1%) of the pool are re-split at Hamming distance <= `cluster_guard_split` (2).
"""
from __future__ import annotations

import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from ..utils import LOG, progress


def phash(path: str | Path, hash_size: int = 8, highfreq_factor: int = 4) -> int:
    """64-bit perceptual hash of an image (pHash)."""
    from scipy.fft import dct

    n = hash_size * highfreq_factor
    with Image.open(path) as im:
        arr = np.asarray(im.convert("L").resize((n, n), Image.LANCZOS), dtype=np.float64)
    coeffs = dct(dct(arr, axis=0, norm=None), axis=1, norm=None)
    low = coeffs[:hash_size, :hash_size]
    bits = (low > np.median(low)).ravel()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def _safe_phash(path: str) -> int:
    try:
        return phash(path)
    except Exception as e:  # unreadable image: give it a unique, far-away hash
        LOG.warning("pHash failed for %s: %s", path, e)
        return -1


def compute_hashes(paths: list[str], workers: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Returns (hashes as uint64, mask of images that could not be read)."""
    if workers <= 1:
        vals = [_safe_phash(p) for p in progress(paths, len(paths), "pHash")]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            vals = list(progress(ex.map(_safe_phash, paths, chunksize=64), len(paths), "pHash"))
    return np.array([v if v >= 0 else 0 for v in vals], dtype=np.uint64), np.array([v < 0 for v in vals])


def popcount64(x: np.ndarray) -> np.ndarray:
    x = np.ascontiguousarray(x, dtype=np.uint64)
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x).astype(np.int64)
    return np.unpackbits(x.view(np.uint8)).reshape(-1, 64).sum(1)


class UnionFind:
    def __init__(self, n: int):
        self.parent = np.arange(n)

    def find(self, i: int) -> int:
        p = self.parent
        root = i
        while p[root] != root:
            root = p[root]
        while p[i] != root:
            p[i], i = root, p[i]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)

    def labels(self) -> np.ndarray:
        return np.array([self.find(i) for i in range(len(self.parent))])


def near_duplicate_clusters(hashes: np.ndarray, max_dist: int, invalid: np.ndarray | None = None) -> np.ndarray:
    """Cluster ids such that hashes within Hamming distance `max_dist` share a cluster (transitively).

    Multi-index hashing: split the 64 bits into max_dist+1 chunks; by the pigeonhole principle two
    hashes within distance max_dist agree exactly on at least one chunk.
    """
    n = len(hashes)
    uf = UnionFind(n)
    if n == 0 or max_dist < 0:
        return uf.labels()
    invalid = np.zeros(n, bool) if invalid is None else invalid
    n_chunks = max_dist + 1
    edges = np.linspace(0, 64, n_chunks + 1).astype(int)
    h = hashes.astype(np.uint64)
    for c in range(n_chunks):
        lo, hi = edges[c], edges[c + 1]
        mask = np.uint64((1 << (hi - lo)) - 1)
        keys = (h >> np.uint64(lo)) & mask
        order = np.argsort(keys, kind="stable")
        sk = keys[order]
        starts = np.flatnonzero(np.r_[True, sk[1:] != sk[:-1]])
        ends = np.r_[starts[1:], len(sk)]
        for s, e in zip(starts, ends):
            if e - s < 2:
                continue
            idx = order[s:e]
            idx = idx[~invalid[idx]]
            for k in range(len(idx) - 1):
                d = popcount64(h[idx[k + 1:]] ^ h[idx[k]])
                for j in idx[k + 1:][d <= max_dist]:
                    uf.union(int(idx[k]), int(j))
    return uf.labels()


def regex_key(stem: str, pattern: str) -> str | None:
    m = re.match(pattern, stem)
    if not m:
        return None
    return m.groupdict().get("g") or m.group(1)


def hex_hash(h: int) -> str:
    return f"{int(h):016x}"


def cluster_size_stats(labels: np.ndarray, mask: np.ndarray) -> dict:
    """Size statistics of clusters counted over the frames selected by `mask`."""
    if not mask.any():
        return {"n_clusters": 0, "max": 0, "p99": 0.0}
    _, counts = np.unique(labels[mask], return_counts=True)
    return {"n_clusters": int(len(counts)), "max": int(counts.max()), "p99": float(np.percentile(counts, 99))}


def split_oversized_clusters(hashes: np.ndarray, invalid: np.ndarray, labels: np.ndarray, pool_mask: np.ndarray,
                             fraction: float = 0.01, min_size: int = 5, split_dist: int = 2) -> tuple[np.ndarray, dict]:
    """Re-cluster every cluster with more than max(min_size, fraction * pool size) pool members at a
    smaller Hamming distance (one pass). Cluster sizes are counted over pool frames; all members
    (also non-pool ones) are re-clustered. Returns new labels and statistics."""
    labels = labels.copy()
    n_pool = int(pool_mask.sum())
    threshold = max(float(min_size), fraction * n_pool)
    before = cluster_size_stats(labels, pool_mask)
    uniq, counts = np.unique(labels[pool_mask], return_counts=True)
    big = uniq[counts > threshold]
    next_label = int(labels.max()) + 1 if len(labels) else 0
    for lab in big:
        idx = np.flatnonzero(labels == lab)
        sub = near_duplicate_clusters(hashes[idx], split_dist, invalid[idx])
        for s in np.unique(sub):
            labels[idx[sub == s]] = next_label
            next_label += 1
    after = cluster_size_stats(labels, pool_mask)
    return labels, {"threshold": threshold, "n_split": int(len(big)), "before": before, "after": after}


def min_hamming_to(hashes: np.ndarray, query: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """For each query index, minimum Hamming distance to any index in `ref` (64 if `ref` is empty)."""
    out = np.full(len(query), 64, dtype=np.int64)
    if len(ref) == 0:
        return out
    rh = hashes[ref]
    for k, q in enumerate(query):
        out[k] = int(popcount64(rh ^ hashes[q]).min())
    return out


def _regex_keys(frames: list[dict], patterns: dict, max_frac: float, what: str) -> tuple[list, dict]:
    """Per-frame key (or None) from per-source regexes; a pattern that puts more than `max_frac` of a
    source's frames in one key is ignored. Returns keys and per-source info."""
    keys_out: list = [None] * len(frames)
    info: dict = {}
    for source, pattern in (patterns or {}).items():
        idx = [i for i, fr in enumerate(frames) if fr["source"] == source]
        keys: dict[str, list[int]] = {}
        for i in idx:
            k = regex_key(Path(frames[i]["image"]).stem, pattern)
            if k is not None:
                keys.setdefault(k, []).append(i)
        biggest = max((len(v) for v in keys.values()), default=0)
        ignored = bool(idx) and biggest > max_frac * len(idx)
        info[source] = {"frames": len(idx), "matched": sum(len(v) for v in keys.values()),
                        "keys": len(keys), "largest_key": biggest, "ignored": ignored}
        if ignored:
            LOG.warning("%s grouping for %s puts %d of %d frames in one key; ignoring it. "
                        "Check the grouping config.", what, source, biggest, len(idx))
            continue
        for k, members in keys.items():
            for i in members:
                keys_out[i] = f"{source}:{k}"
        LOG.info("%s grouping %s: %d keys over %d frames", what, source, len(keys), len(idx))
    return keys_out, info


def assign_groups(frames: list[dict], cfg: dict, workers: int = 8) -> dict:
    """Fill grouping fields for every frame in place and return statistics.

    Fields: phash (hex, or None), dup_cluster (fine, int), coarse_group (str), video_key, scene_key (str, never
    empty: unmatched frames get a singleton key "frame:<frame_id>"), has_video_key, has_scene_key, group
    (union of fine clusters and video keys; what v0 used). The pool for the cluster-size guard is every
    frame whose `split` is "pool" at call time.
    """
    gcfg = cfg.get("grouping", {}) or {}
    n = len(frames)
    pool_mask = np.array([fr.get("split") == "pool" for fr in frames], dtype=bool)
    stats: dict = {}
    if gcfg.get("phash", True) and n:
        hashes, invalid = compute_hashes([fr["image"] for fr in frames], workers=workers)
        frac = float(gcfg.get("cluster_guard_fraction", 0.01))
        mins = int(gcfg.get("cluster_guard_min_size", 5))
        sdist = int(gcfg.get("cluster_guard_split", 2))
        fine = near_duplicate_clusters(hashes, int(gcfg.get("max_hamming", 4)), invalid)
        fine, stats["fine"] = split_oversized_clusters(hashes, invalid, fine, pool_mask, frac, mins, sdist)
        coarse = near_duplicate_clusters(hashes, int(gcfg.get("coarse_hamming", 10)), invalid)
        coarse, stats["coarse"] = split_oversized_clusters(hashes, invalid, coarse, pool_mask, frac, mins, sdist)
        stats["fine"]["hamming"] = int(gcfg.get("max_hamming", 4))
        stats["coarse"]["hamming"] = int(gcfg.get("coarse_hamming", 10))
        hex_hashes = [hex_hash(h) if not bad else None for h, bad in zip(hashes, invalid)]
    else:
        hashes = np.zeros(n, dtype=np.uint64)
        fine, coarse, hex_hashes = np.arange(n), np.arange(n), [None] * n
    for fr, d, c, hx in zip(frames, fine, coarse, hex_hashes):
        fr["dup_cluster"], fr["coarse_group"], fr["phash"] = int(d), f"c{int(c)}", hx

    max_frac = float(gcfg.get("max_group_fraction", 0.2))
    vkeys, vinfo = _regex_keys(frames, gcfg.get("regex", {}), max_frac, "Video")
    skeys, sinfo = _regex_keys(frames, gcfg.get("scene_regex", {}), max_frac, "Scene")
    for fr, v, s in zip(frames, vkeys, skeys):
        single = f"frame:{fr['frame_id']}"
        fr["has_video_key"] = v is not None
        fr["video_key"] = v if v is not None else single
        fr["has_scene_key"] = s is not None or v is not None
        fr["scene_key"] = s if s is not None else fr["video_key"]
    stats["video_keys"], stats["scene_keys"] = vinfo, sinfo

    uf = UnionFind(n)
    first_of: dict = {}
    for i, d in enumerate(fine):  # union by fine cluster
        if d in first_of:
            uf.union(first_of[d], i)
        else:
            first_of[d] = i
    first_v: dict = {}
    for i, fr in enumerate(frames):
        if fr["has_video_key"]:
            if fr["video_key"] in first_v:
                uf.union(first_v[fr["video_key"]], i)
            else:
                first_v[fr["video_key"]] = i
    labels = uf.labels()
    for fr, g in zip(frames, labels):
        fr["group"] = f"g{int(g)}"
    LOG.info("Grouping: %d frames, %d fine clusters, %d coarse groups, %d groups", n,
             len(set(fine.tolist())), len(set(coarse.tolist())), len(set(labels.tolist())))
    stats["hashes"] = hashes
    return stats
