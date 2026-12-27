"""End-to-end alert latency of the cascade (detector + queue + VLM).

`rcc bench` measures, on the same random pool frames, the detector time per frame (batch 1, preloaded image,
deployed backend) and the VLM time per frame (all candidates inside the verification band in one call, image
preparation included). `rcc bench-e2e` joins the two and runs a two-stage FIFO queue (detector, then VLM) at
several frame arrival rates:

    direct path    frames with a candidate at or above tau_hi: the alert is raised when the detector finishes
    verified path  frames with candidates inside the band: the alert is confirmed (or dropped) when the VLM
                   finishes; this is the cascade's alert latency
    waits          time spent queueing for the detector and for the VLM

Measured per-frame times are resampled with replacement to `n_sim` frames, so the queue sees a realistic
mixture of frames with and without band candidates. The model is a single detector worker and a single VLM
worker (one GPU), Poisson arrivals; a rate above the VLM capacity is reported as unstable.
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np

from ..utils import LOG, load_json, save_json, vlm_config, work_root


def _q(x, q):
    return float(np.percentile(x, q)) if len(x) else None


def latency_stats(x) -> dict:
    x = np.asarray(x, float)
    if len(x) == 0:
        return {"n": 0}
    return {"n": int(len(x)), "mean_ms": float(x.mean()), "p50_ms": _q(x, 50), "p95_ms": _q(x, 95),
            "p99_ms": _q(x, 99), "max_ms": float(x.max())}


def simulate_alert_latency(det_ms, vlm_ms, n_band, n_direct, rate_fps: float, n_sim: int = 2000, seed: int = 0,
                           arrivals: str = "poisson") -> dict:
    """Two-stage FIFO queue. vlm_ms[i] is used only when n_band[i] > 0."""
    det_ms, vlm_ms = np.asarray(det_ms, float), np.asarray(vlm_ms, float)
    n_band, n_direct = np.asarray(n_band, int), np.asarray(n_direct, int)
    rng = np.random.default_rng([seed, 303])
    pick = rng.integers(0, len(det_ms), size=n_sim)
    gap = 1000.0 / rate_fps
    gaps = rng.exponential(gap, size=n_sim) if arrivals == "poisson" else np.full(n_sim, gap)
    arr = np.cumsum(gaps)
    det_free = vlm_free = 0.0
    direct, verified, wait_det, wait_vlm = [], [], [], []
    det_busy = vlm_busy = 0.0
    for a, i in zip(arr, pick):
        start = max(a, det_free)
        done = start + det_ms[i]
        det_free = done
        det_busy += det_ms[i]
        wait_det.append(start - a)
        if n_direct[i] > 0:
            direct.append(done - a)
        if n_band[i] > 0:
            vstart = max(done, vlm_free)
            vdone = vstart + vlm_ms[i]
            vlm_free = vdone
            vlm_busy += vlm_ms[i]
            wait_vlm.append(vstart - done)
            verified.append(vdone - a)
    # offered load over the arrival period (busy time / time during which frames arrived). Dividing by the time
    # until the queue has drained would hide an overload (a backlogged server is busy until the end, so the ratio
    # tends to 1 from below).
    span = max(float(arr[-1]), 1e-9) if n_sim else 1.0
    rho_vlm = vlm_busy / span
    return {"rate_fps": rate_fps, "arrivals": arrivals, "n_frames": int(n_sim),
            "share_frames_with_band": float((n_band[pick] > 0).mean()), "share_frames_with_direct": float((n_direct[pick] > 0).mean()),
            "direct_alert": latency_stats(direct), "verified_alert": latency_stats(verified),
            "detector_wait": latency_stats(wait_det), "vlm_wait": latency_stats(wait_vlm),
            "detector_utilisation": float(det_busy / span), "vlm_utilisation": float(rho_vlm),   # offered load; above 1 = overloaded
            "stable": bool(rho_vlm < 1.0 and det_busy / span < 1.0)}


def bench_e2e(ds: str, det: str, vlm: str, view: str, rates=None, n_sim: int = 2000, seed: int = 0,
              root: Path | None = None) -> dict:
    root = Path(root) if root else work_root()
    cfg = vlm_config().get("bench", {})
    rates = rates or cfg.get("arrival_rates_fps", [1, 2, 5])
    dj = root / "bench" / ds / f"{det}__none__{view}.json"
    if not dj.exists():
        alt = sorted(glob.glob(str(root / "bench" / ds / f"{det}__*__{view}.json")))
        alt = [a for a in alt if "detector" in load_json(a)]
        if not alt:
            raise FileNotFoundError(f"No detector benchmark for {ds}/{det} under {root / 'bench' / ds}: run `rcc bench` first.")
        dj = Path(alt[0])
    dres = load_json(dj)["detector"]
    vj = None
    for f in sorted(glob.glob(str(root / "bench" / "*" / f"{det}__{vlm}__{view}.json"))):
        if ds in (load_json(f).get("vlm", {}).get("e2e_frames") or {}):
            vj = f
            break
    if vj is None:
        raise FileNotFoundError(f"No VLM benchmark with end-to-end frames for {ds}/{det}/{vlm}: run `rcc bench --vlm {vlm}` first.")
    vres = load_json(vj)["vlm"]["e2e_frames"][ds]
    d = dict(zip(dres["e2e_frames"]["frame_idx"], dres["e2e_frames"]["det_ms"]))
    rows = [(f, d.get(f), v, nb, nd) for f, v, nb, nd in zip(vres["frame_idx"], vres["vlm_ms"], vres["n_band"], vres["n_direct"])]
    rows = [r for r in rows if r[1] is not None and (r[3] == 0 or r[2] is not None)]   # drop warm-up frames
    if not rows:
        raise SystemExit("No frames with both detector and VLM timings (are both benchmarks from the same seed and n_frames_e2e?).")
    det_ms = [r[1] for r in rows]
    vlm_ms = [r[2] or 0.0 for r in rows]
    n_band = [r[3] for r in rows]
    n_direct = [r[4] for r in rows]
    out = {"dataset": ds, "detector": det, "vlm": vlm, "view": view, "frames_measured": len(rows),
           "detector_backend": dres.get("backend"), "band": vres.get("band"),
           "detector_ms_batch1": latency_stats(det_ms), "vlm_ms_per_band_frame": latency_stats([v for v, nb in zip(vlm_ms, n_band) if nb > 0]),
           "mean_band_candidates_per_band_frame": float(np.mean([nb for nb in n_band if nb > 0])) if any(nb > 0 for nb in n_band) else 0.0,
           "queue": [simulate_alert_latency(det_ms, vlm_ms, n_band, n_direct, r, n_sim, seed) for r in rates]}
    path = root / "bench" / ds / f"e2e__{det}__{vlm}__{view}.json"
    save_json(out, path)
    LOG.info("End-to-end alert latency -> %s", path)
    return out
