"""`rcc qualitative`: a grid of crops for the paper's qualitative figure.

Uses the λ that `ours_bonf` picked most often at the figure's (α, β, n_cal) and shows
    rejected   false candidates in the band that the VLM correctly rejected
    caught     true candidates in the band that the VLM accepted
    failures   false alerts that got through, and true objects that were dropped

Besides fig_qualitative.{png,pdf} it writes, next to them,
    fig_qualitative.json            selected setting, number of candidates in each of the four rows and the number of
                                    failure groups (numbers.json qualitative.*)
    fig_qualitative_failures.csv    the failure candidates shown in the figure (rows 3 and 4) with an empty column
                                    `group`. Sort them by hand by filling `group`; the number of distinct labels is
                                    then `failure_groups` in fig_qualitative.json and in numbers.json. The file is
                                    never overwritten once any `group` cell is filled.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from ..utils import LOG, candidates_dir, read_table, results_dir  # noqa: E402
from ..vlm.score import load_scores  # noqa: E402
from ..vlm.views import crop_view  # noqa: E402


def qualitative(ds: str, det: str, vlm: str, view: str, alpha: float, beta: float | None, n_cal: int,
                per_row: int = 6, seed: int = 0, tag: str | None = None) -> Path:
    res = read_table(results_dir(ds, det, vlm, view, tag) / "splits.parquet")
    if "delta" in res.columns:  # the delta sweep writes several; use the loosest
        res = res[np.isclose(res.delta.astype(float), res.delta.astype(float).max())]
    r = res[(res.method == "ours_bonf") & np.isclose(res.alpha, alpha) & ~res.infeasible.astype(bool)]
    r = r[r.beta.isna()] if beta is None else r[np.isclose(r.beta.astype(float), beta)]
    have = sorted(int(x) for x in r.n_cal_target.unique())
    if not have:
        raise ValueError(f"No feasible ours_bonf split at alpha={alpha}, beta={beta} for any calibration size.")
    if n_cal not in have:  # small pool or infeasible at n_cal: use the closest size below it
        below = [x for x in have if x <= n_cal]
        LOG.warning("No feasible ours_bonf split at n_cal=%d; using n_cal=%d.", n_cal, below[-1] if below else have[-1])
        n_cal = below[-1] if below else have[-1]
    r = r[r.n_cal_target == n_cal]
    lam = r.groupby(["tau_lo", "tau_hi", "tau_v"], dropna=False).size().idxmax()
    lo, hi, tv = lam
    LOG.info("Most frequent λ: τ_lo=%s τ_hi=%s τ_v=%s", lo, hi, tv)
    cands = read_table(candidates_dir(ds, det) / "candidates.parquet")
    frames = read_table(candidates_dir(ds, det) / "frames.parquet").set_index("frame_idx")
    cands = cands[cands.split == "pool"].merge(load_scores(ds, det, vlm, view)[["cand_id", "p_yes"]], on="cand_id")
    band = (cands.score >= lo) & (cands.score < hi)
    alert = (cands.score >= hi) | (band & (cands.p_yes >= tv))
    rows = {
        "VLM rejected a false alarm": cands[band & ~cands.is_true & (cands.p_yes < tv)],
        "VLM confirmed a true alert": cands[band & cands.is_true & (cands.p_yes >= tv)],
        "False alert that got through": cands[alert & ~cands.is_true],
        "True object dropped": cands[~alert & cands.is_true],
    }
    rng = np.random.default_rng(seed)
    shown_failures = []
    fig, axes = plt.subplots(len(rows), per_row, figsize=(per_row * 1.6, len(rows) * 1.9))
    for i, (title, sub) in enumerate(rows.items()):
        pick = sub.iloc[rng.permutation(len(sub))[:per_row]] if len(sub) else sub
        for j in range(per_row):
            ax = axes[i][j]
            ax.axis("off")
            if j < len(pick):
                c = pick.iloc[j]
                img = Image.open(frames.loc[c.frame_idx, "image"]).convert("RGB")
                ax.imshow(crop_view(img, (c.x1, c.y1, c.x2, c.y2), max_side=256))
                ax.set_title(f"s={c.score:.2f}  p={c.p_yes:.2f}", fontsize=7)
                if title in ("False alert that got through", "True object dropped"):
                    shown_failures.append({"row": title, "cand_id": c.cand_id, "frame_idx": int(c.frame_idx),
                                           "score": float(c.score), "p_yes": float(c.p_yes), "group": ""})
        axes[i][0].text(-0.08, 0.5, title, transform=axes[i][0].transAxes, ha="right", va="center", fontsize=8)
    out = results_dir(ds, det, vlm, view, tag) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "fig_qualitative.png"
    fig.savefig(path, dpi=250, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    write_failure_files(out, ds, (lo, hi, tv), {k: len(v) for k, v in rows.items()}, shown_failures)
    return path


def failure_groups(csv_path: Path) -> int | None:
    """Distinct non-empty labels in the `group` column of the hand-sorted failure file; None if nothing is labelled."""
    import pandas as pd
    if not csv_path.exists():
        return None
    g = pd.read_csv(csv_path, dtype=str).get("group")
    labels = {x.strip() for x in g.dropna()} if g is not None else set()
    labels.discard("")
    return len(labels) if labels else None


def write_failure_files(out: Path, ds: str, lam, sizes: dict, shown: list[dict]) -> None:
    """fig_qualitative.json and fig_qualitative_failures.csv (labels already entered are kept)."""
    import pandas as pd
    csv_path = out / "fig_qualitative_failures.csv"
    already = failure_groups(csv_path)
    if already is None and shown:
        pd.DataFrame(shown).to_csv(csv_path, index=False)
    lo, hi, tv = lam
    info = {"dataset": ds, "tau_lo": None if pd.isna(lo) else float(lo), "tau_hi": None if pd.isna(hi) else float(hi),
            "tau_v": None if pd.isna(tv) else float(tv),
            "n_rejected": sizes["VLM rejected a false alarm"], "n_confirmed": sizes["VLM confirmed a true alert"],
            "n_false_alerts": sizes["False alert that got through"], "n_dropped": sizes["True object dropped"],
            "failure_groups": failure_groups(csv_path)}
    (out / "fig_qualitative.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
