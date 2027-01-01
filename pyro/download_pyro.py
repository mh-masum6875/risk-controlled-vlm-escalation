"""Download Pyro-SDIS (pyronear/pyro-sdis on Hugging Face) and write YOLO images, labels and metadata.csv.

Usage: python download_pyro.py <out_dir> [revision]
Files are named <partner-camera>__<image stem> so that frames of one camera can be grouped.
"""
import csv, hashlib, io, json, re, sys
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, snapshot_download
from PIL import Image

REPO = "pyronear/pyro-sdis"
out = Path(sys.argv[1])
rev = sys.argv[2] if len(sys.argv) > 2 else "main"
hf = out / "hf"
info = HfApi().dataset_info(REPO, revision=rev)
snapshot_download(REPO, repo_type="dataset", local_dir=str(hf), revision=info.sha,
                  allow_patterns=["*.parquet", "*.yaml", "*.md"])
files = sorted(hf.rglob("*.parquet"))
print("revision", rev, info.sha, "parquet files", len(files), flush=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", str(s).lower()).strip("-") or "unknown"


rows, seen = [], set()
for f in files:
    pf = pq.ParquetFile(f)
    cols = pf.schema_arrow.names
    print(f.relative_to(hf), pf.metadata.num_rows, cols, flush=True)
    fsplit = "val" if re.search(r"(^|[/_-])(val|valid|validation)", str(f.relative_to(hf))) else "train"
    for batch in pf.iter_batches(batch_size=128):
        for r in batch.to_pylist():
            split = str(r.get("split") or fsplit)
            stem = Path(str(r["image_name"])).stem
            name = f"{slug(str(r.get('partner', '')) + '-' + str(r.get('camera', '')))}__{stem}"
            if name in seen:
                raise SystemExit(f"duplicate name {name}")
            seen.add(name)
            data = r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"]
            im = Image.open(io.BytesIO(data))
            ext = {"JPEG": ".jpg", "PNG": ".png"}.get(im.format, ".jpg")
            (out / "images" / split).mkdir(parents=True, exist_ok=True)
            (out / "labels" / split).mkdir(parents=True, exist_ok=True)
            (out / "images" / split / (name + ext)).write_bytes(data)
            ann = (r.get("annotations") or "").strip()
            (out / "labels" / split / (name + ".txt")).write_text(ann + ("\n" if ann else ""))
            rows.append({"name": name, "file": f"images/{split}/{name}{ext}", "split": split,
                         "partner": r.get("partner"), "camera": r.get("camera"), "date": r.get("date"),
                         "image_name": r["image_name"], "width": im.size[0], "height": im.size[1],
                         "n_boxes": len(ann.splitlines()) if ann else 0})
with open(out / "metadata.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
summary = {"repo": REPO, "revision": rev, "sha": info.sha, "images": len(rows),
           "by_split": {s: sum(r["split"] == s for r in rows) for s in sorted({r["split"] for r in rows})},
           "without_smoke": sum(r["n_boxes"] == 0 for r in rows),
           "boxes": sum(r["n_boxes"] for r in rows),
           "cameras": len({(r["partner"], r["camera"]) for r in rows}),
           "partners": len({r["partner"] for r in rows}),
           "parquet_sha256": {str(f.relative_to(hf)): sha256(f) for f in files}}
(out / "download_summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps({k: v for k, v in summary.items() if k != "parquet_sha256"}), flush=True)
