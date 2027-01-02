"""Set each frame's coarse group to its camera joined with its fine near-duplicate clusters (pHash <= 4 bits).
The 10-bit pHash groups chain different hilltop cameras together, so they are kept only as coarse_group_phash.
usage: python merge_camera.py <dataset>"""
import json, shutil, sys
from collections import Counter

from rccascade.data.manifest import read_manifest, write_manifest
from rccascade.utils import dataset_dir

ds = sys.argv[1]
path = dataset_dir(ds) / "manifest.jsonl"
if not (path.parent / "manifest.jsonl.phash").exists():
    shutil.copy2(path, path.parent / "manifest.jsonl.phash")
frames = read_manifest(path.parent / "manifest.jsonl.phash")
parent = {}


def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[max(ra, rb)] = min(ra, rb)


cams = Counter()
for f in frames:
    find("d:%d" % f["dup_cluster"])
    if f.get("has_video_key"):
        union("d:%d" % f["dup_cluster"], "v:" + f["video_key"])
        cams[f["video_key"]] += 1
roots = sorted({find("d:%d" % f["dup_cluster"]) for f in frames})
label = {r: f"m{i}" for i, r in enumerate(roots)}
for f in frames:
    f["coarse_group_phash"] = f["coarse_group"]
    f["coarse_group"] = label[find("d:%d" % f["dup_cluster"])]
write_manifest(frames, path)
univ = [f for f in frames if f["split"] in ("train", "pool", "pool_leak", "pool_dup")]
size = Counter(f["coarse_group"] for f in univ)
stats = {"frames": len(frames), "universe": len(univ), "cameras": len(cams),
         "phash_coarse_groups": len({f["coarse_group_phash"] for f in frames}),
         "merged_groups": len(size), "largest_group_share": max(size.values()) / len(univ),
         "largest_groups": size.most_common(5), "det_val": sum(f["split"] == "det_val" for f in frames),
         "frames_without_camera": sum(not f.get("has_video_key") for f in frames)}
(path.parent / "camera_groups.json").write_text(json.dumps(stats, indent=1))
print(json.dumps(stats))
