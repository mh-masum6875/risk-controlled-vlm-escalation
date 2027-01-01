"""Per-crop latency of the cheap verifiers on the same top-1 D-Fire crops (GPU), preparation included.
usage: python time_cheap_verifiers.py <cands.csv> <siglip_dir> <yolo_weights> <out.json> <stage: siglip|yolo>"""
import sys, time, json, os
import numpy as np, pandas as pd, torch
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sup_verifier import crop_view
cands, sig, yw, out, stage = sys.argv[1:6]
c = pd.read_csv(cands).sample(400, random_state=0).reset_index(drop=True)
imgs = {p: Image.open(p).convert("RGB") for p in c.image.unique()}      # preloaded frames, decoding not timed
boxes = [(r.x1, r.y1, r.x2, r.y2) for r in c.itertuples()]
paths = c.image.tolist(); dev = "cuda"
def sync(): torch.cuda.synchronize()
res = {"gpu": torch.cuda.get_device_name(0), "n": len(c)}
if stage == "siglip":
    from transformers import AutoProcessor, AutoModel
    proc = AutoProcessor.from_pretrained(sig); model = AutoModel.from_pretrained(sig).to(dev).eval()
    with torch.no_grad():
        T = model.get_text_features(**proc(text=["a photo of fire", "a photo of smoke", "a photo of an ordinary scene"], padding="max_length", return_tensors="pt").to(dev))
        T = T / T.norm(dim=-1, keepdim=True)
    def run(ix):
        ims = [crop_view(imgs[paths[i]], boxes[i]) for i in ix]
        with torch.no_grad():
            V = model.get_image_features(**proc(images=ims, return_tensors="pt").to(dev)); V = V / V.norm(dim=-1, keepdim=True)
            p = torch.softmax(V @ T.T * model.logit_scale.exp(), -1)
        sync(); return p
else:
    from ultralytics import YOLO
    m = YOLO(yw)
    def run(ix):
        ims = [np.array(crop_view(imgs[paths[i]], boxes[i]).resize((224, 224)))[:, :, ::-1].copy() for i in ix]
        e = m.embed(ims, imgsz=224, verbose=False, batch=len(ims)); sync(); return e
for i in range(20): run([i])
t = []
for i in range(len(c)):
    s = time.perf_counter(); run([i]); t.append(1000 * (time.perf_counter() - s))
res["batch1_mean_ms"] = float(np.mean(t)); res["batch1_p50_ms"] = float(np.median(t)); res["batch1_p95_ms"] = float(np.percentile(t, 95))
run(list(range(16))); tb = []
for i in range(0, len(c) - 15, 16):
    s = time.perf_counter(); run(list(range(i, i + 16))); tb.append(1000 * (time.perf_counter() - s) / 16)
res["batch16_ms_per_crop"] = float(np.mean(tb))
print(stage, json.dumps(res)); json.dump(res, open(out, "w"), indent=1)
