"""Merge the held-out folds of a cross-fitted dataset into one pool dataset <ds>_cvall.

Candidates, frames and VLM scores of every fold are concatenated with offset ids so that
evaluation sees one large pool of out-of-fold detections.
"""
import argparse, shutil
from pathlib import Path
import pandas as pd
from rccascade.utils import work_root, candidates_dir, scores_dir, read_table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--detector', default='yolo26s')
    ap.add_argument('--vlm', default='qwen3vl-4b')
    ap.add_argument('--view', default='crop')
    ap.add_argument('--folds', type=int, default=5)
    a = ap.parse_args()
    out_ds = a.dataset + '_cvall'
    cands, frames, scores = [], [], []
    c_off = f_off = 0
    for i in range(a.folds):
        ds = f'{a.dataset}_cv{i}'
        c = read_table(candidates_dir(ds, a.detector) / 'candidates.parquet').copy()
        f = read_table(candidates_dir(ds, a.detector) / 'frames.parquet').copy()
        s = read_table(scores_dir(ds, a.detector, a.vlm, a.view) / 'scores.parquet').copy()
        c['fold'] = i
        f['fold'] = i
        s = s[s.cand_id.isin(c.cand_id)]
        c['cand_id'] += c_off
        c['frame_idx'] += f_off
        s['cand_id'] += c_off
        f['frame_idx'] += f_off
        c_off = int(c.cand_id.max()) + 1
        f_off = int(f.frame_idx.max()) + 1
        cands.append(c); frames.append(f); scores.append(s)
        print(ds, len(c), len(f), len(s), flush=True)
    cd = candidates_dir(out_ds, a.detector); cd.mkdir(parents=True, exist_ok=True)
    sd = scores_dir(out_ds, a.detector, a.vlm, a.view); sd.mkdir(parents=True, exist_ok=True)
    pd.concat(cands, ignore_index=True).to_parquet(cd / 'candidates.parquet')
    pd.concat(frames, ignore_index=True).to_parquet(cd / 'frames.parquet')
    pd.concat(scores, ignore_index=True).to_parquet(sd / 'scores.parquet')
    src_c = candidates_dir(a.dataset + '_cv0', a.detector)
    src_s = scores_dir(a.dataset + '_cv0', a.detector, a.vlm, a.view)
    for src, dst in ((src_c, cd), (src_s, sd)):
        for p in src.iterdir():
            if p.is_file() and p.suffix not in ('.parquet', '.csv') and not (dst / p.name).exists():
                shutil.copy(p, dst / p.name)
    print('merged', out_ds, sum(map(len, cands)), 'candidates')


if __name__ == '__main__':
    main()
