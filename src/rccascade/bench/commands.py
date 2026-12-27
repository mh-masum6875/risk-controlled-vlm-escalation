"""Command-line entries for the GPU-side protocol.

Kept in this module so that cli.py needs one hook line: `register(sub)`. It adds

    freeze-prompts    write prompts_frozen.json (before any pool frame is scored)
    verifier-report   no-answer share, first-token distribution and AUROCs per verifier and dataset (CPU)
    paraphrase-test   three prompt paraphrases on SH17 (GPU)
    batch-check       batch 1 versus the scoring batch on 1,000 candidates (GPU)
    bench-equiv       PyTorch FP16 versus TensorRT (YOLO26) / optimised RF-DETR on 500 pool frames (GPU)
    bench-e2e         end-to-end cascade alert latency from the two benchmark files (CPU)
and extends `score`, `score-merge` (--split det_val) and `bench` (--also-datasets).
"""
from __future__ import annotations

from ..utils import dataset_config, vlm_config


def cmd_freeze(a):
    from ..vlm.frozen import freeze_cli
    freeze_cli(a.datasets, force=a.force)


def cmd_verifier_report(a):
    from ..vlm.diagnostics import verifier_report
    df = verifier_report(out=a.out)
    cols = [c for c in ("split", "dataset", "detector", "vlm", "view", "n_scored", "no_answer_share_meta",
                        "auroc_detector_score", "auroc_vlm_p", "auroc_fused", "prompts_hash") if c in df]
    print(df[cols].to_string(index=False) if len(df) else "No scores_meta.json found.")


def cmd_paraphrase(a):
    from ..vlm.diagnostics import paraphrase_test
    paraphrase_test(dataset_config(a.dataset), a.detector, a.vlm, a.view, vlm_config(), n=a.n)


def cmd_batch_check(a):
    from ..vlm.diagnostics import batch_check
    batch_check(dataset_config(a.dataset), a.detector, a.vlm, a.view, vlm_config(), n=a.n)


def cmd_bench_equiv(a):
    from .equiv import bench_equiv
    bench_equiv(dataset_config(a.dataset), a.detector, device=a.device, n_frames=a.n_frames)


def cmd_bench_e2e(a):
    from .e2e import bench_e2e
    bench_e2e(dataset_config(a.dataset)["name"], a.detector, a.vlm, a.view)


def cmd_score(a):
    from ..vlm.score import score
    score(dataset_config(a.dataset), a.detector, a.vlm, a.view, vlm_config(), backend_name=a.backend,
          shard=a.shard, num_shards=a.num_shards, limit=a.limit, splits=(a.split,))


def cmd_score_merge(a):
    from ..vlm.score import merge
    merge(dataset_config(a.dataset)["name"], a.detector, a.vlm, a.view, splits=(a.split,))


def cmd_bench(a):
    from .latency import bench
    extra = [dataset_config(d) for d in (a.also_datasets or [])]
    bench(dataset_config(a.dataset), a.detector, a.vlm, a.view, device=a.device, skip_detector=a.skip_detector,
          also_datasets=extra)


def register(sub) -> None:
    def add(name, fn, help_):
        sp = sub.add_parser(name, help=help_)
        sp.set_defaults(fn=fn)
        return sp

    def dvv(sp):
        sp.add_argument("--dataset", required=True)
        sp.add_argument("--detector", required=True)
        sp.add_argument("--vlm", required=True)
        sp.add_argument("--view", default="crop_scene_def")

    sp = add("freeze-prompts", cmd_freeze, "freeze prompts, views, crop and answer parsing (before any pool scoring)")
    sp.add_argument("--datasets", nargs="+", help="default: every configs/datasets/*.yaml")
    sp.add_argument("--force", action="store_true", help="refresh the frozen file although something changed or pool scores exist")

    sp = add("verifier-report", cmd_verifier_report, "no-answer share and AUROCs per verifier and dataset (CPU)")
    sp.add_argument("--out")

    sp = add("paraphrase-test", cmd_paraphrase, "three prompt paraphrases on one dataset (GPU)")
    dvv(sp)
    sp.add_argument("--n", type=int, help="candidates (default: configs/vlm.yaml paraphrase_test)")

    sp = add("batch-check", cmd_batch_check, "p_yes at batch 1 versus the scoring batch (GPU)")
    dvv(sp)
    sp.add_argument("--n", type=int)

    sp = add("bench-equiv", cmd_bench_equiv, "PyTorch FP16 versus TensorRT / optimised RF-DETR on pool frames (GPU)")
    sp.add_argument("--dataset", required=True)
    sp.add_argument("--detector", required=True)
    sp.add_argument("--device", default="0")
    sp.add_argument("--n-frames", type=int)

    sp = add("bench-e2e", cmd_bench_e2e, "end-to-end cascade alert latency from the detector and VLM benchmarks (CPU)")
    dvv(sp)

    # extend existing commands (registered by cli.py before this call)
    sc = sub.choices["score"]
    sc.add_argument("--split", default="pool", choices=["pool", "det_val"],
                    help="det_val scores the checkpoint-selection split (prompt development); pool needs prompts_frozen.json")
    sc.set_defaults(fn=cmd_score)
    mg = sub.choices["score-merge"]
    mg.add_argument("--split", default="pool", choices=["pool", "det_val"])
    mg.set_defaults(fn=cmd_score_merge)
    bn = sub.choices["bench"]
    bn.add_argument("--also-datasets", nargs="+", help="more datasets for the VLM benchmark (stratified by dataset)")
    bn.set_defaults(fn=cmd_bench)
