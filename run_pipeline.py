"""One command for the whole study:

    download/prepare -> train (one model per seed) -> MC-dropout + ensemble inference
    -> split-conformal calibration -> test metrics -> meshes, figures and CSVs in results/

Examples
    python run_pipeline.py --profile colab --data-dir /content/data      # full run (T4 GPU)
    python run_pipeline.py --profile smoke                               # synthetic phantom, CPU, ~1-2 min
    python run_pipeline.py --profile colab --stages eval report          # re-run later stages only
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

STAGES = ["data", "train", "eval", "report"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default="colab", choices=["colab", "laptop", "smoke"])
    ap.add_argument("--data-dir", default=None, help="where PDDCA is downloaded/cached (default: ./data)")
    ap.add_argument("--runs", default=None, help="checkpoints and large intermediates (default: ./runs)")
    ap.add_argument("--results", default=None, help="CSV tables and figures (default: ./results)")
    ap.add_argument("--stages", nargs="+", default=STAGES, choices=STAGES)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--iters", type=int, default=None, help="override training iterations per seed")
    args = ap.parse_args()

    from mandseg.config import PROFILES

    cfg = dict(PROFILES[args.profile])
    if args.seeds:
        cfg["seeds"] = args.seeds
    if args.iters:
        cfg["iters"] = args.iters
    if cfg.get("threads"):
        os.environ.setdefault("OMP_NUM_THREADS", str(cfg["threads"]))
    import torch

    if cfg.get("threads"):
        torch.set_num_threads(cfg["threads"])

    smoke = cfg["phantom"]
    data_dir = Path(args.data_dir or (ROOT / ("data_smoke" if smoke else "data")))
    runs = Path(args.runs or (ROOT / ("runs_smoke" if smoke else "runs")))
    results = Path(args.results or (ROOT / ("results_smoke" if smoke else "results")))
    cache = data_dir / "cache"
    for p in (data_dir, runs, results):
        p.mkdir(parents=True, exist_ok=True)

    from mandseg.train import resolve_device

    dev = resolve_device(cfg["device"])
    env = {"profile": args.profile, "python": platform.python_version(), "torch": torch.__version__,
           "device": str(dev), "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None, "cfg": cfg}
    print(json.dumps(env, indent=1), flush=True)
    if args.profile == "colab" and dev.type != "cuda":
        print("WARNING: no CUDA device found; in Colab choose Runtime > Change runtime type > T4 GPU.")
    timings = {}

    if "data" in args.stages:
        t = time.time()
        from mandseg.prepare import download_pddca, prepare, spacing_summary

        if smoke:
            from mandseg.phantom import write_phantom_dataset

            raw = data_dir / "phantom"
            write_phantom_dataset(raw, n_dev=cfg["n_val"] + cfg["n_cal"] + 4, n_test=2)
        else:
            raw = download_pddca(data_dir)
        prepare(raw, cache, results, cfg["n_val"], cfg["n_cal"])
        print(spacing_summary(results))
        timings["data_min"] = (time.time() - t) / 60

    with open(results / "split.json") as f:
        split = json.load(f)

    if "train" in args.stages:
        from mandseg.train import train

        t = time.time()
        summ = {}
        for s in cfg["seeds"]:
            print(f"=== training seed {s} ===", flush=True)
            r = train(cfg, split, cache, runs / f"seed{s}", s)
            summ[s] = {"best_val_dice": r["best_val_dice"], "minutes": r["minutes"],
                       "iterations": r["log"][-1]["iter"], "gpu_peak_mb": r["log"][-1]["gpu_peak_mb"]}
            shutil.copy(runs / f"seed{s}" / "train_log.json", results / f"train_log_seed{s}.json")
        with open(results / "training_summary.json", "w") as f:
            json.dump(summ, f, indent=1)
        timings["train_min"] = (time.time() - t) / 60

    if "eval" in args.stages:
        from mandseg.evaluation import run_evaluation

        t = time.time()
        run_evaluation(cfg, split, cache, runs, results)
        timings["eval_min"] = (time.time() - t) / 60

    if "report" in args.stages:
        from mandseg.report import make_report

        t = time.time()
        make_report(runs, results)
        # one example mesh: derived from CC BY 3.0 data (attribution in README); keep only if small
        for stl in sorted((runs / "eval").glob("*_ensemble_mesh.stl")):
            if stl.stat().st_size < 5e6:
                shutil.copy(stl, results / f"example_{stl.name}")
        timings["report_min"] = (time.time() - t) / 60

    tf = results / "timings.json"
    old = json.load(open(tf)) if tf.exists() else {}
    old.update(timings)
    old["env"] = {k: v for k, v in env.items() if k != "cfg"}
    with open(tf, "w") as f:
        json.dump(old, f, indent=1)
    print("timings (min):", {k: round(v, 2) for k, v in timings.items()})


if __name__ == "__main__":
    main()
