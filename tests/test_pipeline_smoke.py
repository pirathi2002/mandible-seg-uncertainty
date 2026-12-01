"""End-to-end run of run_pipeline.py on a synthetic phantom (CPU, ~20-40 s).

Checks the plumbing (data -> train -> eval -> report), not segmentation quality."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_pipeline_runs_end_to_end_on_phantom(tmp_path):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "4"}
    env.pop("PYTHONPATH", None)
    cmd = [sys.executable, str(ROOT / "run_pipeline.py"), "--profile", "smoke", "--iters", "60",
           "--data-dir", str(tmp_path / "data"), "--runs", str(tmp_path / "runs"),
           "--results", str(tmp_path / "results")]
    subprocess.run(cmd, check=True, env=env, timeout=600)
    res = tmp_path / "results"
    for f in ["metrics_per_case.csv", "summary_segmentation.csv", "summary_conformal.csv",
              "fig_example_slices.png", "fig_uncertainty_vs_error.png", "fig_conditional_coverage.png",
              "fig_mesh_uncertainty.png", "split.json"]:
        assert (res / f).exists(), f
    df = pd.read_csv(res / "metrics_per_case.csv")
    test = df[(df.subset == "test") & (df.method == "ensemble")]
    assert len(test) == len(json.load(open(res / "split.json"))["test"])
    assert test.mesh_watertight.all()
    assert ((test.dice >= 0) & (test.dice <= 1)).all()
