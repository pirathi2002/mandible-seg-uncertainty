"""Run profiles. `colab` is the intended full run; `smoke` is a CPU-only check on a synthetic phantom."""
from __future__ import annotations

COMMON = {
    "n_ctx": 2,  # 5 adjacent axial slices as input channels (2.5D)
    "depth": 4,
    "p_drop": 0.1,  # dropout used for MC sampling
    "p_fg": 0.7,  # fraction of patches centred near the mandible
    "lr": 2e-3,
    "warmup": 200,
    "val_every": 500,
    "seeds": [0, 1, 2],
    "mc": 8,  # MC-dropout samples per model at test time
    "alpha_env": 0.05,  # voxel envelope target coverage 95 %
    "alpha_vert": 0.10,  # per-vertex error bound target coverage 90 %
    "n_val": 2,
    "n_cal": 8,
    "device": "auto",
    "threads": None,
    "gpu_mem_fraction": None,
    "max_train_minutes": None,
    "phantom": False,
}

PROFILES = {
    # Google Colab, T4 16 GB. Estimated 10-20 min per seed (not yet measured); hard cap 20 min/seed.
    "colab": {**COMMON, "base": 32, "patch": 256, "batch": 16, "iters": 6000, "val_every": 1000, "amp": True,
              "data_device": "cuda", "infer_batch": 16, "max_train_minutes": 20},
    # 4 GB laptop GPU shared with other jobs (GTX 1650: fp16 measured slower than fp32)
    "laptop": {**COMMON, "base": 24, "patch": 192, "batch": 10, "iters": 2500, "amp": False,
               "data_device": "cpu", "infer_batch": 8, "gpu_mem_fraction": 0.6},
    # synthetic phantom, CPU only, 4 threads, ~1-2 minutes: checks the plumbing, not the method
    "smoke": {**COMMON, "base": 8, "depth": 3, "patch": 64, "batch": 8, "iters": 200, "val_every": 50,
              "warmup": 5, "amp": False, "data_device": "cpu", "infer_batch": 8, "seeds": [0, 1], "mc": 2,
              "n_val": 1, "n_cal": 3, "device": "cpu", "threads": 4, "phantom": True},
}
