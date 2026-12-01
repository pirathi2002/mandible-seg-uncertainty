"""Slice-wise volume inference with optional MC dropout."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .data import normalize_hu
from .model import enable_mc_dropout

EPS = 1e-6


def binary_entropy(p: np.ndarray) -> np.ndarray:
    """Entropy in bits of a Bernoulli(p) variable (max 1 at p = 0.5)."""
    p = np.clip(p, EPS, 1 - EPS)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


@torch.no_grad()
def predict_volume(model, img_hu: np.ndarray, device, n_ctx: int = 2, mc_samples: int = 0,
                   batch: int = 8, z_range: tuple[int, int] | None = None, amp: bool = False) -> dict:
    """Predict foreground probability for every axial slice of `img_hu` (z, y, x).

    mc_samples == 0: deterministic forward pass (dropout off).
    mc_samples  > 0: MC dropout; returns mean probability, per-voxel std of the
    sampled probabilities and the expected entropy (for mutual information).
    """
    Z, Y, X = img_hu.shape
    z0, z1 = z_range if z_range is not None else (0, Z)
    py, px = (-Y) % 16, (-X) % 16
    vol = torch.from_numpy(normalize_hu(img_hu.astype(np.float32)))
    vol = F.pad(vol, (0, px, 0, py))  # normalised value 0 == HU_MIN (air-like)
    T = max(mc_samples, 1)
    if mc_samples > 0:
        enable_mc_dropout(model)
    else:
        model.eval()
    prob = np.zeros((Z, Y, X), np.float32)
    sq = np.zeros((Z, Y, X), np.float32) if mc_samples > 0 else None
    exp_ent = np.zeros((Z, Y, X), np.float32) if mc_samples > 0 else None
    for zs in range(z0, z1, batch):
        ze = min(zs + batch, z1)
        idx = np.clip(np.arange(zs, ze)[:, None] + np.arange(-n_ctx, n_ctx + 1)[None, :], 0, Z - 1)
        x = vol[torch.from_numpy(idx)].to(device)  # (b, C, Y', X')
        acc = torch.zeros((ze - zs, Y, X), device=device)
        acc2 = torch.zeros_like(acc)
        accH = torch.zeros_like(acc)
        for _ in range(T):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
                logit = model(x)
            p = torch.sigmoid(logit.float())[:, 0, :Y, :X]
            acc += p
            if mc_samples > 0:
                acc2 += p * p
                pc = p.clamp(EPS, 1 - EPS)
                accH += -(pc * torch.log2(pc) + (1 - pc) * torch.log2(1 - pc))
        prob[zs:ze] = (acc / T).cpu().numpy()
        if mc_samples > 0:
            sq[zs:ze] = (acc2 / T).cpu().numpy()
            exp_ent[zs:ze] = (accH / T).cpu().numpy()
    model.eval()
    out = {"prob": prob}
    if mc_samples > 0:
        out["std"] = np.sqrt(np.clip(sq - prob**2, 0, None)).astype(np.float32)
        out["exp_entropy"] = exp_ent
    return out
