"""Training of the 2.5D U-Net on random axial patches.

Patches are cut from padded training volumes held as torch tensors (on the GPU
for the Colab profile), so no CPU data-loader workers are needed; Colab offers
only two CPU cores.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import HU_MAX, HU_MIN, load_cached
from .infer import predict_volume
from .metrics import dice
from .model import UNet2D


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


class PatchSampler:
    """Random 2.5D patches. With probability `p_fg` a patch is centred near a mandible
    voxel; otherwise slice and centre are uniform over the whole scan, which teaches
    the network to reject other bones (maxilla, skull base, vertebrae)."""

    def __init__(self, cache_dir, case_ids, patch, n_ctx, p_fg, device, seed):
        self.P, self.n_ctx, self.p_fg, self.device = patch, n_ctx, p_fg, device
        self.rng = np.random.default_rng(seed)
        pad = patch // 2
        self.vols, self.labs, self.fg, self.shapes = [], [], [], []
        for cid in case_ids:
            img, lab, _ = load_cached(cache_dir, cid, mmap=False)
            Z, Y, X = img.shape
            v = torch.full((Z, Y + 2 * pad, X + 2 * pad), -1024, dtype=torch.int16)
            v[:, pad:pad + Y, pad:pad + X] = torch.from_numpy(np.asarray(img))
            m = torch.zeros((Z, Y + 2 * pad, X + 2 * pad), dtype=torch.uint8)
            m[:, pad:pad + Y, pad:pad + X] = torch.from_numpy(np.asarray(lab))
            self.vols.append(v.to(device))
            self.labs.append(m.to(device))
            self.fg.append(np.load(Path(cache_dir) / f"{cid}_fg.npy"))
            self.shapes.append((Z, Y, X))

    def sample(self, batch: int):
        P, n = self.P, self.n_ctx
        xs, ys = [], []
        for _ in range(batch):
            k = self.rng.integers(len(self.vols))
            Z, Y, X = self.shapes[k]
            if self.rng.random() < self.p_fg:
                z, cy, cx = self.fg[k][self.rng.integers(len(self.fg[k]))]
                cy += self.rng.integers(-P // 4, P // 4 + 1)
                cx += self.rng.integers(-P // 4, P // 4 + 1)
            else:
                z, cy, cx = self.rng.integers(Z), self.rng.integers(Y), self.rng.integers(X)
            cy, cx = int(np.clip(cy, 0, Y - 1)), int(np.clip(cx, 0, X - 1))
            zi = torch.from_numpy(np.clip(np.arange(z - n, z + n + 1), 0, Z - 1)).to(self.device)
            # padded index cy + pad - P//2 == cy
            xs.append(self.vols[k][zi, cy:cy + P, cx:cx + P])
            ys.append(self.labs[k][int(z), cy:cy + P, cx:cx + P])
        return torch.stack(xs), torch.stack(ys)[:, None]


def augment(x_hu: torch.Tensor, y: torch.Tensor, gen: torch.Generator):
    """Intensity (HU scale/shift), in-plane rotation +-12 deg, scale 0.85-1.15, L-R flip.
    Returns the normalised image in [0, 1] and the binary label."""
    B, dev = x_hu.shape[0], x_hu.device
    r = lambda: torch.rand(B, generator=gen)  # noqa: E731
    x = x_hu.float() * (0.92 + 0.16 * r()).to(dev)[:, None, None, None] + (r() * 80 - 40).to(dev)[:, None, None, None]
    x = (x.clamp(HU_MIN, HU_MAX) - HU_MIN) / (HU_MAX - HU_MIN)
    ang = (r() * 2 - 1) * math.radians(12)
    sc = 0.85 + r() * 0.30
    flip = torch.where(r() < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.zeros(B, 2, 3)
    theta[:, 0, 0], theta[:, 0, 1] = cos * flip, -sin
    theta[:, 1, 0], theta[:, 1, 1] = sin * flip, cos
    grid = F.affine_grid(theta.to(dev), x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    y = F.grid_sample(y.float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return x, (y > 0.5).float()


def dice_bce_loss(logits, target, eps=1.0):
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits)
    inter = (p * target).sum()
    return bce + 1 - (2 * inter + eps) / (p.sum() + target.sum() + eps)


def validate(model, cache_dir, val_ids, device, n_ctx, amp=False, batch=8):
    """Dice on the mandible z-range (+-10 slices) of each validation case."""
    ds = []
    for cid in val_ids:
        img, lab, meta = load_cached(cache_dir, cid, mmap=True)
        z0, z1 = meta["mandible_z"]
        z0, z1 = max(z0 - 10, 0), min(z1 + 11, img.shape[0])
        prob = predict_volume(model, np.asarray(img), device, n_ctx=n_ctx, z_range=(z0, z1), amp=amp,
                              batch=batch)["prob"]
        ds.append(dice(prob[z0:z1] > 0.5, np.asarray(lab[z0:z1]) > 0))
    return float(np.mean(ds))


def build_model(cfg: dict) -> UNet2D:
    return UNet2D(in_ch=2 * cfg["n_ctx"] + 1, base=cfg["base"], depth=cfg["depth"], p_drop=cfg["p_drop"])


def train(cfg: dict, split: dict, cache_dir: Path, out_dir: Path, seed: int) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = resolve_device(cfg.get("device", "auto"))
    if device.type == "cuda" and cfg.get("gpu_mem_fraction"):
        torch.cuda.set_per_process_memory_fraction(cfg["gpu_mem_fraction"], 0)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.cuda.reset_peak_memory_stats()
    use_amp = bool(cfg.get("amp", False)) and device.type == "cuda"
    data_device = device if cfg.get("data_device", "cpu") == "cuda" and device.type == "cuda" else torch.device("cpu")
    n_ctx = cfg["n_ctx"]
    model = build_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    iters, warm = cfg["iters"], cfg.get("warmup", 200)
    horizon = {"n": iters}  # may be shortened once the speed is known (time budget)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, (i + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(i, horizon["n"]) / horizon["n"])))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    sampler = PatchSampler(cache_dir, split["train"], cfg["patch"], n_ctx, cfg["p_fg"], data_device, seed)
    gen = torch.Generator().manual_seed(seed)
    log, best, t0, run_loss, n_loss = [], -1.0, time.time(), 0.0, 0
    max_min = cfg.get("max_train_minutes")
    model.train()
    it = 0
    while it < horizon["n"]:
        x, y = sampler.sample(cfg["batch"])
        x, y = augment(x.to(device, non_blocking=True), y.to(device, non_blocking=True), gen)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x)
        loss = dice_bce_loss(logits.float(), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        run_loss, n_loss = run_loss + loss.item(), n_loss + 1
        if it + 1 == 20:
            t20 = time.time()
        if max_min is not None and it + 1 == 70:
            # fit the cosine schedule into the time budget (10 % reserve for validation);
            # speed measured on iterations 21-70 to skip cuDNN autotuning
            per_it = (time.time() - t20) / 50
            fit = int(0.9 * (max_min * 60 - (time.time() - t0)) / per_it) + 70
            if fit < horizon["n"]:
                print(f"{per_it:.3f} s/iter: shortening schedule from {horizon['n']} to {fit} iterations "
                      f"to fit {max_min} min", flush=True)
                horizon["n"] = max(fit, 100)
        timed_out = max_min is not None and (time.time() - t0) / 60 > max_min
        if (it + 1) % cfg["val_every"] == 0 or it + 1 == horizon["n"] or timed_out:
            model.eval()
            vd = validate(model, cache_dir, split["val"], device, n_ctx, use_amp, cfg.get("infer_batch", 8))
            model.train()
            rec = {"iter": it + 1, "train_loss": run_loss / n_loss, "val_dice": vd,
                   "minutes": (time.time() - t0) / 60,
                   "gpu_peak_mb": torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0.0}
            run_loss, n_loss = 0.0, 0
            log.append(rec)
            print(json.dumps(rec), flush=True)
            if vd > best:
                best = vd
                torch.save({"state_dict": model.state_dict(), "cfg": cfg, "seed": seed, "iter": it + 1},
                           out_dir / "best.pt")
        it += 1
        if timed_out:
            print(f"stopping at iteration {it}: time budget of {max_min} min reached", flush=True)
            break
    with open(out_dir / "train_log.json", "w") as f:
        json.dump(log, f, indent=1)
    return {"best_val_dice": best, "minutes": (time.time() - t0) / 60, "log": log}


def load_model(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(ck["cfg"])
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), ck["cfg"]
