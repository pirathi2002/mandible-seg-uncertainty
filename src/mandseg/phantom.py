"""Synthetic PDDCA-like CT phantoms for smoke tests (no real data needed).

Each case is a small CT-like volume with a horseshoe-shaped "mandible" (labelled,
with two vertical rami) and an unlabelled bone-like distractor (a vertebra-like
cylinder), written in the PDDCA layout (<id>/img.nrrd, <id>/structures/Mandible.nrrd).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def make_phantom(rng: np.random.Generator, shape=(24, 96, 96), spacing=(2.5, 1.0, 1.0)):
    Z, Y, X = shape
    zz, yy, xx = np.meshgrid(np.arange(Z), np.arange(Y), np.arange(X), indexing="ij")
    img = np.full(shape, -1000.0, np.float32)
    body = ((yy - Y / 2) / (0.42 * Y)) ** 2 + ((xx - X / 2) / (0.45 * X)) ** 2 <= 1
    img[body] = 40.0
    cy, cx = Y * 0.45 + rng.uniform(-3, 3), X / 2 + rng.uniform(-3, 3)
    R, r = rng.uniform(22, 28), rng.uniform(3.5, 5.0)
    z0, z1 = int(Z * 0.25), int(Z * 0.55)
    # anterior arc (half torus) in the axial plane
    rho = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    ang_ok = yy <= cy  # anterior half (smaller y = anterior in LPS)
    arc = (np.abs(rho - R) <= r) & ang_ok & (zz >= z0) & (zz <= z1)
    # rami: vertical bars at both ends of the arc, extending superiorly
    ramus = np.zeros(shape, bool)
    for sx in (-1, 1):
        ramus |= ((yy - cy) ** 2 + (xx - (cx + sx * R)) ** 2 <= r**2) & (zz >= z0) & (zz <= int(Z * 0.85))
    lab = (arc | ramus) & body
    img[lab] = 1000.0 + rng.normal(0, 80)
    vert = ((yy - Y * 0.75) ** 2 + (xx - X / 2) ** 2 <= 6.0**2) & body
    img[vert] = 700.0
    img += rng.normal(0, 40, shape).astype(np.float32)
    return img, lab.astype(np.uint8), spacing


def write_phantom_dataset(root: Path, n_dev: int = 8, n_test: int = 2, seed: int = 0) -> list[str]:
    """Write phantoms; ids < 0522c0555 are development cases, >= 0522c0555 are test cases."""
    import nrrd

    root = Path(root)
    rng = np.random.default_rng(seed)
    ids = [f"0522c{i:04d}" for i in range(1, n_dev + 1)] + [f"0522c{600 + i:04d}" for i in range(n_test)]
    for cid in ids:
        img, lab, sp = make_phantom(rng)
        d = root / cid
        (d / "structures").mkdir(parents=True, exist_ok=True)
        hdr = {"space": "left-posterior-superior", "space directions": np.diag(sp[::-1]),
               "space origin": np.array([-48.0, -48.0, 10.0]), "encoding": "gzip", "kinds": ["domain"] * 3}
        nrrd.write(str(d / "img.nrrd"), np.transpose(img, (2, 1, 0)).copy(), hdr)
        nrrd.write(str(d / "structures" / "Mandible.nrrd"), np.transpose(lab, (2, 1, 0)).copy(), hdr)
    return ids
