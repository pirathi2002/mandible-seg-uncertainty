"""Overlap and surface-distance metrics in physical units (mm)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def dice(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    s = a.sum() + b.sum()
    return float(2 * np.logical_and(a, b).sum() / s) if s > 0 else 1.0


def _border(m: np.ndarray) -> np.ndarray:
    return m & ~ndimage.binary_erosion(m, structure=ndimage.generate_binary_structure(3, 1), border_value=0)


def surface_distances(a: np.ndarray, b: np.ndarray, spacing) -> tuple[np.ndarray, np.ndarray]:
    """Directed distances (mm) from border voxels of a to the border of b, and vice versa."""
    a, b = a.astype(bool), b.astype(bool)
    if not a.any() or not b.any():
        raise ValueError("empty mask")
    # restrict to the joint bounding box (+margin) for speed
    nz = np.argwhere(a | b)
    lo = np.maximum(nz.min(0) - 3, 0)
    hi = nz.max(0) + 4
    sl = tuple(slice(l, h) for l, h in zip(lo, hi))
    a, b = a[sl], b[sl]
    ba, bb = _border(a), _border(b)
    dt_b = ndimage.distance_transform_edt(~bb, sampling=spacing)
    dt_a = ndimage.distance_transform_edt(~ba, sampling=spacing)
    return dt_b[ba], dt_a[bb]


def hd95_assd(a: np.ndarray, b: np.ndarray, spacing) -> tuple[float, float]:
    """HD95: 95th percentile of the pooled symmetric border distances (medpy convention).
    ASSD: mean of the pooled symmetric border distances."""
    d_ab, d_ba = surface_distances(a, b, spacing)
    d = np.concatenate([d_ab, d_ba])
    return float(np.percentile(d, 95)), float(d.mean())


def largest_component(mask: np.ndarray) -> np.ndarray:
    lab, n = ndimage.label(mask, structure=ndimage.generate_binary_structure(3, 3))
    if n <= 1:
        return mask.astype(bool)
    sizes = ndimage.sum_labels(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    return lab == (1 + int(np.argmax(sizes)))


def auroc(score: np.ndarray, positive: np.ndarray) -> float:
    """Rank-based AUROC (probability a random positive scores higher than a random negative)."""
    from scipy.stats import rankdata

    positive = positive.astype(bool)
    n1, n0 = positive.sum(), (~positive).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
