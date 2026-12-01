"""Split conformal prediction utilities.

Two calibrated outputs are produced:

1. Voxel envelope (class-conditional on bone voxels). Score s = 1 - p_bone for
   voxels that are bone in the reference. With q the conformal quantile, the
   envelope {p_bone >= 1 - q} contains a fraction >= 1 - alpha of bone voxels.

2. Per-vertex surface error bound on the predicted mesh. Score
   s = d(v) / sigma(v), where d is the distance (mm) from a predicted vertex to the
   reference surface and sigma(v) = u(v) + beta is a local scale built from the
   model uncertainty u (beta > 0 avoids division by ~0). The bound is
   b(v) = q * sigma(v) mm. With sigma == 1 this reduces to a constant-width band.

Calibration voxels/vertices come from whole calibration patients. Patients are
exchangeable but voxels/vertices within a patient are not independent, so the
pooled guarantee is approximate; empirical test coverage is therefore reported.
"""
from __future__ import annotations

import math

import numpy as np


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample split-conformal quantile: the ceil((n+1)(1-alpha))-th smallest score."""
    scores = np.sort(np.asarray(scores, dtype=np.float64).ravel())
    n = scores.size
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return float("inf")
    return float(scores[k - 1])


def voxel_envelope_threshold(probs_on_bone: np.ndarray, alpha: float) -> float:
    """Return probability threshold t such that {p >= t} covers >= 1-alpha of bone voxels."""
    q = conformal_quantile(1.0 - probs_on_bone, alpha)
    return 1.0 - q


def vertex_bound_quantile(errors: np.ndarray, sigma: np.ndarray, alpha: float) -> float:
    return conformal_quantile(errors / sigma, alpha)


def coverage(values: np.ndarray, bounds: np.ndarray | float) -> float:
    return float(np.mean(values <= bounds))
