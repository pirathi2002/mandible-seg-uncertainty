"""PDDCA loading, caching and patient-wise splitting.

Array convention used throughout the project: volumes are numpy arrays indexed
(z, y, x); `spacing` is (sz, sy, sx) in mm and `origin` is the physical position
(z, y, x) of voxel (0, 0, 0) in mm (PDDCA images have identity direction
cosines, NRRD space = left-posterior-superior).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HU_MIN, HU_MAX = -400.0, 1600.0


@dataclass
class Case:
    case_id: str
    image: np.ndarray  # (z, y, x) HU, float32 or int16
    label: np.ndarray | None  # (z, y, x) uint8 {0,1}
    spacing: tuple[float, float, float]  # (sz, sy, sx) mm
    origin: tuple[float, float, float]  # (z, y, x) mm


def _read_nrrd(path: Path):
    import nrrd

    data, hdr = nrrd.read(str(path))  # data indexed (x, y, z)
    dirs = np.asarray(hdr["space directions"], dtype=float)  # rows = axis vectors
    spacing_xyz = np.linalg.norm(dirs, axis=1)
    off_diag = dirs - np.diag(np.diag(dirs))
    if np.abs(off_diag).max() > 1e-3 or (np.diag(dirs) <= 0).any():
        raise ValueError(f"{path}: non-identity direction cosines not supported: {dirs}")
    origin_xyz = np.asarray(hdr.get("space origin", [0, 0, 0]), dtype=float)
    vol = np.ascontiguousarray(np.transpose(data, (2, 1, 0)))
    return vol, tuple(spacing_xyz[::-1].tolist()), tuple(origin_xyz[::-1].tolist())


def list_pddca_cases(root: Path) -> list[str]:
    """Case ids that have both img.nrrd and structures/Mandible.nrrd."""
    root = Path(root)
    ids = []
    for d in sorted(root.glob("0522c*")):
        if (d / "img.nrrd").exists() and (d / "structures" / "Mandible.nrrd").exists():
            ids.append(d.name)
    return ids


def load_pddca_case(root: Path, case_id: str) -> Case:
    d = Path(root) / case_id
    img, sp, org = _read_nrrd(d / "img.nrrd")
    lab, sp2, org2 = _read_nrrd(d / "structures" / "Mandible.nrrd")
    if lab.shape != img.shape or not np.allclose(sp, sp2, atol=1e-3) or not np.allclose(org, org2, atol=1e-2):
        raise ValueError(f"{case_id}: image/label geometry mismatch {img.shape} {lab.shape} {sp} {sp2} {org} {org2}")
    return Case(case_id, img.astype(np.float32), (lab > 0).astype(np.uint8), sp, org)


def body_bbox_yx(image: np.ndarray, thr: float = -300.0, margin: int = 8):
    """In-plane bounding box of the patient body (removes air and most of the couch)."""
    m = (image > thr).any(axis=0)
    ys, xs = np.where(m)
    y0, y1 = max(ys.min() - margin, 0), min(ys.max() + margin + 1, image.shape[1])
    x0, x1 = max(xs.min() - margin, 0), min(xs.max() + margin + 1, image.shape[2])
    return int(y0), int(y1), int(x0), int(x1)


def normalize_hu(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, HU_MIN, HU_MAX) - HU_MIN) / (HU_MAX - HU_MIN)


def cache_case(case: Case, out_dir: Path) -> dict:
    """Save a body-cropped int16 image + uint8 label for fast training I/O."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    y0, y1, x0, x1 = body_bbox_yx(case.image)
    img = np.clip(case.image[:, y0:y1, x0:x1], -1024, 3071).astype(np.int16)
    lab = case.label[:, y0:y1, x0:x1].astype(np.uint8)
    np.save(out_dir / f"{case.case_id}_img.npy", img)
    np.save(out_dir / f"{case.case_id}_lab.npy", lab)
    zs = np.where(lab.any(axis=(1, 2)))[0]
    # subsample of foreground coordinates used for foreground-centred patch sampling
    fg = np.argwhere(lab > 0)
    fg = fg[np.random.default_rng(0).choice(len(fg), size=min(len(fg), 20000), replace=False)]
    np.save(out_dir / f"{case.case_id}_fg.npy", fg.astype(np.int32))
    meta = {
        "case_id": case.case_id,
        "shape_full": list(case.image.shape),
        "crop_yx": [y0, y1, x0, x1],
        "spacing": list(case.spacing),
        "origin": list(case.origin),
        "mandible_z": [int(zs.min()), int(zs.max())] if len(zs) else None,
        "mandible_voxels": int(lab.sum()),
        "mandible_volume_ml": float(lab.sum() * np.prod(case.spacing) / 1000.0),
    }
    with open(out_dir / f"{case.case_id}_meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    return meta


def load_cached(cache_dir: Path, case_id: str, mmap: bool = True):
    cache_dir = Path(cache_dir)
    mode = "r" if mmap else None
    img = np.load(cache_dir / f"{case_id}_img.npy", mmap_mode=mode)
    lab = np.load(cache_dir / f"{case_id}_lab.npy", mmap_mode=mode)
    with open(cache_dir / f"{case_id}_meta.json") as f:
        meta = json.load(f)
    return img, lab, meta


# The MICCAI 2015 challenge used 0522c0555-0522c0878 as test cases (offsite + onsite).
CHALLENGE_TEST_MIN = 555


def make_split(case_ids: list[str], n_val: int = 2, n_cal: int = 8, seed: int = 0) -> dict:
    """Patient-wise split. Test = MICCAI 2015 challenge test cases (ids >= 0522c0555);
    the remaining cases are shuffled into train / val / calibration."""
    def num(cid):
        return int(cid.replace("0522c", ""))

    test = [c for c in case_ids if num(c) >= CHALLENGE_TEST_MIN]
    rest = [c for c in case_ids if num(c) < CHALLENGE_TEST_MIN]
    rng = np.random.default_rng(seed)
    rest = [str(c) for c in rng.permutation(rest)]
    val, cal, train = rest[:n_val], rest[n_val:n_val + n_cal], rest[n_val + n_cal:]
    return {"train": sorted(train), "val": sorted(val), "cal": sorted(cal), "test": sorted(test)}
