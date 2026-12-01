"""Download PDDCA v1.4.1, verify cases, cache arrays and write the patient-wise split."""
from __future__ import annotations

import json
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .data import cache_case, list_pddca_cases, load_pddca_case, make_split

PDDCA_BASE = "https://www.imagenglab.com/data/pddca"
PDDCA_PARTS = ["PDDCA-1.4.1_part1.zip", "PDDCA-1.4.1_part2.zip", "PDDCA-1.4.1_part3.zip"]  # ~1.6 GB total


def _download(url: str, dst: Path, retries: int = 3):
    for attempt in range(1, retries + 1):
        try:
            tmp = dst.with_suffix(dst.suffix + ".part")
            with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
                total = int(r.headers.get("Content-Length", 0))
                done, t0, last = 0, time.time(), 0.0
                while chunk := r.read(1 << 20):
                    f.write(chunk)
                    done += len(chunk)
                    if time.time() - last > 15:
                        last = time.time()
                        print(f"  {dst.name}: {done / 1e6:.0f}/{total / 1e6:.0f} MB "
                              f"({done / 1e6 / (last - t0 + 1e-9):.1f} MB/s)", flush=True)
            if total and done != total:
                raise IOError(f"incomplete download {done}/{total}")
            tmp.rename(dst)
            return
        except Exception as e:  # noqa: BLE001
            print(f"  download failed ({e}), attempt {attempt}/{retries}")
            if attempt == retries:
                raise
            time.sleep(5 * attempt)


def download_pddca(data_dir: Path) -> Path:
    """Download and extract the three PDDCA parts into data_dir/pddca; archives are deleted."""
    data_dir = Path(data_dir)
    raw = data_dir / "pddca"
    raw.mkdir(parents=True, exist_ok=True)
    for part in PDDCA_PARTS:
        flag = raw / f".{part}.done"
        if flag.exists():
            continue
        z = data_dir / part
        print(f"Downloading {PDDCA_BASE}/{part}", flush=True)
        _download(f"{PDDCA_BASE}/{part}", z)
        with zipfile.ZipFile(z) as zf:
            for m in zf.infolist():  # refuse path traversal
                if m.filename.startswith("/") or ".." in Path(m.filename).parts:
                    raise ValueError(f"unsafe path in archive: {m.filename}")
            zf.extractall(raw)
        z.unlink()
        flag.touch()
    # some archive versions nest the cases one directory deeper
    for sub in list(raw.iterdir()):
        if sub.is_dir() and not sub.name.startswith("0522c"):
            for c in sub.glob("0522c*"):
                if not (raw / c.name).exists():
                    shutil.move(str(c), raw / c.name)
    return raw


def prepare(raw: Path, cache: Path, results: Path, n_val: int, n_cal: int) -> dict:
    ids = list_pddca_cases(Path(raw))
    print(f"{len(ids)} cases with img.nrrd + structures/Mandible.nrrd")
    rows, ok = [], []
    for cid in ids:
        case = load_pddca_case(Path(raw), cid)
        hu, lab = case.image, case.label
        mean_hu_in = float(hu[lab > 0].mean()) if lab.any() else float("nan")
        # sanity check that the label sits on bone in a CT (HU) image
        if not lab.any() or not mean_hu_in > 200:
            print(f"  skip {cid}: empty or implausible mandible label (mean HU {mean_hu_in:.0f})")
            continue
        meta = cache_case(case, Path(cache))
        rows.append({"case_id": cid, "shape_zyx": "x".join(map(str, hu.shape)),
                     "spacing_z": case.spacing[0], "spacing_y": case.spacing[1], "spacing_x": case.spacing[2],
                     "mandible_mean_hu": mean_hu_in, "mandible_volume_ml": meta["mandible_volume_ml"]})
        ok.append(cid)
    results = Path(results)
    results.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(results / "data_summary.csv", index=False, float_format="%.3f")
    split = make_split(ok, n_val=n_val, n_cal=n_cal)
    with open(results / "split.json", "w") as f:
        json.dump(split, f, indent=1)
    print("split sizes:", {k: len(v) for k, v in split.items()})
    if not split["test"] or not split["cal"] or not split["train"]:
        raise RuntimeError(f"split has an empty subset: {split}")
    return split


def spacing_summary(results: Path) -> str:
    df = pd.read_csv(Path(results) / "data_summary.csv")
    return (f"{len(df)} cases; slice spacing {df.spacing_z.min():.2f}-{df.spacing_z.max():.2f} mm, "
            f"in-plane {df.spacing_x.min():.2f}-{df.spacing_x.max():.2f} mm; "
            f"mandible volume {df.mandible_volume_ml.mean():.1f} ± {df.mandible_volume_ml.std():.1f} ml "
            f"(mean HU {np.mean(df.mandible_mean_hu):.0f})")
