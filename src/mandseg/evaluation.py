"""Inference on calibration + test patients, mesh extraction, metrics, uncertainty analysis
and split-conformal calibration.

Methods evaluated:
  seed{k}      single U-Net, MC-dropout mean of T samples; uncertainty = entropy of the MC mean
  seed{k}_det  same network, deterministic pass (segmentation metrics only)
  ensemble     mean of the per-seed MC means (deep ensemble x MC dropout)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import ndimage
from scipy.stats import spearmanr

from .conformal import conformal_quantile, voxel_envelope_threshold
from .data import load_cached
from .infer import binary_entropy, predict_volume
from .mesh import extract_mesh, sample_volume, smooth_mm, surface_kdtree
from .metrics import auroc, dice, hd95_assd, largest_component
from .train import load_model, resolve_device

SIGMA_MM = 1.5  # smoothing of the voxel uncertainty map before sampling it on the mesh
ERR_THR_MM = 1.0  # "bad vertex" threshold used for AUROC


def crop_box(*masks, margin=(4, 12, 12)):
    nz = np.argwhere(np.logical_or.reduce(masks))
    lo = np.maximum(nz.min(0) - np.array(margin), 0)
    hi = np.minimum(nz.max(0) + np.array(margin) + 1, masks[0].shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def analyse(prob, exp_entropy, lab, spacing, origin, gt_tree, keep_mesh=False):
    """Segmentation + mesh metrics and per-vertex (error, uncertainty) for one probability map.

    Uncertainty maps: total predictive entropy H[p_mean] and the epistemic part
    (mutual information) H[p_mean] - E[H[p_t]], both in bits.
    """
    mask_full = largest_component(prob > 0.5)
    out = {"p_on_bone": prob[lab > 0].astype(np.float32),
           "p_hist": np.histogram(prob, bins=1000, range=(0, 1))[0], "n_bone": int(lab.sum())}
    # everything else is computed in a box around prediction and reference (much faster)
    box = crop_box(mask_full, lab)
    org = tuple(o + b.start * s for o, b, s in zip(origin, box, spacing))
    prob, lab, mask = prob[box], lab[box], mask_full[box]
    ent = binary_entropy(prob)
    unc_maps = {"entropy": ent, "mutual_info": np.clip(ent - exp_entropy[box], 0, None)}
    res = {"dice": dice(mask, lab)}
    res["hd95_mm"], res["assd_mm"] = hd95_assd(mask, lab, spacing)
    region = ndimage.binary_dilation(mask, iterations=2)
    mesh = extract_mesh(prob * region, spacing, org, level=0.5, smooth_iters=10)
    err = gt_tree.query(mesh.vertices, workers=4)[0]
    res.update({"mesh_watertight": bool(mesh.is_watertight), "mesh_vertices": len(mesh.vertices),
                "mesh_volume_ml": float(mesh.volume / 1000), "mesh_mean_err_mm": float(err.mean()),
                "mesh_p95_err_mm": float(np.percentile(err, 95)), "mesh_max_err_mm": float(err.max())})
    vert_u = {k: sample_volume(smooth_mm(v, spacing, SIGMA_MM), mesh.vertices, spacing, org)
              for k, v in unc_maps.items()}
    for k, u in vert_u.items():
        res[f"spearman_{k}"] = float(spearmanr(u, err).statistic)
        res[f"auroc_{k}_err>{ERR_THR_MM:g}mm"] = auroc(u, err > ERR_THR_MM)
    out.update({"res": res, "err": err.astype(np.float32), "u": {k: v.astype(np.float32) for k, v in vert_u.items()}})
    if keep_mesh:
        out.update({"mesh": mesh, "box": box, "ent_box": ent, "mi_box": unc_maps["mutual_info"]})
    return out


def run_evaluation(cfg: dict, split: dict, cache: Path, runs: Path, results: Path, example_case=None) -> None:
    device = resolve_device(cfg.get("device", "auto"))
    if device.type == "cuda" and cfg.get("gpu_mem_fraction"):
        torch.cuda.set_per_process_memory_fraction(cfg["gpu_mem_fraction"], 0)
    amp = bool(cfg.get("amp", False)) and device.type == "cuda"
    ib = cfg.get("infer_batch", 8)
    seeds = cfg["seeds"]
    models = {s: load_model(Path(runs) / f"seed{s}" / "best.pt", device)[0] for s in seeds}
    mcfg = load_model(Path(runs) / f"seed{seeds[0]}" / "best.pt", device)[1]
    out_dir = Path(runs) / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir = Path(results)
    res_dir.mkdir(parents=True, exist_ok=True)
    example = example_case or split["test"][0]
    alpha_env, alpha_vert, n_mc = cfg["alpha_env"], cfg["alpha_vert"], cfg["mc"]

    store = {}  # (subset, method) -> list of per-case dicts
    rows = []
    t0 = time.time()
    for subset in ["cal", "test"]:
        for cid in split[subset]:
            img, lab, meta = load_cached(cache, cid, mmap=False)
            img, lab = np.asarray(img), np.asarray(lab) > 0
            sp = tuple(meta["spacing"])
            y0, _, x0, _ = meta["crop_yx"]
            org = (meta["origin"][0], meta["origin"][1] + y0 * sp[1], meta["origin"][2] + x0 * sp[2])
            gb = crop_box(lab)
            gt_org = tuple(o + b.start * s_ for o, b, s_ in zip(org, gb, sp))
            gt_mesh = extract_mesh(lab[gb].astype(np.float32), sp, gt_org, level=0.5, smooth_iters=10,
                                   keep_largest=False)
            gt_tree = surface_kdtree(gt_mesh)
            keep = subset == "test" and cid == example
            mc_means, mc_hexp = [], []
            for s, model in models.items():
                det = predict_volume(model, img, device, n_ctx=mcfg["n_ctx"], mc_samples=0, batch=ib, amp=amp)["prob"]
                m = largest_component(det > 0.5)
                h95, asd = hd95_assd(m, lab, sp)
                rows.append({"subset": subset, "case_id": cid, "method": f"seed{s}_det", "seed": s,
                             "dice": dice(m, lab), "hd95_mm": h95, "assd_mm": asd})
                del det
                o = predict_volume(model, img, device, n_ctx=mcfg["n_ctx"], mc_samples=n_mc, batch=ib, amp=amp)
                a = analyse(o["prob"], o["exp_entropy"], lab, sp, org, gt_tree)
                rows.append({"subset": subset, "case_id": cid, "method": f"seed{s}", "seed": s, **a["res"]})
                store.setdefault((subset, f"seed{s}"), []).append({"case_id": cid, **a})
                mc_means.append(o["prob"])
                mc_hexp.append(o["exp_entropy"])
                del o
            ens = np.mean(mc_means, axis=0)
            a = analyse(ens, np.mean(mc_hexp, axis=0), lab, sp, org, gt_tree, keep_mesh=keep)
            rows.append({"subset": subset, "case_id": cid, "method": "ensemble", "seed": -1, **a["res"]})
            store.setdefault((subset, "ensemble"), []).append({"case_id": cid, **a})
            if keep:
                a["mesh"].export(out_dir / f"{cid}_ensemble_mesh.stl")
                gt_mesh.export(out_dir / f"{cid}_reference_mesh.stl")
                bz = a["box"]
                zc = int(np.median(np.where(lab.any(axis=(1, 2)))[0]))
                zs = sorted({max(zc - 8, bz[0].start), zc, min(zc + 6, bz[0].stop - 1)})
                zl = [z - bz[0].start for z in zs]
                np.savez_compressed(out_dir / f"{cid}_example.npz", z=np.array(zs), img=img[bz][zl], lab=lab[bz][zl],
                                    prob=ens[bz][zl], entropy=a["ent_box"][zl], mi=a["mi_box"][zl],
                                    spacing=np.array(sp),
                                    verts=a["mesh"].vertices, faces=a["mesh"].faces, err=a["err"],
                                    u=a["u"]["entropy"])
            del mc_means, mc_hexp, ens
            print(f"[{time.time() - t0:6.0f}s] {subset} {cid} ensemble Dice {a['res']['dice']:.4f} "
                  f"HD95 {a['res']['hd95_mm']:.2f} mm", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(res_dir / "metrics_per_case.csv", index=False, float_format="%.4f")

    # ---------------- split-conformal calibration (cal) and evaluation (test) ----------------
    methods = sorted({m for (_, m) in store})
    conf_rows, cond_rows = [], []
    vertex_dump = {}
    for meth in methods:
        cal, test = store[("cal", meth)], store[("test", meth)]
        # (1) voxel envelope covering >= 1 - alpha_env of reference bone voxels
        t_env = voxel_envelope_threshold(np.concatenate([c["p_on_bone"] for c in cal]), alpha_env)
        # (2) per-vertex error bounds; sigma = u + beta (adaptive) or 1 (constant)
        e_cal = np.concatenate([c["err"] for c in cal])
        u_cal = np.concatenate([c["u"]["entropy"] for c in cal])
        beta = float(np.median(u_cal))
        q_ad = conformal_quantile(e_cal / (u_cal + beta), alpha_vert)
        q_c = conformal_quantile(e_cal, alpha_vert)
        terc = np.quantile(u_cal, [1 / 3, 2 / 3])
        bins_edges = np.linspace(0, 1, 1001)
        for c in test:
            e, u = c["err"], c["u"]["entropy"]
            b_ad = q_ad * (u + beta)
            env_vox = c["p_hist"][np.searchsorted(bins_edges, t_env, side="right") - 1:].sum()
            conf_rows.append({
                "method": meth, "case_id": c["case_id"],
                "env_threshold_p": t_env, "env_coverage": float(np.mean(c["p_on_bone"] >= t_env)),
                "env_volume_ratio": float(env_vox / c["n_bone"]),
                "vert_q_const_mm": q_c, "vert_cov_const": float(np.mean(e <= q_c)),
                "vert_q_adaptive": q_ad, "beta": beta, "vert_cov_adaptive": float(np.mean(e <= b_ad)),
                "vert_mean_bound_adaptive_mm": float(b_ad.mean()),
                "vert_median_bound_adaptive_mm": float(np.median(b_ad)),
            })
            tb = np.digitize(u, terc)
            for k, name in enumerate(["low", "mid", "high"]):
                sel = tb == k
                if sel.sum() == 0:
                    continue
                cond_rows.append({"method": meth, "case_id": c["case_id"], "u_tercile": name,
                                  "n": int(sel.sum()), "mean_err_mm": float(e[sel].mean()),
                                  "cov_const": float(np.mean(e[sel] <= q_c)),
                                  "cov_adaptive": float(np.mean(e[sel] <= b_ad[sel])),
                                  "mean_bound_adaptive_mm": float(b_ad[sel].mean())})
        vertex_dump[meth] = {"err": np.concatenate([c["err"] for c in test]),
                             "u": np.concatenate([c["u"]["entropy"] for c in test]),
                             "mi": np.concatenate([c["u"]["mutual_info"] for c in test]),
                             "case": np.concatenate([np.full(len(c["err"]), i) for i, c in enumerate(test)]),
                             "q_ad": q_ad, "q_c": q_c, "beta": beta, "terc": terc}
    pd.DataFrame(conf_rows).to_csv(res_dir / "conformal_per_case.csv", index=False, float_format="%.4f")
    pd.DataFrame(cond_rows).to_csv(res_dir / "conformal_by_uncertainty_tercile.csv", index=False,
                                   float_format="%.4f")
    np.savez_compressed(out_dir / "vertex_data_test.npz",
                        **{f"{m}__{k}": v for m, d in vertex_dump.items() for k, v in d.items()})
    with open(res_dir / "eval_config.json", "w") as f:
        json.dump({"seeds": seeds, "mc_samples": n_mc, "alpha_env": alpha_env,
                   "alpha_vert": alpha_vert, "sigma_mm": SIGMA_MM, "err_thr_mm": ERR_THR_MM,
                   "example_case": example, "minutes": (time.time() - t0) / 60}, f, indent=1)
    print(f"done in {(time.time() - t0) / 60:.1f} min")
