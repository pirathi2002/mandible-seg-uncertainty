"""Summary tables and figures from the outputs of mandseg.evaluation."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#666666"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "savefig.dpi": 150,
                     "figure.facecolor": "white"})

SEG_COLS = ["dice", "hd95_mm", "assd_mm", "mesh_mean_err_mm", "mesh_p95_err_mm",
            "spearman_entropy", "auroc_entropy_err>1mm", "spearman_mutual_info", "auroc_mutual_info_err>1mm"]


def pm(m, s, nd):
    return f"{m:.{nd}f} ± {s:.{nd}f}"


def summarize(res: Path):
    df = pd.read_csv(res / "metrics_per_case.csv")
    t = df[df.subset == "test"]
    rows = []
    # per-seed models: average over test cases per seed, then mean +- std across seeds
    for kind, label in [("_det", "single U-Net, deterministic"), ("", "single U-Net, MC dropout (T samples)")]:
        sub = t[t.method.str.fullmatch(r"seed\d+" + kind)]
        per_seed = sub.groupby("method")[[c for c in SEG_COLS if c in sub]].mean()
        r = {"model": label, "n_seeds": len(per_seed), "aggregation": "mean ± std across seeds"}
        for c in per_seed.columns:
            if per_seed[c].notna().any():
                r[c] = pm(per_seed[c].mean(), per_seed[c].std(ddof=1) if len(per_seed) > 1 else 0, 4 if c == "dice" else 2)
        rows.append(r)
    ens = t[t.method == "ensemble"]
    r = {"model": "ensemble of seeds (MC dropout)", "n_seeds": int(t.seed[t.seed >= 0].nunique()),
         "aggregation": "mean ± std across test patients"}
    for c in SEG_COLS:
        r[c] = pm(ens[c].mean(), ens[c].std(ddof=1), 4 if c == "dice" else 2)
    rows.append(r)
    seg = pd.DataFrame(rows)
    seg.to_csv(res / "summary_segmentation.csv", index=False)

    # per-patient spread for single models too (for transparency)
    spread = t.groupby("method")[["dice", "hd95_mm", "assd_mm"]].agg(["mean", "std", "min", "max"])
    spread.to_csv(res / "summary_by_method_over_patients.csv", float_format="%.4f")

    c = pd.read_csv(res / "conformal_per_case.csv")
    with open(res / "eval_config.json") as f:
        ecfg = json.load(f)
    crow = []
    for meth, g in c.groupby("method"):
        crow.append({
            "method": meth,
            "envelope_target": 1 - ecfg["alpha_env"],
            "envelope_cov_mean": g.env_coverage.mean(), "envelope_cov_std": g.env_coverage.std(ddof=1),
            "envelope_cov_min": g.env_coverage.min(),
            "envelope_vol_ratio_mean": g.env_volume_ratio.mean(),
            "vertex_target": 1 - ecfg["alpha_vert"],
            "vertex_const_bound_mm": g.vert_q_const_mm.iloc[0],
            "vertex_cov_const_mean": g.vert_cov_const.mean(), "vertex_cov_const_min": g.vert_cov_const.min(),
            "vertex_cov_adaptive_mean": g.vert_cov_adaptive.mean(),
            "vertex_cov_adaptive_min": g.vert_cov_adaptive.min(),
            "vertex_adaptive_mean_bound_mm": g.vert_mean_bound_adaptive_mm.mean(),
            "vertex_adaptive_median_bound_mm": g.vert_median_bound_adaptive_mm.mean(),
        })
    conf = pd.DataFrame(crow)
    conf.to_csv(res / "summary_conformal.csv", index=False, float_format="%.4f")
    cond = pd.read_csv(res / "conformal_by_uncertainty_tercile.csv")
    condsum = cond.groupby(["method", "u_tercile"]).apply(
        lambda g: pd.Series({"n_vertices": g.n.sum(),
                             "mean_err_mm": np.average(g.mean_err_mm, weights=g.n),
                             "cov_const": np.average(g.cov_const, weights=g.n),
                             "cov_adaptive": np.average(g.cov_adaptive, weights=g.n),
                             "mean_bound_adaptive_mm": np.average(g.mean_bound_adaptive_mm, weights=g.n)}),
        include_groups=False).reset_index()
    condsum.to_csv(res / "summary_conformal_by_tercile.csv", index=False, float_format="%.4f")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(seg.to_string(index=False))
        print(conf.to_string(index=False))
        print(condsum.to_string(index=False))
    return ecfg


def fig_training(runs: Path, res: Path):
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    cols = [BLUE, ORANGE, AQUA]
    for i, d in enumerate(sorted(runs.glob("seed*"))):
        f = d / "train_log.json"
        if not f.exists():
            continue
        log = json.load(open(f))
        ax.plot([r["iter"] for r in log], [r["val_dice"] for r in log], "-o", ms=3, lw=1.5,
                color=cols[i % 3], label=d.name)
    ax.set_xlabel("iteration")
    ax.set_ylabel("validation Dice (2 patients)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(res / "fig_training_curves.png")
    plt.close(fig)


def fig_example(runs: Path, res: Path, case: str, t_env: float, target_env: float = 0.95):
    d = np.load(runs / "eval" / f"{case}_example.npz")
    n = len(d["z"])
    fig, axes = plt.subplots(n, 3, figsize=(9.6, 2.9 * n))
    axes = np.atleast_2d(axes)
    lab_all = d["lab"]
    ys, xs = np.where(lab_all.any(0) | (d["prob"] > 0.5).any(0))
    y0, y1, x0, x1 = max(ys.min() - 15, 0), ys.max() + 15, max(xs.min() - 15, 0), xs.max() + 15
    sp = d["spacing"]
    ext = [0, (x1 - x0) * sp[2], (y1 - y0) * sp[1], 0]
    for i in range(n):
        img = np.clip(d["img"][i, y0:y1, x0:x1], -250, 1250)
        lab, prob, ent = d["lab"][i, y0:y1, x0:x1], d["prob"][i, y0:y1, x0:x1], d["entropy"][i, y0:y1, x0:x1]
        a = axes[i, 0]
        a.imshow(img, cmap="gray", extent=ext)
        a.contour(lab, [0.5], colors=BLUE, linewidths=1.2, extent=ext, origin="upper")
        a.contour(prob, [0.5], colors=ORANGE, linewidths=1.0, extent=ext, origin="upper")
        a.set_title(f"z={int(d['z'][i])}: reference (blue), prediction (orange)", fontsize=7.5)
        a = axes[i, 1]
        im = a.imshow(ent, cmap="Blues", vmin=0, vmax=1, extent=ext)
        a.contour(lab, [0.5], colors=GREY, linewidths=0.6, extent=ext, origin="upper")
        a.set_title("predictive entropy (bits)", fontsize=7.5)
        fig.colorbar(im, ax=a, fraction=0.046, pad=0.02)
        a = axes[i, 2]
        a.imshow(img, cmap="gray", extent=ext)
        a.contour(prob, [t_env], colors=AQUA, linewidths=1.0, linestyles="--", extent=ext, origin="upper")
        a.contour(lab, [0.5], colors=BLUE, linewidths=1.2, extent=ext, origin="upper")
        a.set_title(f"{target_env:.0%} bone envelope, p ≥ {t_env:.3f} (dashed)", fontsize=7.5)
        for a in axes[i]:
            a.grid(False)
            a.set_xlabel("mm")
    fig.suptitle(f"Test patient {case} (ensemble)", fontsize=9)
    fig.tight_layout()
    fig.savefig(res / "fig_example_slices.png")
    plt.close(fig)


def fig_unc_vs_err(runs: Path, res: Path, method: str = "ensemble"):
    v = np.load(runs / "eval" / "vertex_data_test.npz")
    err, u = v[f"{method}__err"], v[f"{method}__u"]
    edges = np.quantile(u, np.linspace(0, 1, 11))
    b = np.clip(np.digitize(u, edges[1:-1]), 0, 9)
    mean = np.array([err[b == k].mean() for k in range(10)])
    p90 = np.array([np.percentile(err[b == k], 90) for k in range(10)])
    frac = np.array([np.mean(err[b == k] > 1.0) for k in range(10)])
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0))
    x = np.arange(1, 11)
    a = axes[0]
    a.plot(x, mean, "-o", color=BLUE, lw=2, ms=5, label="mean error")
    a.plot(x, p90, "-s", color=ORANGE, lw=2, ms=5, label="90th percentile")
    a.set_xlabel("vertex uncertainty decile (1 = lowest)")
    a.set_ylabel("surface error (mm)")
    a.set_xticks(x)
    a.legend(frameon=False)
    a = axes[1]
    a.bar(x, frac * 100, color=BLUE, width=0.75)
    a.set_xlabel("vertex uncertainty decile")
    a.set_ylabel("vertices with error > 1 mm (%)")
    a.set_xticks(x)
    df = pd.read_csv(res / "metrics_per_case.csv")
    t = df[(df.subset == "test") & df.spearman_entropy.notna()]
    meths = sorted(t.method.unique(), key=lambda m: (m == "ensemble", m))
    a = axes[2]
    for i, m in enumerate(meths):
        vals = t[t.method == m].spearman_entropy.values
        jitter = (np.random.default_rng(i).random(len(vals)) - 0.5) * 0.25
        a.scatter(np.full(len(vals), i) + jitter, vals, s=12, color=BLUE if m != "ensemble" else ORANGE,
                  alpha=0.8, linewidths=0)
        a.hlines(np.mean(vals), i - 0.3, i + 0.3, color="#191919", lw=1.5)
    a.axhline(0, color=GREY, lw=0.8)
    a.set_xticks(range(len(meths)))
    a.set_xticklabels(meths, rotation=0)
    a.set_ylabel("Spearman ρ (uncertainty vs error)")
    a.set_title("per test patient; bar = mean", fontsize=8)
    fig.suptitle(f"Does uncertainty find the bad regions? ({method}, {len(np.unique(v[f'{method}__case']))} test "
                 f"patients, {len(err):,} vertices)", fontsize=9)
    fig.tight_layout()
    fig.savefig(res / "fig_uncertainty_vs_error.png")
    plt.close(fig)


def fig_conditional(res: Path, method: str = "ensemble", target: float = 0.9):
    c = pd.read_csv(res / "summary_conformal_by_tercile.csv")
    c = c[c.method == method].set_index("u_tercile").loc[["low", "mid", "high"]]
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.2))
    x = np.arange(3)
    w = 0.36
    a = axes[0]
    a.bar(x - w / 2 - 0.01, c.cov_const * 100, w, color=BLUE, label="constant band")
    a.bar(x + w / 2 + 0.01, c.cov_adaptive * 100, w, color=ORANGE, label="uncertainty-scaled band")
    a.axhline(target * 100, color="#191919", lw=1, ls="--")
    a.text(2.45, target * 100 + 0.5, f"target {target:.0%}", ha="right", va="bottom", fontsize=8)
    a.set_xticks(x)
    a.set_xticklabels(["low", "mid", "high"])
    a.set_xlabel("vertex uncertainty tercile (cut-offs from calibration set)")
    a.set_ylabel("test coverage (%)")
    a.set_ylim(min(60, (min(c.cov_const.min(), c.cov_adaptive.min()) * 100) - 5), 101)
    a = axes[1]
    sm = pd.read_csv(res / "summary_conformal.csv").set_index("method").loc[method]
    a.bar(x - w / 2 - 0.01, [sm.vertex_const_bound_mm] * 3, w, color=BLUE, label="constant band")
    a.bar(x + w / 2 + 0.01, c.mean_bound_adaptive_mm, w, color=ORANGE, label="uncertainty-scaled band")
    a.plot(x, c.mean_err_mm, "o", color="#191919", ms=5, label="mean actual error")
    a.set_xticks(x)
    a.set_xticklabels(["low", "mid", "high"])
    a.set_xlabel("vertex uncertainty tercile")
    a.set_ylabel("error bound (mm)")
    h, lab = a.get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(res / "fig_conditional_coverage.png")
    plt.close(fig)


def _render(ax, verts, faces, vals, cmap, vmin, vmax, elev, azim):
    tri = verts[faces]
    fv = vals[faces].mean(1)
    cols = matplotlib.colormaps[cmap](np.clip((fv - vmin) / (vmax - vmin), 0, 1))
    # simple Lambert shading so the shape reads
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    e, a = np.radians(elev), np.radians(azim)
    light = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    shade = 0.55 + 0.45 * np.abs(nrm @ light)
    cols[:, :3] *= shade[:, None]
    pc = Poly3DCollection(tri, facecolors=cols, edgecolors="none", linewidths=0)
    ax.add_collection3d(pc)
    lo, hi = verts.min(0), verts.max(0)
    ctr, r = (lo + hi) / 2, (hi - lo).max() / 2
    ax.set_xlim(ctr[0] - r, ctr[0] + r)
    ax.set_ylim(ctr[1] - r, ctr[1] + r)
    ax.set_zlim(ctr[2] - r, ctr[2] + r)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()


def fig_mesh(runs: Path, res: Path, case: str):
    d = np.load(runs / "eval" / f"{case}_example.npz")
    verts, faces, err, u = d["verts"], d["faces"], d["err"], d["u"]
    fig = plt.figure(figsize=(9.5, 4.4))
    umax = np.percentile(u, 99)
    emax = max(2.0, float(np.percentile(err, 99)))
    # LPS coordinates: view from anterior-left-superior
    views = [(u, "Blues", 0, umax, "vertex uncertainty (smoothed entropy)"),
             (err, "Oranges", 0, emax, "actual surface error vs reference (mm)")]
    for i, (vals, cmap, lo, hi, title) in enumerate(views):
        ax = fig.add_subplot(1, 2, i + 1, projection="3d")
        _render(ax, verts, faces, vals, cmap, lo, hi, elev=20, azim=-60)
        ax.set_title(title, fontsize=9)
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(lo, hi))
        fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.0, shrink=0.6)
    fig.suptitle(f"Predicted mandible surface, test patient {case} ({len(verts):,} vertices, coordinates in mm)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(res / "fig_mesh_uncertainty.png")
    plt.close(fig)


def make_report(runs: Path, results: Path) -> None:
    runs, res = Path(runs), Path(results)
    ecfg = summarize(res)
    fig_training(runs, res)
    t_env = float(pd.read_csv(res / "conformal_per_case.csv").query("method == 'ensemble'").env_threshold_p.iloc[0])
    fig_example(runs, res, ecfg["example_case"], t_env, 1 - ecfg["alpha_env"])
    fig_unc_vs_err(runs, res)
    fig_conditional(res, target=1 - ecfg["alpha_vert"])
    fig_mesh(runs, res, ecfg["example_case"])
    print("tables and figures written to", res)
