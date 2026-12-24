#!/usr/bin/env python3
"""Forest plot of paired differences (three-variable minus nine-variable design).

Usage:
    python plot_forest_3var_vs_9var.py [PATH/paired_differences_3var_minus_9var.csv] [OUTPUT_PREFIX]

Defaults (from config_main.yaml): input <root_dir>/<subdirs.comparison_3var>/paired_differences_3var_minus_9var.csv ;
output <root_dir>/<figures_dir>/paper/fig_forest_3var_vs_9var.{pdf,png}

Input : paired_differences_3var_minus_9var.csv written by compare_designs.py
        (columns used: metric, model, n_folds, mean_diff, t, p_holm).
Output: <prefix>.pdf and <prefix>.png (default prefix: fig_forest_3var_vs_9var).

Interval. The Nadeau-Bengio corrected statistic is t = mean_diff / SE_NB, so
SE_NB = |mean_diff / t| and the 95% interval is mean_diff +/- t_{0.975, n-1} * SE_NB,
with n = n_folds = 30 (df = 29). This interval is the one consistent with the
corrected test; the script verifies that df = n-1 reproduces the unadjusted p-value
stored in the CSV (column p_nb) and stops otherwise. The percentile-bootstrap
intervals in the manuscript tables ignore fold dependence and are narrower.
"""
import sys
import paths_cfg
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_P = paths_cfg.load_paths()
_P["fig_paper"].mkdir(parents=True, exist_ok=True)
csv = sys.argv[1] if len(sys.argv) > 1 else str(_P["comparison_3var"] / "paired_differences_3var_minus_9var.csv")
prefix = sys.argv[2] if len(sys.argv) > 2 else str(_P["fig_paper"] / "fig_forest_3var_vs_9var")

d = pd.read_csv(csv)
panels = [("mmd2_common", r"$\mathrm{MMD}^2$ (common bandwidth)"),
          ("tstr_gbr", r"TSTR $R^2$ (GBR)"),
          ("dcr_ratio", "DCR ratio")]
models = ["CTGAN", "TVAE", "WGAN-GP", "RealNVP"]
colors = {"CTGAN": "#0072B2", "TVAE": "#D55E00", "WGAN-GP": "#009E73", "RealNVP": "#CC79A7"}

# Nadeau-Bengio standard error and interval from the stored t statistic
df_t = d["n_folds"] - 1
if (d["t"] == 0).any():
    raise SystemExit("t = 0 found: SE cannot be recovered from the CSV.")
d["se_nb"] = (d["mean_diff"] / d["t"]).abs()
if "p_nb" in d.columns:                       # consistency check with the stored p-value
    err = np.abs(2 * stats.t.sf(d["t"].abs(), df_t) - d["p_nb"]).max()
    if err > 1e-8:
        raise SystemExit(f"df = n_folds - 1 does not reproduce p_nb (max error {err:.2e}).")
tcrit = stats.t.ppf(0.975, df_t)
d["lo"] = d["mean_diff"] - tcrit * d["se_nb"]
d["hi"] = d["mean_diff"] + tcrit * d["se_nb"]

plt.rcParams.update({"font.size": 9, "font.family": "serif", "mathtext.fontset": "stix",
                     "axes.linewidth": 0.8})
fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.9), sharey=True)
for ax, (key, title) in zip(axes, panels):
    sub = d[d.metric == key].set_index("model").loc[models]
    ys = list(range(len(models)))[::-1]
    for y, m in zip(ys, models):
        r = sub.loc[m]
        ax.errorbar(r.mean_diff, y, xerr=[[r.mean_diff - r.lo], [r.hi - r.mean_diff]],
                    fmt="o", color=colors[m], ms=5, capsize=3, lw=1.3)
    ax.axvline(0, color="0.3", lw=0.8, ls="--")
    xmin, xmax = min(sub.lo.min(), 0.0), max(sub.hi.max(), 0.0)
    pad = 0.06 * (xmax - xmin)
    ax.set_xlim(xmin - pad, xmax + pad + 0.42 * (xmax - xmin))   # room for the p-value labels
    for y, m in zip(ys, models):
        ax.text(1.0, y, r"$p_{\mathrm{Holm}}=%.2f$" % sub.loc[m, "p_holm"],
                transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7.5)
    ax.set_yticks(ys)
    ax.set_yticklabels(models)
    ax.set_title(title, fontsize=9.5)
    ax.set_xlabel("3-variable minus 9-variable")
    ax.tick_params(axis="y", length=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(prefix + ".pdf")
fig.savefig(prefix + ".png", dpi=300)
print("saved", prefix + ".pdf", prefix + ".png")
