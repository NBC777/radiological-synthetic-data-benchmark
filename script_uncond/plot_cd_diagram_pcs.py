#!/usr/bin/env python3
"""Critical-difference diagram (Friedman-Nemenyi) for fold-level PCS.

Usage:
    python plot_cd_diagram_pcs.py [PATH/all_runs_summary.json] [OUTPUT_PREFIX]

Defaults (from config_main.yaml): input <root_dir>/<subdirs.main>/all_runs_summary.json ;
output <root_dir>/<figures_dir>/paper/fig4_diagrama_diferenca_critica_PCS.{pdf,png}

Input : all_runs_summary.json of the nine-variable benchmark (dict: model -> list of
        30 fold dictionaries with key 'PCS').
Output: <prefix>.pdf and <prefix>.png (default: fig4_diagrama_diferenca_critica_PCS).

Ranks are computed within each fold (larger PCS -> larger rank). CD = q_alpha*sqrt(k(k+1)/(6n)),
with q_0.05 = 2.569 for k = 4 (Demsar, 2006). Models whose mean ranks differ by less than CD are
joined by a horizontal bar (every maximal group is drawn).
"""
import sys, json
import paths_cfg
import numpy as np
from scipy.stats import rankdata
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_P = paths_cfg.load_paths()
_P["fig_paper"].mkdir(parents=True, exist_ok=True)
src = sys.argv[1] if len(sys.argv) > 1 else str(_P["main"] / "all_runs_summary.json")
prefix = sys.argv[2] if len(sys.argv) > 2 else str(_P["fig_paper"] / "fig4_diagrama_diferenca_critica_PCS")
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728}

d = json.load(open(src))
models = ["CTGAN", "TVAE", "WGAN-GP", "RealNVP"]
P = np.array([[e["PCS"] for e in d[m]] for m in models]).T      # folds x models
n, k = P.shape
R = np.apply_along_axis(rankdata, 1, P).mean(0)
CD = Q05[k] * np.sqrt(k * (k + 1) / (6 * n))
order = np.argsort(R)
names = [models[i] for i in order]; ranks = R[order]

# maximal groups of consecutive models with rank range < CD
groups = []
for i in range(k):
    j = i
    while j + 1 < k and ranks[j + 1] - ranks[i] < CD:
        j += 1
    if j > i and not any(g[0] <= i and g[1] >= j for g in groups):
        groups.append((i, j))

colors = {"CTGAN": "#0072B2", "TVAE": "#D55E00", "WGAN-GP": "#009E73", "RealNVP": "#CC79A7"}
plt.rcParams.update({"font.size": 10, "font.family": "serif"})
fig, ax = plt.subplots(figsize=(7.0, 2.9))
ax.set_xlim(0.8, 4.2); ax.set_ylim(-1.9, 1.25); ax.axis("off")
ax.plot([1, 4], [0, 0], color="k", lw=1.2)
for t in range(1, 5):
    ax.plot([t, t], [0, 0.08], color="k", lw=1.2); ax.text(t, 0.17, str(t), ha="center", va="bottom")
ax.text(1.0, 0.95, "CD = %.3f" % CD, ha="left", va="bottom", fontsize=9)
ax.plot([1, 1 + CD], [0.9, 0.9], color="k", lw=2)
for x in (1, 1 + CD):
    ax.plot([x, x], [0.85, 0.95], color="k", lw=1.2)
for g, (i, j) in enumerate(groups):
    y = -0.28 - 0.14 * g
    ax.plot([ranks[i] - 0.02, ranks[j] + 0.02], [y, y], color="0.25", lw=3.2, solid_capstyle="round")
# labels: alternate below, stacked to avoid overlap
ys = [-0.95, -1.35, -0.95, -1.35] if k == 4 else [-1.0] * k
for idx, (nm, r) in enumerate(zip(names, ranks)):
    ax.plot([r, r], [0, -0.12], color=colors[nm], lw=2)
    ax.plot([r, r], [-0.12, ys[idx] + 0.28], color=colors[nm], lw=0.8, ls=":")
    ax.text(r, ys[idx], "%s\n(rank = %.2f)" % (nm, r), ha="center", va="top", color=colors[nm], fontsize=9.5)
fig.tight_layout()
fig.savefig(prefix + ".pdf"); fig.savefig(prefix + ".png", dpi=300)
print("n=%d k=%d CD=%.3f" % (n, k, CD)); print(list(zip(names, ranks.round(3)))); print("groups:", [(names[i], names[j]) for i, j in groups])
