"""
Script for generating publication-ready plots and evaluation metrics
from synthetic data. Loads real data and synthetic data from CTGAN,
TVAE, and WGAN-GP models, then generates all visualization plots
and saves metrics.

Uso:
    python plot_results.py
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# ============================================================
# IMPORTS PARA MÉTRICAS E VISUALIZAÇÕES
# ============================================================
from scipy.spatial.distance import cdist
from scipy.stats import ks_2samp, wasserstein_distance, gaussian_kde
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# ============================================================
# CONFIGURAÇÕES DE PATHS
# ============================================================

FOLDER_DATA = '/home/laasc/NancyB_linux/testes_gan/Data/'
FOLDER_RESULTS = '/home/laasc/NancyB_linux/testes_gan/script_group_A/'

# Diretório dos dados sintéticos (após inferência)
FOLDER_TABELA = os.path.join(FOLDER_RESULTS, 'outputs_grupo_A_2', 'run_01', 'inference')

# Caminhos específicos por modelo - CORRIGIDO: WGAN-GP com underline
MODEL_PATHS = {
    "CTGAN": os.path.join(FOLDER_TABELA, "sintetico_ctgan.csv"),
    "TVAE": os.path.join(FOLDER_TABELA, "sintetico_tvae.csv"),
    "WGAN-GP": os.path.join(FOLDER_TABELA, "sintetico_wgan_gp.csv")  # ← underline
}

# Diretório de saída para os plots
OUTPUT_DIR = os.path.join(FOLDER_RESULTS, 'outputs_grupo_A_2', 'run_01', 'PLOTS_BEST_MODELS')

# Configurações gerais
SEED = 42
TSNE_OK = True
SAVE_DPI = 300  # Para publicação

# Limites regulatórios
UNSCEAR_LIMITS = {"Raeq": 370.0, "IG": 1.0, "IA": 1.0, "IB": 1.0}

# Colunas contínuas do dataset
CONTINUOUS_COLS = ["226Ra", "232Th", "40K", "Raeq", "Theq", "Keq", "IG", "IA", "IB"]

# Paleta de cores para publicação (amigável para daltonismo - Color Brewer)
PALETTE = {
    "Real": "#4D4D4D",  # Cinza escuro
    "CTGAN": "#377EB8",  # Azul
    "TVAE": "#E41A1C",  # Vermelho
    "WGAN-GP": "#4DAF4A"  # Verde
}

# Criar diretório de saída
os.makedirs(OUTPUT_DIR, exist_ok=True)

#===================================================
# FUNÇÕES DE MÉTRICAS
# ============================================================

def _sigma_median(X: np.ndarray, Y: np.ndarray) -> float:
    """Bandwidth RBF pela median heuristic."""
    Z = np.vstack([X, Y])
    d = cdist(Z, Z, "sqeuclidean")
    # Exclui auto-distâncias (i=j) para evitar colapso do sigma
    np.fill_diagonal(d, np.nan)
    med = np.nanmedian(d)
    return float(np.sqrt(max(med, 1e-6) / 2.0))


def mmd_rbf(X: np.ndarray, Y: np.ndarray) -> float:
    """MMD² com kernel RBF e bandwidth pela mediana (U-statistic)."""
    sigma = _sigma_median(X, Y)
    gamma = 1.0 / (2.0 * sigma ** 2)

    n, m = len(X), len(Y)

    Kxx = np.exp(-cdist(X, X, "sqeuclidean") * gamma)
    Kyy = np.exp(-cdist(Y, Y, "sqeuclidean") * gamma)
    Kxy = np.exp(-cdist(X, Y, "sqeuclidean") * gamma)

    # U-statistic: diagonal excluída
    np.fill_diagonal(Kxx, 0.0)
    np.fill_diagonal(Kyy, 0.0)

    term_xx = Kxx.sum() / max(n * (n - 1), 1)
    term_yy = Kyy.sum() / max(m * (m - 1), 1)
    term_xy = Kxy.mean()

    mmd2_raw = term_xx + term_yy - 2.0 * term_xy
    return float(max(mmd2_raw, 0.0))


def evaluate(df_real: pd.DataFrame, df_syn: pd.DataFrame,
             model_name: str) -> dict:
    """
    ══════════════════════════════════════════════════════════════
    MÉTRICAS PÓS-TREINAMENTO — GRUPO A
    ══════════════════════════════════════════════════════════════
    A. Marginais    : KS-test (D, p), Wasserstein W1, Δμ%, Δσ%
    B. Multivariado : MMD² (median-BW), Frobenius(ΔCorr), R²(Corr)
    C. Físico       : Δ(Ra/Th)%, Δ(IG×Raeq Pearson)
    D. ML-Efficacy  : TSTR e TRTS (GBM → IG), Discriminator AUC
    """
    print(f"\n{'─' * 64}\n  AVALIAÇÃO — {model_name}\n{'─' * 64}")
    cols = [c for c in CONTINUOUS_COLS if c in df_real.columns and c in df_syn.columns]
    res = {"model": model_name}

    # ── A. Marginais ──────────────────────────────────────────────────────────
    print("\n  [A] Marginais por variável:")
    ks_r, w1_r, mu_r, sd_r = {}, {}, {}, {}
    for col in cols:
        r = df_real[col].dropna().values.astype(float)
        s = df_syn[col].dropna().values.astype(float)
        D, p = ks_2samp(r, s)
        w1 = wasserstein_distance(r, s)
        dmu = abs(r.mean() - s.mean()) / (abs(r.mean()) + 1e-9) * 100
        dsd = abs(r.std() - s.std()) / (abs(r.std()) + 1e-9) * 100
        flag = "✓" if p > 0.05 else "✗"
        print(f"    {col:8s}  KS={D:.4f}(p={p:.3f}){flag}  "
              f"W1={w1:8.4f}  Δμ={dmu:5.1f}%  Δσ={dsd:5.1f}%")
        ks_r[col] = {"D": round(D, 4), "p": round(p, 4)}
        w1_r[col] = round(w1, 4)
        mu_r[col] = round(dmu, 2)
        sd_r[col] = round(dsd, 2)

    res.update({"ks": ks_r, "w1": w1_r, "mean_err": mu_r, "std_err": sd_r,
                "ks_mean": round(float(np.mean([v["D"] for v in ks_r.values()])), 4),
                "w1_mean": round(float(np.mean(list(w1_r.values()))), 4),
                "ks_pass_pct": round(sum(v["p"] > 0.05 for v in ks_r.values()) / len(ks_r) * 100, 1)})

    # ── B. Multivariado ───────────────────────────────────────────────────────
    print("\n  [B] Estrutura multivariada:")
    nm = min(300, len(df_real), len(df_syn))
    mmd = mmd_rbf(df_real[cols].values[:nm].astype(float),
                  df_syn[cols].values[:nm].astype(float))
    Cr = df_real[cols].corr().values
    Cs = df_syn[cols].corr().values
    frob = float(np.linalg.norm(Cr - Cs, "fro"))
    r2c = float(np.corrcoef(Cr.flatten(), Cs.flatten())[0, 1] ** 2)
    print(f"    MMD²={mmd:.6f}  Frobenius(ΔCorr)={frob:.4f}  R²(Corr)={r2c:.4f}")
    res.update({"mmd": round(mmd, 6), "frob_corr": round(frob, 4), "r2_corr": round(r2c, 4)})

    # ── C. Qualidade física (domínio) ─────────────────────────────────────────
    print("\n  [C] Qualidade física (domínio):")
    if "226Ra" in cols and "232Th" in cols:
        rr = df_real["226Ra"].mean() / (df_real["232Th"].mean() + 1e-9)
        rs = df_syn["226Ra"].mean() / (df_syn["232Th"].mean() + 1e-9)
        dp = abs(rr - rs) / (abs(rr) + 1e-9) * 100
        print(f"    Razão Ra/Th   real={rr:.4f}  sint={rs:.4f}  Δ={dp:.1f}%")
        res["ratio_RaTh_delta_pct"] = round(dp, 2)

    if "IG" in cols and "Raeq" in cols:
        cr = df_real[["IG", "Raeq"]].corr().iloc[0, 1]
        cs = df_syn[["IG", "Raeq"]].corr().iloc[0, 1]
        print(f"    Corr(IG,Raeq) real={float(cr):.4f}  sint={float(cs):.4f}")
        res.update({"corr_IG_Raeq_real": round(float(cr), 4),
                    "corr_IG_Raeq_syn": round(float(cs), 4)})

    # ── D. ML-Efficacy ────────────────────────────────────────────────────────
    print("\n  [D] ML-Efficacy (target = IG):")
    target = "IG"
    feats = [c for c in cols if c != target]
    if target in df_syn.columns and target in df_real.columns:
        gbm = GradientBoostingRegressor(n_estimators=200, max_depth=4,
                                        learning_rate=0.05, random_state=SEED)
        # TSTR: treina em sintético, testa em real
        gbm.fit(df_syn[feats], df_syn[target])
        yp = gbm.predict(df_real[feats])
        r2t = float(r2_score(df_real[target], yp))
        rmse = float(np.sqrt(mean_squared_error(df_real[target], yp)))

        # TRTS: treina em real, testa em sintético (baseline)
        gbm.fit(df_real[feats], df_real[target])
        r2tr = float(r2_score(df_syn[target], gbm.predict(df_syn[feats])))

        print(f"    TSTR R²={r2t:.4f}  RMSE={rmse:.4f}  "
              f"(TRTS-baseline R²={r2tr:.4f})")
        res.update({"tstr_r2": round(r2t, 4), "tstr_rmse": round(rmse, 4),
                    "trts_r2": round(r2tr, 4)})

    # Discriminator AUC: RFC distingue real vs. sintético?
    Xd = np.vstack([df_real[cols].values.astype(float),
                    df_syn[cols].values.astype(float)])
    yd = np.array([0] * len(df_real) + [1] * len(df_syn))
    cv = min(5, len(df_real) // 3)
    if cv >= 2:
        aucs = cross_val_score(
            RandomForestClassifier(100, random_state=SEED),
            Xd, yd,
            cv=StratifiedKFold(cv, shuffle=True, random_state=SEED),
            scoring="roc_auc"
        )
        auc = float(aucs.mean())
        status = "✓ indistinguível" if auc < 0.65 else "✗ separável"
        print(f"    Discriminator AUC={auc:.4f}  [{status}]")
        res["discriminator_auc"] = round(auc, 4)

    return res


# ============================================================
# FUNÇÕES DE VISUALIZAÇÃO
# ============================================================

def plot_histogramas(df_real: pd.DataFrame, synth_dict: dict):
    """Grid (n_rows=modelos+1) × (n_cols=variáveis) com hist+KDE."""
    plot_cols = CONTINUOUS_COLS
    todos = [("Real", df_real, PAL_REAL)] + \
            [(n, d, c) for (n, d), c in zip(synth_dict.items(), PAL_MODELS)]
    nr, nc = len(todos), len(plot_cols)

    fig, axes = plt.subplots(nr, nc, figsize=(2.8 * nc, 2.5 * nr),
                             constrained_layout=True)
    if nr == 1:
        axes = axes[np.newaxis, :]
    if nc == 1:
        axes = axes[:, np.newaxis]

    for i, (nome, df, cor) in enumerate(todos):
        for j, col in enumerate(plot_cols):
            ax = axes[i, j]
            vals = df[col].dropna().values.astype(float) if col in df.columns else np.array([])
            if len(vals):
                ax.hist(vals, bins=20, color=cor, alpha=0.70,
                        edgecolor="white", density=True, linewidth=0.4)
                try:
                    from scipy.stats import gaussian_kde
                    kde = gaussian_kde(vals, bw_method="scott")
                    xg = np.linspace(vals.min(), vals.max(), 200)
                    ax.plot(xg, kde(xg), color=cor, lw=1.5, alpha=0.9)
                except Exception:
                    pass
            ax.set_title(f"{col}\n{nome}", fontsize=7, pad=2)
            ax.tick_params(labelsize=6)
            ax.spines[["top", "right"]].set_visible(False)

    p = os.path.join(OUTPUT_DIR, "dist_histogramas.png")
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Histogramas: {p}")


def plot_violins(df_real: pd.DataFrame, synth_dict: dict):
    """Violins comparando distribuições: uma figura por variável de interesse."""
    key_cols = ["226Ra", "232Th", "40K", "Raeq", "IG", "IA", "IB"]
    key_cols = [c for c in key_cols if c in df_real.columns]

    todos = {"Real": df_real, **synth_dict}
    nomes = list(todos.keys())
    cores = dict(zip(nomes, [PAL_REAL] + PAL_MODELS[:len(synth_dict)]))

    fig, axes = plt.subplots(1, len(key_cols),
                             figsize=(2.8 * len(key_cols), 5),
                             constrained_layout=True)
    if len(key_cols) == 1:
        axes = [axes]

    for ax, col in zip(axes, key_cols):
        data_list = [todos[n][col].dropna().values.astype(float) for n in nomes
                     if col in todos[n].columns]
        parts = ax.violinplot(data_list, positions=range(len(nomes)),
                              showmedians=True, showextrema=True)
        for pc, nm in zip(parts["bodies"], nomes):
            pc.set_facecolor(cores[nm])
            pc.set_alpha(0.70)
        for key in ["cmedians", "cmins", "cmaxes", "cbars"]:
            if key in parts:
                parts[key].set_color("#333333")
                parts[key].set_linewidth(0.9)
        ax.set_xticks(range(len(nomes)))
        ax.set_xticklabels(nomes, rotation=35, ha="right", fontsize=8)
        ax.set_title(col, fontsize=9)
        ax.grid(axis="y", lw=0.3, alpha=0.4)
        ax.spines[["top", "right"]].set_visible(False)

    p = os.path.join(OUTPUT_DIR, "violins_por_modelo.png")
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Violins: {p}")


def plot_corr_heatmaps(df_real: pd.DataFrame, synth_dict: dict):
    """Row 1: correlation matrices (each synthetic model)
       Row 2: differential maps (Synthetic − Real)"""

    synthetic_dict = {k: v for k, v in synth_dict.items() if k != "Real"}
    nomes = list(synthetic_dict.keys())
    n = len(nomes)
    cols = [c for c in CONTINUOUS_COLS if c in df_real.columns]

    fig, axes = plt.subplots(2, n, figsize=(4.8 * n, 9),
                             constrained_layout=True)
    if n == 1:
        axes = axes.reshape(2, 1)

    Cr = df_real[cols].corr().values

    for j, nome in enumerate(nomes):
        df_ = synthetic_dict[nome]
        c_ = [c for c in cols if c in df_.columns]
        C = df_[c_].corr().values

        # Row 0: absolute correlation matrix
        ax0 = axes[0, j]
        mask = np.triu(np.ones_like(C, dtype=bool), k=1)
        sns.heatmap(pd.DataFrame(C, index=c_, columns=c_),
                    ax=ax0, annot=True, fmt=".2f", cmap="coolwarm",
                    vmin=-1, vmax=1, linewidths=0.4,
                    annot_kws={"size": 6.5}, mask=mask,
                    square=True, cbar=False)
        ax0.set_title(f"{nome}", fontsize=10)
        ax0.tick_params(labelsize=7)

        # Row 1: difference
        ax1 = axes[1, j]
        diff = C - Cr
        sns.heatmap(pd.DataFrame(diff, index=c_, columns=c_),
                    ax=ax1, annot=True, fmt="+.2f", cmap="RdBu_r",
                    vmin=-0.5, vmax=0.5, linewidths=0.4,
                    annot_kws={"size": 6.5},
                    square=True, cbar=(j == n - 1))
        ax1.set_title(f"Δ ({nome} − Real)", fontsize=9)
        ax1.tick_params(labelsize=7)

    p = os.path.join(OUTPUT_DIR, "corr_heatmaps.png")
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Correlation heatmaps: {p}")


def plot_pca_tsne(df_real: pd.DataFrame, synth_dict: dict):
    """Espaço latente 2D via PCA e t-SNE."""
    cols = [c for c in CONTINUOUS_COLS if c in df_real.columns]
    pca = PCA(n_components=2, random_state=SEED)
    Zr_p = pca.fit_transform(df_real[cols].values.astype(float))
    ev = pca.explained_variance_ratio_

    models = list(synth_dict.keys())
    n_m = len(models)

    n_rows = 2 if TSNE_OK else 1
    fig, axes = plt.subplots(n_rows, n_m,
                             figsize=(4.8 * n_m, 4.5 * n_rows),
                             constrained_layout=True)
    if n_m == 1:
        axes = axes[:, np.newaxis] if n_rows > 1 else axes[np.newaxis, np.newaxis]
    elif n_rows == 1:
        axes = axes[np.newaxis, :]

    for j, (nome, df_s) in enumerate(synth_dict.items()):
        cor = PAL_MODELS[j % len(PAL_MODELS)]
        c_s = [c for c in cols if c in df_s.columns]
        Xs = df_s[c_s].values.astype(float)

        # PCA
        Zs_p = pca.transform(Xs)
        ax = axes[0, j]
        ax.scatter(Zr_p[:, 0], Zr_p[:, 1], c=PAL_REAL, s=28, alpha=0.65,
                   label="Real", edgecolors="white", lw=0.3, zorder=3)
        ax.scatter(Zs_p[:, 0], Zs_p[:, 1], c=cor, s=28, alpha=0.60,
                   label=nome, edgecolors="white", lw=0.3, zorder=2)
        ax.set_xlabel(f"PC1 ({ev[0] * 100:.1f}%)", fontsize=9)
        ax.set_ylabel(f"PC2 ({ev[1] * 100:.1f}%)", fontsize=9)
        ax.set_title(f"PCA — Real vs. {nome}", fontsize=10)
        ax.legend(fontsize=8, markerscale=1.2)
        ax.grid(lw=0.3, alpha=0.4)
        ax.spines[["top", "right"]].set_visible(False)

        # t-SNE
        if TSNE_OK:
            n_tsne = min(200, len(df_real), len(df_s))
            Xall = np.vstack([df_real[cols].values[:n_tsne].astype(float),
                              Xs[:n_tsne]])
            labels = np.array([0] * n_tsne + [1] * n_tsne)
            perp = min(30, n_tsne // 3)
            Z_tsne = TSNE(n_components=2, perplexity=perp,
                          random_state=SEED, max_iter=1000).fit_transform(Xall)

            ax2 = axes[1, j]
            ax2.scatter(Z_tsne[labels == 0, 0], Z_tsne[labels == 0, 1],
                        c=PAL_REAL, s=28, alpha=0.65,
                        label="Real", edgecolors="white", lw=0.3)
            ax2.scatter(Z_tsne[labels == 1, 0], Z_tsne[labels == 1, 1],
                        c=cor, s=28, alpha=0.60,
                        label=nome, edgecolors="white", lw=0.3)
            ax2.set_xlabel("t-SNE 1", fontsize=9)
            ax2.set_ylabel("t-SNE 2", fontsize=9)
            ax2.set_title(f"t-SNE — Real vs. {nome}", fontsize=10)
            ax2.legend(fontsize=8)
            ax2.grid(lw=0.3, alpha=0.4)
            ax2.spines[["top", "right"]].set_visible(False)

    p = os.path.join(OUTPUT_DIR, "pca_tsne_scatter.png")
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] PCA/t-SNE: {p}")


def plot_scatter_fisico(df_real: pd.DataFrame, synth_dict: dict):
    """Dois pares de scatters por modelo: Ra vs Th e IG vs Raeq."""
    pares = [("226Ra", "232Th"), ("IG", "Raeq")]
    labels = ["²²⁶Ra (Bq/kg)", "²³²Th (Bq/kg)", "Iγ (adim.)", "Raeq (Bq/kg)"]
    models = list(synth_dict.keys())

    for (cx, cy), (lx, ly) in zip(pares, [labels[:2], labels[2:]]):
        if cx not in df_real.columns or cy not in df_real.columns:
            continue
        fig, axes = plt.subplots(1, len(models) + 1,
                                 figsize=(4.5 * (len(models) + 1), 4.2),
                                 constrained_layout=True)
        # Real
        axes[0].scatter(df_real[cx], df_real[cy],
                        c=PAL_REAL, s=35, alpha=0.75,
                        edgecolors="white", lw=0.3)
        axes[0].set_xlabel(lx, fontsize=9)
        axes[0].set_ylabel(ly, fontsize=9)
        axes[0].set_title("Real", fontsize=10)
        axes[0].grid(lw=0.3, alpha=0.4)
        axes[0].spines[["top", "right"]].set_visible(False)

        for k, (nome, df_s) in enumerate(synth_dict.items()):
            cor = PAL_MODELS[k % len(PAL_MODELS)]
            ax = axes[k + 1]
            if cx in df_s.columns and cy in df_s.columns:
                ax.scatter(df_real[cx], df_real[cy],
                           c=PAL_REAL, s=22, alpha=0.40,
                           edgecolors="white", lw=0.2, label="Real", zorder=1)
                ax.scatter(df_s[cx], df_s[cy],
                           c=cor, s=28, alpha=0.65,
                           edgecolors="white", lw=0.3, label=nome, zorder=2)
            ax.set_xlabel(lx, fontsize=9)
            ax.set_ylabel(ly, fontsize=9)
            ax.set_title(nome, fontsize=10)
            ax.legend(fontsize=8)
            ax.grid(lw=0.3, alpha=0.4)
            ax.spines[["top", "right"]].set_visible(False)

        safe_name = f"scatter_{cx.replace('226', 'Ra').replace('232', 'Th')}_{cy}.png"
        p = os.path.join(OUTPUT_DIR, safe_name)
        plt.savefig(p, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[Plot] Scatter {cx}x{cy}: {p}")


def plot_indices_unscear(df_real: pd.DataFrame, synth_dict: dict):
    """Box-plots dos índices (Raeq, IG, IA, IB) com linha de limite UNSCEAR."""
    idx_cols = [c for c in ["Raeq", "IG", "IA", "IB"] if c in df_real.columns]
    if not idx_cols:
        return

    todos = {"Real": df_real, **synth_dict}
    nomes = list(todos.keys())
    n_idx = len(idx_cols)

    fig, axes = plt.subplots(1, n_idx, figsize=(4.5 * n_idx, 5),
                             constrained_layout=True)
    if n_idx == 1:
        axes = [axes]

    cores_box = dict(zip(nomes, [PAL_REAL] + PAL_MODELS[:len(synth_dict)]))

    for ax, col in zip(axes, idx_cols):
        data_list = []
        tick_labs = []
        for nome in nomes:
            if col in todos[nome].columns:
                data_list.append(todos[nome][col].dropna().values.astype(float))
                tick_labs.append(nome)

        bp = ax.boxplot(data_list, patch_artist=True, notch=False,
                        widths=0.55, medianprops={"color": "#222", "lw": 1.5})
        for patch, nm in zip(bp["boxes"], tick_labs):
            patch.set_facecolor(cores_box[nm])
            patch.set_alpha(0.72)

        lim = UNSCEAR_LIMITS.get(col)
        if lim is not None:
            ax.axhline(lim, color="crimson", lw=1.5, ls="--", alpha=0.85,
                       label=f"Limite = {lim}")
            ax.legend(fontsize=8)

        ax.set_xticks(range(1, len(tick_labs) + 1))
        ax.set_xticklabels(tick_labs, rotation=30, ha="right", fontsize=8)
        ax.set_title(col, fontsize=10)
        ax.set_ylabel("Valor", fontsize=9)
        ax.grid(axis="y", lw=0.3, alpha=0.4)
        ax.spines[["top", "right"]].set_visible(False)

    p = os.path.join(OUTPUT_DIR, "indices_unscear.png")
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Índices UNSCEAR: {p}")


def plot_pairplot_fisico(df_real: pd.DataFrame, synth_dict: dict):
    """Pairplot de ²²⁶Ra, ²³²Th, ⁴⁰K, Raeq sobrepostos."""
    pair_cols = [c for c in ["226Ra", "232Th", "40K", "Raeq"] if c in df_real.columns]
    if len(pair_cols) < 2:
        return

    frames = []
    for nome, df_ in {"Real": df_real, **synth_dict}.items():
        sub = df_[[c for c in pair_cols if c in df_.columns]].copy()
        sub["Fonte"] = nome
        frames.append(sub)
    df_all = pd.concat(frames, ignore_index=True)

    pal_pp = dict(zip(["Real"] + list(synth_dict.keys()),
                      [PAL_REAL] + PAL_MODELS[:len(synth_dict)]))

    g = sns.pairplot(df_all, hue="Fonte", vars=pair_cols,
                     palette=pal_pp, plot_kws={"alpha": 0.55, "s": 18,
                                               "edgecolor": "white",
                                               "linewidth": 0.2},
                     diag_kind="kde")
    p = os.path.join(OUTPUT_DIR, "pairplot_fisico.png")
    g.figure.savefig(p, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"[Plot] Pairplot físico: {p}")


def plot_radar(all_results: list):
    """Gráfico radar: 6 métricas normalizadas → [0,1] onde 1 = melhor."""
    labels = ["KS (↓)", "W1 (↓)", "MMD² (↓)", "Frob (↓)", "TSTR R² (↑)", "Disc AUC→0.5"]
    N = len(labels)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"polar": True})
    cores = PAL_MODELS.copy()

    for res, cor in zip(all_results, cores):
        model_name = res.get("model", "Unknown")

        ks_val = res.get("ks_mean", 1.0) or 1.0
        w1_val = res.get("w1_mean", 1.0) or 1.0
        mmd_val = res.get("mmd", 1.0) or 1.0
        frob_val = res.get("frob_corr", 8.0) or 8.0
        tstr_val = res.get("tstr_r2", 0.0) or 0.0
        disc_val = res.get("discriminator_auc", 0.5) or 0.5

        # Normalização
        norm_ks = max(0.0, min(1.0, 1.0 - ks_val))
        norm_w1 = max(0.0, min(1.0, 1.0 / (1.0 + w1_val)))
        norm_mmd = max(0.0, min(1.0, 1.0 / (1.0 + mmd_val * 100)))
        norm_frob = max(0.0, min(1.0, 1.0 / (1.0 + frob_val / 2.0)))
        norm_tstr = max(0.0, min(1.0, tstr_val))
        norm_disc = max(0.0, min(1.0, 1.0 - abs(disc_val - 0.5) * 2))

        values = [norm_ks, norm_w1, norm_mmd, norm_frob, norm_tstr, norm_disc]
        values += values[:1]

        ax.plot(angles, values, "o-", lw=1.8, color=cor,
                label=model_name, alpha=0.85)
        ax.fill(angles, values, alpha=0.10, color=cor)

    ax.set_thetagrids(np.degrees(angles[:-1]), labels, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_yticklabels([f"{i / 2:.0f}" for i in range(0, 3)], fontsize=7)
    ax.set_ylabel("Score normalizado", fontsize=8, labelpad=10)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=9)
    ax.grid(lw=0.5, alpha=0.3)

    p = os.path.join(OUTPUT_DIR, "metricas_radar.png")
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Radar: {p}")


def plot_w1_bars(all_results: list):
    """Barras agrupadas: Wasserstein W1 por variável × modelo."""
    models = [r["model"] for r in all_results]
    W1mat = np.array([[r.get("w1", {}).get(c, 0) for c in CONTINUOUS_COLS]
                      for r in all_results])
    x = np.arange(len(CONTINUOUS_COLS))
    width = 0.8 / max(len(models), 1)

    fig, ax = plt.subplots(figsize=(13, 4.5))
    for i, (m, cor) in enumerate(zip(models, PAL_MODELS[:len(models)])):
        offset = (i - len(models) / 2 + 0.5) * width
        ax.bar(x + offset, W1mat[i], width,
               label=m, color=cor, alpha=0.82, edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels(CONTINUOUS_COLS, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Wasserstein W1", fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(axis="y", lw=0.35, alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    p = os.path.join(OUTPUT_DIR, "w1_barchart.png")
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] W1 barras: {p}")


def plot_w1_bars_normalized(all_results: list, df_real: pd.DataFrame):
    """Barras com W1 normalizado pela escala da variável."""
    scales = {col: df_real[col].max() - df_real[col].min() for col in CONTINUOUS_COLS}

    models = [r["model"] for r in all_results]
    W1_normalized = []
    for r in all_results:
        row = []
        for col in CONTINUOUS_COLS:
            w1_abs = r.get("w1", {}).get(col, 0)
            scale = scales[col]
            w1_norm = w1_abs / scale if scale > 0 else 0
            row.append(round(w1_norm, 4))
        W1_normalized.append(row)

    W1mat = np.array(W1_normalized)

    fig, ax = plt.subplots(figsize=(15, 6))
    x = np.arange(len(CONTINUOUS_COLS))
    width = 0.8 / len(models)

    for i, (m, cor) in enumerate(zip(models, PAL_MODELS[:len(models)])):
        offset = (i - len(models) / 2 + 0.5) * width
        bars = ax.bar(x + offset, W1mat[i], width, label=m, color=cor, alpha=0.75,
                      edgecolor='black', linewidth=0.8)

        for bar, value in zip(bars, W1mat[i]):
            y_pos = bar.get_height() + 0.008
            if value < 0.05:
                text_color = '#2e7d32'
            elif value < 0.10:
                text_color = '#558b2f'
            elif value < 0.15:
                text_color = '#f9a825'
            else:
                text_color = '#c62828'
            ax.text(bar.get_x() + bar.get_width() / 2, y_pos,
                    f'{value:.3f}', ha='center', va='bottom',
                    fontsize=8, fontweight='bold', color=text_color,
                    bbox=dict(boxstyle='round,pad=0.1', facecolor='white', alpha=0.7))

    ax.set_xticks(x)
    ax.set_xticklabels(CONTINUOUS_COLS, rotation=45, ha='right', fontsize=10)
    ax.set_ylabel('Normalized Wasserstein W1 (relative error)', fontsize=11)
    ax.legend(fontsize=10, loc='upper right')
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_ylim(0, 0.25)
    ax.axhline(y=0.1, color='gray', linestyle=':', alpha=0.5, label='10% error threshold')
    ax.spines[['top', 'right']].set_visible(False)

    plt.tight_layout()
    p = os.path.join(OUTPUT_DIR, "w1_barchart_normalized.png")
    plt.savefig(p, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Plot] W1 barras normalizadas: {p}")


def save_metrics_csv(all_results: list):
    """Tabela-resumo de métricas."""
    if not all_results:
        print("[AVISO] Nenhum resultado para salvar")
        return

    rows = []
    for r in all_results:
        rows.append({
            "Modelo": r.get("model", "Unknown"),
            "KS_médio": r.get("ks_mean", "—"),
            "KS_pass_%": r.get("ks_pass_pct", "—"),
            "W1_médio": r.get("w1_mean", "—"),
            "MMD²": r.get("mmd", "—"),
            "Frob(ΔCorr)": r.get("frob_corr", "—"),
            "R²(Corr)": r.get("r2_corr", "—"),
            "TSTR_R²(IG)": r.get("tstr_r2", "—"),
            "TSTR_RMSE(IG)": r.get("tstr_rmse", "—"),
            "TRTS_R²(IG)": r.get("trts_r2", "—"),
            "Disc_AUC": r.get("discriminator_auc", "—"),
            "Δ(Ra/Th)_%": r.get("ratio_RaTh_delta_pct", "—"),
        })

    df_m = pd.DataFrame(rows)
    print("\n" + "=" * 80)
    print("  RESUMO FINAL — GRUPO A")
    print("=" * 80)
    print(df_m.to_string(index=False))
    print("=" * 80)

    p = os.path.join(OUTPUT_DIR, "metricas_grupo_A.csv")
    df_m.to_csv(p, index=False)
    print(f"\n[CSV] Métricas: {p}")


def plot_all_comparisons(df_real: pd.DataFrame, synth_dict: dict):
    """Wrapper que executa todas as visualizações."""
    print("\n" + "=" * 60)
    print("  GERANDO VISUALIZAÇÕES COMPARATIVAS")
    print("=" * 60)

    plot_violins(df_real, synth_dict)
    plot_corr_heatmaps(df_real, synth_dict)
    plot_pca_tsne(df_real, synth_dict)
    plot_scatter_fisico(df_real, synth_dict)
    plot_indices_unscear(df_real, synth_dict)
    plot_pairplot_fisico(df_real, synth_dict)

    print("\n✅ Todas as visualizações geradas com sucesso!")


# ============================================================
# FUNÇÕES DE CARREGAMENTO DE DADOS
# ============================================================

def load_real_data():
    """Load real data from CSV file."""
    csv_path = os.path.join(FOLDER_DATA, 'Tabela_clean_radionuclideus.csv')

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Real data not found: {csv_path}")

    df = pd.read_csv(csv_path)
    print(f"[INFO] Real data loaded: {df.shape[0]} samples × {df.shape[1]} columns")

    # Remove categorical columns if present
    categorical_cols = ['Material', 'Samples']
    cols_to_remove = [c for c in categorical_cols if c in df.columns]
    if cols_to_remove:
        df = df.drop(columns=cols_to_remove)
        print(f"[INFO] Removed categorical columns: {cols_to_remove}")

    # Ensure only continuous columns are kept
    df = df[CONTINUOUS_COLS]
    print(f"[INFO] Continuous columns: {list(df.columns)}")

    return df

def load_synthetic_data():
    """Load synthetic data from all models using MODEL_PATHS."""
    synth_dict = {}

    for model_name, filepath in MODEL_PATHS.items():
        if not os.path.exists(filepath):
            print(f"[WARNING] Synthetic data for {model_name} not found: {filepath}")
            continue

        print(f"[INFO] Loading {model_name} from: {filepath}")
        df = pd.read_csv(filepath)

        # Ensure only continuous columns are kept
        available_cols = [c for c in CONTINUOUS_COLS if c in df.columns]
        if len(available_cols) != len(CONTINUOUS_COLS):
            missing = set(CONTINUOUS_COLS) - set(available_cols)
            print(f"[WARNING] {model_name} missing columns: {missing}")

        df = df[available_cols]
        synth_dict[model_name] = df
        print(f"[INFO] {model_name} synthetic data loaded: {df.shape}")

    return synth_dict

def create_model_directories():
    """Create subdirectories for each model's results."""
    model_dirs = {}
    for model_name in MODEL_PATHS.keys():  # ← Mudar de MODELS para MODEL_PATHS
        model_dir = os.path.join(OUTPUT_DIR, model_name)
        os.makedirs(model_dir, exist_ok=True)
        model_dirs[model_name] = model_dir
    return model_dirs

# ============================================================
# MAIN FUNCTION
# ============================================================

def main():
    """Main function to load data and generate all plots."""
    print("\n" + "=" * 70)
    print("  EVALUATION OF SYNTHETIC DATA - CTGAN, TVAE, WGAN-GP")
    print("=" * 70)
    print(f"  Real data path: {FOLDER_DATA}")
    print(f"  Synthetic data path: {FOLDER_TABELA}")
    print(f"  Output directory: {OUTPUT_DIR}")
    print("=" * 70 + "\n")

    # 1. LOAD DATA
    print("[STEP 1] Loading data...")
    df_real = load_real_data()
    synth_dict = load_synthetic_data()

    if not synth_dict:
        print("[ERROR] No synthetic data loaded. Exiting.")
        sys.exit(1)

    print(f"\n[INFO] Loaded {len(synth_dict)} synthetic models: {list(synth_dict.keys())}")

    # 2. CREATE OUTPUT DIRECTORIES
    print("\n[STEP 2] Creating output directories...")
    model_dirs = create_model_directories()
    print(f"[INFO] Output directory: {OUTPUT_DIR}")

    # 3. EVALUATE MODELS
    print("\n[STEP 3] Evaluating models...")
    all_results = []

    for model_name, df_syn in synth_dict.items():
        print(f"\n  Evaluating {model_name}...")
        try:
            result = evaluate(df_real, df_syn, model_name)
            result["model"] = model_name
            all_results.append(result)

            result_df = pd.DataFrame([result])
            result_df.to_csv(os.path.join(model_dirs[model_name], f"{model_name}_metrics.csv"),
                             index=False)
            print(f"     {model_name} evaluation complete")
        except Exception as e:
            print(f"     {model_name} evaluation failed: {e}")

    # 4. GENERATE PLOTS
    print("\n[STEP 4] Generating plots...")

    try:
        print("\n  Generating histogram plots...")
        plot_histogramas(df_real, synth_dict)

        print("\n  Generating violin plots...")
        plot_violins(df_real, synth_dict)

        print("\n  Generating correlation heatmaps...")
        plot_corr_heatmaps(df_real, synth_dict)

        print("\n  Generating PCA/t-SNE plots...")
        plot_pca_tsne(df_real, synth_dict)

        print("\n  Generating physical scatter plots...")
        plot_scatter_fisico(df_real, synth_dict)

        print("\n  Generating UNSCEAR index plots...")
        plot_indices_unscear(df_real, synth_dict)

        print("\n  Generating physical pairplot...")
        plot_pairplot_fisico(df_real, synth_dict)

        print("\n  Generating W1 bar charts...")
        plot_w1_bars(all_results)

        print("\n  Generating normalized W1 bar charts...")
        plot_w1_bars_normalized(all_results, df_real)

        print("\n  Generating radar plot...")
        plot_radar(all_results)

        print("\n  Generating comprehensive comparison plots...")
        plot_all_comparisons(df_real, synth_dict)

        save_metrics_csv(all_results)

        print("\n  ✅ All plots generated successfully!")

    except Exception as e:
        print(f"\n  [ERROR] Plot generation failed: {e}")
        import traceback
        traceback.print_exc()

    # 5. SAVE AGGREGATED RESULTS
    print("\n[STEP 5] Saving aggregated results...")

    if all_results:
        df_all_metrics = pd.DataFrame(all_results)
        df_all_metrics.to_csv(os.path.join(OUTPUT_DIR, "all_models_metrics.csv"), index=False)
        print(f"[CSV] All metrics saved")

    summary_data = []
    for result in all_results:
        summary_data.append({
            "Model": result.get("model", "Unknown"),
            "KS_mean": result.get("ks_mean", "—"),
            "KS_pass_%": result.get("ks_pass_pct", "—"),
            "MMD²": result.get("mmd", "—"),
            "R²(Corr)": result.get("r2_corr", "—"),
            "Disc_AUC": result.get("discriminator_auc", "—"),
            "TSTR_R²": result.get("tstr_r2", "—"),
            "Δ(Ra/Th)_%": result.get("ratio_RaTh_delta_pct", "—"),
        })

    df_summary = pd.DataFrame(summary_data)
    df_summary.to_csv(os.path.join(OUTPUT_DIR, "model_comparison_summary.csv"), index=False)
    print(f"[CSV] Model comparison summary saved")

    # 6. SAVE SAMPLE STATISTICS
    print("\n[STEP 6] Saving sample statistics...")

    real_stats = df_real.describe().round(4)
    real_stats.to_csv(os.path.join(OUTPUT_DIR, "real_data_statistics.csv"))
    print(f"[CSV] Real data statistics saved")

    for model_name, df_syn in synth_dict.items():
        syn_stats = df_syn.describe().round(4)
        syn_stats.to_csv(os.path.join(model_dirs[model_name], f"{model_name}_statistics.csv"))
        print(f"[CSV] {model_name} statistics saved")

    # 7. FINAL SUMMARY
    print("\n" + "=" * 70)
    print("  EVALUATION COMPLETE")
    print("=" * 70)
    print(f"  Output directory: {os.path.abspath(OUTPUT_DIR)}")
    print(f"    - Plots: {OUTPUT_DIR}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()



