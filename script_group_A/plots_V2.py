"""
Script for generating publication-ready plots and evaluation metrics
from synthetic data. Loads real data and synthetic data from CTGAN,
TVAE, and WGAN-GP models, then generates all visualization plots
and saves metrics.

Uso:
    python plots_v2.py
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
FOLDER_TABELA = os.path.join(FOLDER_RESULTS, 'outputs_group_A_final')#, 'run_01', 'inference')

# Caminhos específicos por modelo - CORRIGIDO: WGAN-GP com underline
MODEL_PATHS = {
    "CTGAN": os.path.join(FOLDER_TABELA, "run_05/sintetico_ctgan.csv"),
    "TVAE": os.path.join(FOLDER_TABELA, "run_10/sintetico_tvae.csv"),
    "WGAN-GP": os.path.join(FOLDER_TABELA, "run_02/sintetico_wgan_gp.csv")  # ← underline
}

# Diretório de saída para os plots
OUTPUT_DIR = os.path.join(FOLDER_RESULTS,  'PLOTS_run_representative')

# Configurações gerais
SEED = 42
TSNE_OK = True
SAVE_DPI = 300  # Para publicação

# Limites regulatórios
UNSCEAR_LIMITS = {"Raeq": 370.0, "IG": 1.0, "IA": 1.0, "IB": 1.0}

# Colunas contínuas do dataset
CONTINUOUS_COLS = ["226Ra", "232Th", "40K", "Raeq", "Theq", "Keq", "IG", "IA", "IB"]
# ============================================================
# CONSTANTES ADICIONAIS
# ============================================================
FR_DEFAULT = 0.20  # Fração de emanação de radônio para I_BRA (Silva 2024)

# Paleta de cores para publicação (amigável para daltonismo - Color Brewer)
PALETTE = {
    "Real": "#4D4D4D",  # Cinza escuro
    "CTGAN": "#377EB8",  # Azul
    "TVAE": "#E41A1C",  # Vermelho
    "WGAN-GP": "#4DAF4A"  # Verde
}

# Criar diretório de saída
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# FUNÇÕES DE MÉTRICAS
# ============================================================

def _sigma_median(X: np.ndarray, Y: np.ndarray) -> float:
    """Bandwidth RBF pela median heuristic (i ≠ j)."""
    Z = np.vstack([X, Y])
    d = cdist(Z, Z, "sqeuclidean")
    np.fill_diagonal(d, np.nan)  # Exclui auto-distâncias
    med = np.nanmedian(d)
    return float(np.sqrt(max(med, 1e-6) / 2.0))


def mmd_rbf(X: np.ndarray, Y: np.ndarray) -> float:
    """MMD² com kernel RBF (U-statistic)."""
    sigma = _sigma_median(X, Y)
    gamma = 1.0 / (2.0 * sigma ** 2)

    n, m = len(X), len(Y)

    Kxx = np.exp(-cdist(X, X, "sqeuclidean") * gamma)
    Kyy = np.exp(-cdist(Y, Y, "sqeuclidean") * gamma)
    Kxy = np.exp(-cdist(X, Y, "sqeuclidean") * gamma)

    np.fill_diagonal(Kxx, 0.0)
    np.fill_diagonal(Kyy, 0.0)

    term_xx = Kxx.sum() / max(n * (n - 1), 1)
    term_yy = Kyy.sum() / max(m * (m - 1), 1)
    term_xy = Kxy.mean()

    mmd2_raw = term_xx + term_yy - 2.0 * term_xy
    return float(max(mmd2_raw, 0.0))


def evaluate(df_real: pd.DataFrame, df_syn: pd.DataFrame, model_name: str) -> dict:
    """
    Avaliação completa do modelo sintético.

    Dimensões avaliadas:
    A. Marginais    : KS-test, Wasserstein W1, Δμ%, Δσ%
    B. Multivariado : MMD², Frobenius(ΔCorr), R²(Corr)
    C. Física       : Ra/Th ratio, Iγ×Raeq correlation, PCE/nPCE/GPCI/PCS
    D. ML-Efficacy  : TSTR, TRTS, Discriminator AUC
    """
    print(f"\n{'─' * 64}\n  AVALIAÇÃO — {model_name}\n{'─' * 64}")

    # Verifica se df_real e df_syn têm as colunas necessárias
    cols = [c for c in CONTINUOUS_COLS if c in df_real.columns and c in df_syn.columns]
    if not cols:
        print("  [ERRO] Nenhuma coluna em comum entre real e sintético!")
        return {"model": model_name, "error": "No common columns"}

    res = {"model": model_name}

    # ── A. Marginais ──────────────────────────────────────────────────────────
    print("\n  [A] Marginais por variável:")
    ks_r, w1_r = {}, {}
    ks_values = []
    w1_values = []
    ks_pass_count = 0

    for col in cols:
        r = df_real[col].dropna().values.astype(float)
        s = df_syn[col].dropna().values.astype(float)

        if len(r) == 0 or len(s) == 0:
            print(f"    {col:8s}  [SKIP] - no data")
            continue

        D, p = ks_2samp(r, s)
        w1 = wasserstein_distance(r, s)
        dmu = abs(r.mean() - s.mean()) / (abs(r.mean()) + 1e-9) * 100
        dsd = abs(r.std() - s.std()) / (abs(r.std()) + 1e-9) * 100
        flag = "✓" if p > 0.05 else "✗"

        print(f"    {col:8s}  KS={D:.4f}(p={p:.3f}){flag}  "
              f"W1={w1:8.4f}  Δμ={dmu:5.1f}%  Δσ={dsd:5.1f}%")

        ks_r[col] = {"D": round(D, 4), "p": round(p, 4)}
        w1_r[col] = round(w1, 4)
        ks_values.append(D)
        w1_values.append(w1)
        if p > 0.05:
            ks_pass_count += 1

    n_vars = len(ks_values)
    if n_vars > 0:
        res.update({
            "ks": ks_r, "w1": w1_r,
            "ks_mean": round(np.mean(ks_values), 4),
            "w1_mean": round(np.mean(w1_values), 4),
            "ks_pass_pct": round(ks_pass_count / n_vars * 100, 1)
        })
    else:
        res.update({"ks_mean": np.nan, "w1_mean": np.nan, "ks_pass_pct": np.nan})

    # ── B. Multivariado ───────────────────────────────────────────────────────
    print("\n  [B] Estrutura multivariada:")
    nm = min(300, len(df_real), len(df_syn))
    try:
        mmd = mmd_rbf(df_real[cols].values[:nm].astype(float),
                      df_syn[cols].values[:nm].astype(float))
    except Exception as e:
        print(f"    [ERRO] MMD² calculation failed: {e}")
        mmd = np.nan

    Cr = df_real[cols].corr().values
    Cs = df_syn[cols].corr().values
    frob = float(np.linalg.norm(Cr - Cs, "fro"))
    r2c = float(np.corrcoef(Cr.flatten(), Cs.flatten())[0, 1] ** 2)
    print(f"    MMD²={mmd:.6f}  Frobenius(ΔCorr)={frob:.4f}  R²(Corr)={r2c:.4f}")
    res.update({"mmd": round(mmd, 6) if not np.isnan(mmd) else mmd,
                "frob_corr": round(frob, 4), "r2_corr": round(r2c, 4)})

    # ── C. Qualidade física (domínio) ─────────────────────────────────────────
    print("\n  [C] Qualidade física (domínio):")

    # C.1 Razão Ra/Th
    if "226Ra" in cols and "232Th" in cols:
        rr = df_real["226Ra"].mean() / (df_real["232Th"].mean() + 1e-9)
        rs = df_syn["226Ra"].mean() / (df_syn["232Th"].mean() + 1e-9)
        dp = abs(rr - rs) / (abs(rr) + 1e-9) * 100
        print(f"    Razão Ra/Th   real={rr:.4f}  sint={rs:.4f}  Δ={dp:.1f}%")
        res["ratio_RaTh_delta_pct"] = round(dp, 2)
    else:
        print("    Razão Ra/Th   [SKIP] - missing columns")

    # C.2 Correlação Iγ × Ra_eq
    if "IG" in cols and "Raeq" in cols:
        cr = df_real[["IG", "Raeq"]].corr().iloc[0, 1]
        cs = df_syn[["IG", "Raeq"]].corr().iloc[0, 1]
        delta_rho = abs(cr - cs)
        status = "OK" if delta_rho < 0.05 else "WARNING" if delta_rho < 0.10 else "HIGH"
        print(f"    Corr(IG,Raeq) real={cr:.4f}  sint={cs:.4f}  Δρ={delta_rho:.4f} [{status}]")
        res.update({"corr_IG_Raeq_real": round(cr, 4),
                    "corr_IG_Raeq_syn": round(cs, 4),
                    "delta_rho_IG_Raeq": round(delta_rho, 4)})
    else:
        print("    Corr(IG,Raeq) [SKIP] - missing columns")

    # ── C.3 PCE, nPCE, GPCI, PCS ─────────────────────────────────────────────
    try:
        pce_results = compute_pce(df_syn, df_real, fr=FR_DEFAULT)
        res.update(pce_results)
    except Exception as e:
        print(f"    [ERRO] PCE calculation failed: {e}")
        res.update({"GPCI": np.nan, "PCS": np.nan})

    # ── D. ML-Efficacy ────────────────────────────────────────────────────────
    print("\n  [D] ML-Efficacy (target = IG):")
    target = "IG"
    feats = [c for c in cols if c != target]

    if target in df_syn.columns and target in df_real.columns and len(feats) > 0:
        try:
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

            print(f"    TSTR R²={r2t:.4f}  RMSE={rmse:.4f}  (TRTS R²={r2tr:.4f})")
            res.update({"tstr_r2": round(r2t, 4),
                        "tstr_rmse": round(rmse, 4),
                        "trts_r2": round(r2tr, 4)})
        except Exception as e:
            print(f"    [ERRO] TSTR calculation failed: {e}")
            res.update({"tstr_r2": np.nan, "tstr_rmse": np.nan, "trts_r2": np.nan})
    else:
        print("    [SKIP] - target 'IG' not found or no features available")
        res.update({"tstr_r2": np.nan, "tstr_rmse": np.nan, "trts_r2": np.nan})

    # Discriminator AUC
    Xd = np.vstack([df_real[cols].values.astype(float), df_syn[cols].values.astype(float)])
    yd = np.array([0] * len(df_real) + [1] * len(df_syn))
    cv = min(5, len(df_real) // 3)
    if cv >= 2:
        try:
            aucs = cross_val_score(RandomForestClassifier(100, random_state=SEED),
                                   Xd, yd,
                                   cv=StratifiedKFold(cv, shuffle=True, random_state=SEED),
                                   scoring="roc_auc")
            auc = float(aucs.mean())
            status = "indistinguishable" if auc < 0.65 else "separable"
            print(f"    Discriminator AUC={auc:.4f}  [{status}]")
            res["discriminator_auc"] = round(auc, 4)
        except Exception as e:
            print(f"    [ERRO] AUC calculation failed: {e}")
            res["discriminator_auc"] = np.nan
    else:
        print("    [SKIP] - insufficient samples for cross-validation")
        res["discriminator_auc"] = np.nan

    return res

# ============================================================
# FUNÇÕES DE VISUALIZAÇÃO PARA PUBLICAÇÃO
# ============================================================

def plot_histogramas_publication(df_real: pd.DataFrame, synth_dict: dict):
    """Histogramas com KDE para todas as variáveis."""
    plot_cols = CONTINUOUS_COLS
    n_models = len(synth_dict)

    fig, axes = plt.subplots(n_models + 1, len(plot_cols),
                             figsize=(3.5 * len(plot_cols), 2.8 * (n_models + 1)),
                             constrained_layout=True)

    # Real data (primeira linha)
    for j, col in enumerate(plot_cols):
        ax = axes[0, j]
        vals = df_real[col].dropna().values
        ax.hist(vals, bins=20, color=PALETTE["Real"], alpha=0.7,
                edgecolor='white', density=True)
        try:
            kde = gaussian_kde(vals, bw_method='scott')
            xg = np.linspace(vals.min(), vals.max(), 200)
            ax.plot(xg, kde(xg), color=PALETTE["Real"], lw=1.5)
        except:
            pass
        ax.set_title(col, fontsize=9, fontweight='bold')
        ax.set_ylabel('Real', fontsize=8)
        ax.tick_params(labelsize=7)
        ax.spines[['top', 'right']].set_visible(False)

    # Synthetic models
    for i, (nome, df_syn) in enumerate(synth_dict.items()):
        for j, col in enumerate(plot_cols):
            ax = axes[i + 1, j]
            vals = df_syn[col].dropna().values
            ax.hist(vals, bins=20, color=PALETTE.get(nome, "#888888"), alpha=0.7,
                    edgecolor='white', density=True)
            try:
                kde = gaussian_kde(vals, bw_method='scott')
                xg = np.linspace(vals.min(), vals.max(), 200)
                ax.plot(xg, kde(xg), color=PALETTE.get(nome, "#888888"), lw=1.5)
            except:
                pass
            ax.set_ylabel(nome, fontsize=8)
            ax.tick_params(labelsize=7)
            ax.spines[['top', 'right']].set_visible(False)

    plt.suptitle("Marginal Distributions: Real vs Synthetic Data",
                 fontsize=12, fontweight='bold', y=1.02)
    p = os.path.join(OUTPUT_DIR, "histograms_publication.png")
    plt.savefig(p, dpi=SAVE_DPI, bbox_inches="tight", facecolor='white')
    plt.close()
    print(f"[Plot] Histograms: {p}")


def plot_violin_publication(df_real: pd.DataFrame, synth_dict: dict):
    """Violin plots para variáveis-chave (publicação)."""
    key_cols = ["226Ra", "232Th", "40K", "Raeq", "IG", "IA", "IB"]
    key_cols = [c for c in key_cols if c in df_real.columns]

    todos = {"Real": df_real, **synth_dict}
    nomes = list(todos.keys())

    fig, axes = plt.subplots(1, len(key_cols), figsize=(4.5 * len(key_cols), 5.5),
                             constrained_layout=True)
    if len(key_cols) == 1:
        axes = [axes]

    for ax, col in zip(axes, key_cols):
        data_list = [todos[n][col].dropna().values for n in nomes if col in todos[n].columns]
        positions = range(len(data_list))

        parts = ax.violinplot(data_list, positions=positions, widths=0.7,
                              showmedians=True, showextrema=False)

        for i, (pc, nome) in enumerate(zip(parts['bodies'], nomes)):
            pc.set_facecolor(PALETTE.get(nome, "#888888"))
            pc.set_alpha(0.7)
            pc.set_edgecolor('black')
            pc.set_linewidth(0.5)

        # Adiciona quartis manualmente
        for i, data in enumerate(data_list):
            q1, q2, q3 = np.percentile(data, [25, 50, 75])
            ax.plot([i - 0.2, i + 0.2], [q2, q2], 'k-', linewidth=1.5)
            ax.plot([i], [q1], 'k_', markersize=8, markeredgewidth=1)
            ax.plot([i], [q3], 'k_', markersize=8, markeredgewidth=1)

        ax.set_xticks(positions)
        ax.set_xticklabels(nomes, rotation=45, ha='right', fontsize=9)
        ax.set_title(col, fontsize=10, fontweight='bold')
        ax.set_ylabel("Value", fontsize=9)
        ax.grid(axis='y', alpha=0.2, linestyle='--')
        ax.spines[['top', 'right']].set_visible(False)

    plt.suptitle("Distribution Comparison: Real vs Synthetic Data",
                 fontsize=12, fontweight='bold')
    p = os.path.join(OUTPUT_DIR, "violin_publication.png")
    plt.savefig(p, dpi=SAVE_DPI, bbox_inches="tight", facecolor='white')
    plt.close()
    print(f"[Plot] Violin: {p}")


def plot_correlation_diff_publication(df_real: pd.DataFrame, synth_dict: dict):
    """Heatmap de diferença de correlação (Synthetic - Real)."""
    cols = CONTINUOUS_COLS
    n_models = len(synth_dict)
    Cr = df_real[cols].corr().values

    fig, axes = plt.subplots(1, n_models, figsize=(5.5 * n_models, 5),
                             constrained_layout=True)
    if n_models == 1:
        axes = [axes]

    vmax = 0.3  # Limite da escala de cores

    for i, (nome, df_syn) in enumerate(synth_dict.items()):
        Cs = df_syn[cols].corr().values
        diff = Cs - Cr
        mask = np.triu(np.ones_like(diff, dtype=bool), k=1)

        sns.heatmap(pd.DataFrame(diff, index=cols, columns=cols),
                    ax=axes[i], annot=True, fmt="+.2f", cmap="RdBu_r",
                    vmin=-vmax, vmax=vmax, center=0, square=True,
                    cbar=i == n_models - 1, annot_kws={"size": 7},
                    mask=mask)
        axes[i].set_title(f"{nome}\nΔ Correlation", fontsize=10, fontweight='bold')
        axes[i].tick_params(labelsize=7)

    plt.suptitle("Correlation Structure Deviation from Real Data",
                 fontsize=12, fontweight='bold')
    p = os.path.join(OUTPUT_DIR, "correlation_diff_publication.png")
    plt.savefig(p, dpi=SAVE_DPI, bbox_inches="tight", facecolor='white')
    plt.close()
    print(f"[Plot] Correlation diff: {p}")


def plot_scatter_balanced_publication(df_real: pd.DataFrame, synth_dict: dict):
    """Scatter plots com amostragem balanceada (n = 109 por fonte)."""
    pares = [("226Ra", "232Th"), ("IG", "Raeq")]
    labels = ["²²⁶Ra (Bq/kg)", "²³²Th (Bq/kg)", "I_γ (adim.)", "Ra_eq (Bq/kg)"]
    n_models = len(synth_dict)
    n_samples = len(df_real)  # 109 amostras

    for (cx, cy), (lx, ly) in zip(pares, [labels[:2], labels[2:]]):
        if cx not in df_real.columns or cy not in df_real.columns:
            continue

        fig, axes = plt.subplots(1, n_models + 1,
                                 figsize=(5 * (n_models + 1), 4.5),
                                 constrained_layout=True)

        # Real data
        axes[0].scatter(df_real[cx], df_real[cy], c=PALETTE["Real"],
                        s=30, alpha=0.7, edgecolors='white', linewidth=0.5)
        axes[0].set_xlabel(lx, fontsize=10)
        axes[0].set_ylabel(ly, fontsize=10)
        axes[0].set_title("Real Data", fontsize=11, fontweight='bold')
        axes[0].grid(True, alpha=0.2, linestyle='--')
        axes[0].spines[['top', 'right']].set_visible(False)

        # Synthetic models (com amostragem balanceada)
        for i, (nome, df_syn) in enumerate(synth_dict.items()):
            ax = axes[i + 1]

            # Amostragem balanceada
            if len(df_syn) > n_samples:
                df_plot = df_syn.sample(n=n_samples, random_state=SEED)
            else:
                df_plot = df_syn.copy()

            ax.scatter(df_plot[cx], df_plot[cy], c=PALETTE.get(nome, "#888888"),
                       s=30, alpha=0.6, edgecolors='white', linewidth=0.5)

            # Overlay com dados reais (referência)
            ax.scatter(df_real[cx], df_real[cy], c=PALETTE["Real"],
                       s=15, alpha=0.3, edgecolors='none')

            ax.set_xlabel(lx, fontsize=10)
            ax.set_ylabel(ly, fontsize=10)
            ax.set_title(nome, fontsize=11, fontweight='bold')
            ax.grid(True, alpha=0.2, linestyle='--')
            ax.spines[['top', 'right']].set_visible(False)

        p = os.path.join(OUTPUT_DIR, f"scatter_balanced_{cx}_{cy}.png")
        plt.savefig(p, dpi=SAVE_DPI, bbox_inches="tight", facecolor='white')
        plt.close()
        print(f"[Plot] Scatter balanced: {p}")


def plot_pca_publication(df_real: pd.DataFrame, synth_dict: dict):
    """PCA com amostragem balanceada."""
    cols = [c for c in CONTINUOUS_COLS if c in df_real.columns]
    n_models = len(synth_dict)
    n_samples = len(df_real)

    pca = PCA(n_components=2, random_state=SEED)
    Zr = pca.fit_transform(df_real[cols].values)
    ev = pca.explained_variance_ratio_

    fig, axes = plt.subplots(1, n_models, figsize=(5.5 * n_models, 4.5),
                             constrained_layout=True)
    if n_models == 1:
        axes = [axes]

    for i, (nome, df_syn) in enumerate(synth_dict.items()):
        ax = axes[i]

        # Amostragem balanceada
        if len(df_syn) > n_samples:
            df_plot = df_syn.sample(n=n_samples, random_state=SEED)
        else:
            df_plot = df_syn.copy()

        Zs = pca.transform(df_plot[cols].values)

        ax.scatter(Zr[:, 0], Zr[:, 1], c=PALETTE["Real"], s=25, alpha=0.6,
                   label="Real", edgecolors='white', linewidth=0.3)
        ax.scatter(Zs[:, 0], Zs[:, 1], c=PALETTE.get(nome, "#888888"),
                   s=25, alpha=0.6, label=nome, edgecolors='white', linewidth=0.3)

        ax.set_xlabel(f"PC1 ({ev[0] * 100:.1f}%)", fontsize=10)
        ax.set_ylabel(f"PC2 ({ev[1] * 100:.1f}%)", fontsize=10)
        ax.set_title(f"PCA - Real vs {nome}", fontsize=11, fontweight='bold')
        ax.legend(fontsize=9, loc='best')
        ax.grid(True, alpha=0.2, linestyle='--')
        ax.spines[['top', 'right']].set_visible(False)

    plt.suptitle("Principal Component Analysis", fontsize=12, fontweight='bold')
    p = os.path.join(OUTPUT_DIR, "pca_publication.png")
    plt.savefig(p, dpi=SAVE_DPI, bbox_inches="tight", facecolor='white')
    plt.close()
    print(f"[Plot] PCA: {p}")


def plot_metrics_grouped_publication(all_results: list):
    """Barras agrupadas para métricas principais."""
    metrics = [
        ("ks_mean", "KS Statistic", 0, 0.4),
        ("r2_corr", "R² (Correlation)", -0.2, 1.0),
        ("tstr_r2", "TSTR R²", -1.0, 1.0),
        ("discriminator_auc", "Discriminator AUC", 0.4, 0.95),
        ("ratio_RaTh_delta_pct", "Ra/Th Error (%)", 0, 50)
    ]

    models = [r["model"] for r in all_results]
    n_metrics = len(metrics)

    fig, axes = plt.subplots(1, n_metrics, figsize=(4.8 * n_metrics, 4.5),
                             constrained_layout=True)
    if n_metrics == 1:
        axes = [axes]

    for idx, (metric_key, ylabel, ymin, ymax) in enumerate(metrics):
        ax = axes[idx]
        values = [r.get(metric_key, 0) for r in all_results]

        bars = ax.bar(models, values, width=0.6,
                      color=[PALETTE.get(m, "#888888") for m in models],
                      alpha=0.8, edgecolor='black', linewidth=0.8)

        # Adiciona valores sobre as barras
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + (ymax - ymin) * 0.02,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=8)

        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_ylim(ymin, ymax)
        ax.set_title(ylabel, fontsize=10, fontweight='bold')
        ax.grid(axis='y', alpha=0.2, linestyle='--')
        ax.spines[['top', 'right']].set_visible(False)

        # Linha de referência para AUC
        if metric_key == "discriminator_auc":
            ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.7)
            ax.text(len(models) - 0.8, 0.52, 'Random (0.5)', fontsize=7)

    plt.suptitle("Model Performance Metrics", fontsize=12, fontweight='bold')
    p = os.path.join(OUTPUT_DIR, "metrics_grouped_publication.png")
    plt.savefig(p, dpi=SAVE_DPI, bbox_inches="tight", facecolor='white')
    plt.close()
    print(f"[Plot] Metrics grouped: {p}")


def plot_pairplot_balanced_publication(df_real: pd.DataFrame, synth_dict: dict):
    """
    Pairplot com amostragem balanceada para comparação justa entre dados reais e sintéticos.

    Características:
    - Amostragem balanceada: 109 amostras de cada fonte (tamanho do dataset real)
    - Histogramas nos diagonais (robustos para amostras moderadas)
    - Scatter plots com transparência nos off-diagonais
    - Cores consistentes com a paleta de publicação

    Parâmetros
    ----------
    df_real : DataFrame
        Dados reais (109 amostras)
    synth_dict : dict
        Dicionário com dados sintéticos de cada modelo (ex: {'CTGAN': df, 'TVAE': df, 'WGAN-GP': df})
    """
    # Define as variáveis para o pairplot
    pair_cols = [c for c in ["226Ra", "232Th", "40K", "Raeq"] if c in df_real.columns]
    if len(pair_cols) < 2:
        return

    n_samples = len(df_real)  # 109 amostras
    frames = []

    # Adiciona dados reais
    frames.append(df_real[pair_cols].copy().assign(Fonte="Real"))

    # Adiciona dados sintéticos com amostragem balanceada
    for nome, df_syn in synth_dict.items():
        if len(df_syn) > n_samples:
            df_sample = df_syn.sample(n=n_samples, random_state=SEED)
        else:
            df_sample = df_syn.copy()
        frames.append(df_sample[pair_cols].copy().assign(Fonte=nome))

    # Combina todos os dados
    df_all = pd.concat(frames, ignore_index=True)

    # Paleta de cores consistente
    palette = {k: PALETTE.get(k, "#888888") for k in df_all["Fonte"].unique()}

    # Cria o pairplot
    g = sns.pairplot(
        data=df_all,
        hue="Fonte",
        vars=pair_cols,
        palette=palette,
        plot_kws={"alpha": 0.5, "s": 20, "edgecolor": "white", "linewidth": 0.3},
        diag_kind="hist",
        diag_kws={"bins": 20, "alpha": 0.5, "edgecolor": "black"}
    )

    # Ajustes estéticos para publicação
    for ax in g.axes.flatten():
        ax.grid(True, alpha=0.15, linestyle='--')
        ax.spines[['top', 'right']].set_visible(False)

    g.add_legend(title="Source", bbox_to_anchor=(1.02, 1), loc='upper left')

    # Salva a figura
    p = os.path.join(OUTPUT_DIR, "pairplot_balanced_publication.png")
    g.figure.savefig(p, dpi=SAVE_DPI, bbox_inches="tight", facecolor='white')
    plt.close()
    print(f"[Plot] Pairplot balanced: {p}")


def plot_unscear_publication(df_real: pd.DataFrame, synth_dict: dict):
    """Boxplots com limites UNSCEAR."""
    idx_cols = [c for c in ["Raeq", "IG", "IA", "IB"] if c in df_real.columns]
    if not idx_cols:
        return

    todos = {"Real": df_real, **synth_dict}
    nomes = list(todos.keys())

    fig, axes = plt.subplots(1, len(idx_cols), figsize=(5 * len(idx_cols), 5),
                             constrained_layout=True)
    if len(idx_cols) == 1:
        axes = [axes]

    for ax, col in zip(axes, idx_cols):
        data_list = []
        tick_labs = []
        for nome in nomes:
            if col in todos[nome].columns:
                data_list.append(todos[nome][col].dropna().values)
                tick_labs.append(nome)

        bp = ax.boxplot(data_list, patch_artist=True, widths=0.6,
                        medianprops={"color": "black", "linewidth": 1.5})

        for patch, nome in zip(bp["boxes"], tick_labs):
            patch.set_facecolor(PALETTE.get(nome, "#888888"))
            patch.set_alpha(0.7)

        lim = UNSCEAR_LIMITS.get(col)
        if lim:
            ax.axhline(lim, color='crimson', linewidth=1.5, linestyle='--', alpha=0.8,
                       label=f'UNSCEAR Limit = {lim}')
            ax.legend(fontsize=8)

        ax.set_xticklabels(tick_labs, rotation=45, ha='right', fontsize=9)
        ax.set_title(col, fontsize=10, fontweight='bold')
        ax.set_ylabel("Value", fontsize=9)
        ax.grid(axis='y', alpha=0.2, linestyle='--')
        ax.spines[['top', 'right']].set_visible(False)

    plt.suptitle("Radiological Indices vs UNSCEAR Limits", fontsize=12, fontweight='bold')
    p = os.path.join(OUTPUT_DIR, "unscear_publication.png")
    plt.savefig(p, dpi=SAVE_DPI, bbox_inches="tight", facecolor='white')
    plt.close()
    print(f"[Plot] UNSCEAR indices: {p}")

    #
def plot_ks_heatmap(all_results: list, df_real: pd.DataFrame, synth_dict: dict):
    """
    Heatmap do KS statistic por variável e modelo.
    """
    print("\n  [DEBUG] plot_ks_heatmap called")
    print(f"  all_results: {len(all_results)} entries")

    for r in all_results:
        print(f"    Model: {r.get('model', '?')} - ks keys: {list(r.get('ks', {}).keys())}")

    models = [r["model"] for r in all_results]
    cols = CONTINUOUS_COLS

    ks_matrix = []
    for r in all_results:
        ks_vals = []
        for c in cols:
            ks_dict = r.get("ks", {}).get(c, {})
            ks_val = ks_dict.get("D", 0) if isinstance(ks_dict, dict) else 0
            ks_vals.append(ks_val)
            if ks_val > 0:
                print(f"      {r.get('model')} - {c}: KS={ks_val}")
        ks_matrix.append(ks_vals)

    # Verifica se a matriz tem valores não-zero
    if np.max(ks_matrix) == 0:
        print("  ⚠️ WARNING: All KS values are zero! Check data loading.")


    fig, ax = plt.subplots(figsize=(14, 4))

    # Cria o heatmap
    sns.heatmap(ks_matrix, annot=True, fmt=".3f", cmap="RdYlGn_r",
                xticklabels=cols, yticklabels=models,
                vmin=0, vmax=0.3, ax=ax,
                cbar_kws={"label": "KS Statistic", "shrink": 0.8})

    ax.set_title("Kolmogorov-Smirnov Statistic by Variable and Model\n(Lower values indicate better fit)",
                 fontsize=11, fontweight='bold')
    ax.set_xlabel("Variable", fontsize=10)
    ax.set_ylabel("Model", fontsize=10)

    plt.tight_layout()
    p = os.path.join(OUTPUT_DIR, "ks_heatmap.png")
    plt.savefig(p, dpi=300, bbox_inches="tight", facecolor='white')
    plt.close()
    print(f"[Plot] KS Heatmap: {p}")


def plot_pce_bars(all_results: list):
    """
    Barras de PCE/nPCE para os 6 índices físicos.

    PCE: Physical Consistency Error (erro absoluto)
    nPCE: Normalized Physical Consistency Error (erro relativo à média do treino)
    """
    models = [r["model"] for r in all_results]
    indices = ["Raeq", "Theq", "Keq", "IG", "IA", "IB"]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()

    for idx, idx_name in enumerate(indices):
        ax = axes[idx]

        pce_values = [r.get(f"PCE_{idx_name}", 0) for r in all_results]
        npce_values = [r.get(f"nPCE_{idx_name}", 0) for r in all_results]

        x = np.arange(len(models))
        width = 0.35

        bars1 = ax.bar(x - width / 2, pce_values, width, label='PCE',
                       color='#377EB8', alpha=0.8, edgecolor='black')
        bars2 = ax.bar(x + width / 2, npce_values, width, label='nPCE',
                       color='#E41A1C', alpha=0.8, edgecolor='black')

        ax.set_xticks(x)
        ax.set_xticklabels(models, fontsize=9, rotation=45, ha='right')
        ax.set_title(idx_name, fontsize=10, fontweight='bold')
        ax.legend(fontsize=8)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.spines[['top', 'right']].set_visible(False)

        # Adiciona valores sobre as barras (apenas PCE)
        for bar, val in zip(bars1, pce_values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f'{val:.2f}', ha='center', va='bottom', fontsize=7, rotation=45)

    plt.suptitle("Physical Consistency Error (PCE) by Index and Model",
                 fontsize=12, fontweight='bold')
    plt.tight_layout()

    p = os.path.join(OUTPUT_DIR, "pce_bars.png")
    plt.savefig(p, dpi=300, bbox_inches="tight", facecolor='white')
    plt.close()
    print(f"[Plot] PCE bars: {p}")


def plot_pce_bars_log(all_results: list):
    """
    Barras de PCE/nPCE para os 6 índices físicos.

    PCE: Physical Consistency Error (erro absoluto)
    nPCE: Normalized Physical Consistency Error (erro relativo à média do treino)

    Características:
    - Escala logarítmica automática quando PCE e nPCE têm ordens de grandeza muito diferentes
    - Duas escalas: eixo esquerdo para PCE, eixo direito para nPCE
    """
    models = [r["model"] for r in all_results]
    indices = ["Raeq", "Theq", "Keq", "IG", "IA", "IB"]

    # Threshold para decidir usar escala log (diferença de > 2 ordens de grandeza)
    LOG_THRESHOLD = 100  # Se PCE / nPCE > 100, usa escala log

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()

    for idx, idx_name in enumerate(indices):
        ax = axes[idx]

        pce_values = [r.get(f"PCE_{idx_name}", 0) for r in all_results]
        npce_values = [r.get(f"nPCE_{idx_name}", 0) for r in all_results]

        # Verifica se precisa de escala logarítmica
        use_log = False
        for pce, npce in zip(pce_values, npce_values):
            if pce > 0 and npce > 0 and (pce / npce) > LOG_THRESHOLD:
                use_log = True
                break

        x = np.arange(len(models))
        width = 0.35

        # Cria as barras
        bars1 = ax.bar(x - width / 2, pce_values, width, label='PCE (absolute)',
                       color='#377EB8', alpha=0.8, edgecolor='black')
        bars2 = ax.bar(x + width / 2, npce_values, width, label='nPCE (normalized)',
                       color='#E41A1C', alpha=0.8, edgecolor='black')

        # Configuração da escala
        if use_log:
            ax.set_yscale('log')
            ax.set_ylabel('Value (log scale)', fontsize=10)
            # Adiciona anotação indicando escala log
            ax.text(0.95, 0.95, 'log scale', transform=ax.transAxes,
                    fontsize=8, ha='right', va='top', style='italic',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
        else:
            ax.set_ylabel('Value', fontsize=10)

        # Configuração do eixo x
        ax.set_xticks(x)
        ax.set_xticklabels(models, fontsize=9, rotation=45, ha='right')
        ax.set_title(idx_name, fontsize=10, fontweight='bold')
        ax.legend(fontsize=8, loc='upper left' if not use_log else 'upper right')
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.spines[['top', 'right']].set_visible(False)

        # Adiciona valores sobre as barras (apenas PCE, e com formatação adequada)
        for bar, val in zip(bars1, pce_values):
            if val > 0:
                if use_log and val < 1:
                    y_pos = val * 1.5
                else:
                    y_pos = bar.get_height() * 1.05 if not use_log else bar.get_height() * 1.5

                # Formata o valor (notação científica se necessário)
                if val > 1000:
                    label = f'{val:.0f}'
                elif val > 100:
                    label = f'{val:.1f}'
                else:
                    label = f'{val:.2f}'

                ax.text(bar.get_x() + bar.get_width() / 2, y_pos,
                        label, ha='center', va='bottom', fontsize=7, rotation=45)

        # Adiciona valores para nPCE (apenas quando não são muito pequenos)
        for bar, val in zip(bars2, npce_values):
            if val > 0.01:  # Só mostra se for > 1%
                if use_log:
                    y_pos = bar.get_height() * 1.5
                else:
                    y_pos = bar.get_height() + 0.01

                ax.text(bar.get_x() + bar.get_width() / 2, y_pos,
                        f'{val:.3f}', ha='center', va='bottom', fontsize=6, rotation=45, color='#E41A1C')

    plt.suptitle("Physical Consistency Error (PCE) by Index and Model\n(PCE: absolute error; nPCE: normalized error)",
                 fontsize=12, fontweight='bold')
    plt.tight_layout()

    p = os.path.join(OUTPUT_DIR, "pce_bars.png")
    plt.savefig(p, dpi=300, bbox_inches="tight", facecolor='white')
    plt.close()
    print(f"[Plot] PCE bars: {p}")


def plot_gpci_pcs(all_results: list):
    """
    Barras para GPCI (erro) e PCS (score).

    GPCI: Global Physical Consistency Index (menor é melhor)
    PCS: Physical Consistency Score (maior é melhor, ideal = 1.0)
    """
    models = [r["model"] for r in all_results]
    gpci_vals = [r.get("GPCI", 0) for r in all_results]
    pcs_vals = [r.get("PCS", 0) for r in all_results]

    # Cores para cada modelo
    colors = [PALETTE.get(m, "#888888") for m in models]

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    # ─────────────────────────────────────────────────────────────
    # GRÁFICO 1: GPCI (menor é melhor)
    # ─────────────────────────────────────────────────────────────
    bars1 = axes[0].bar(models, gpci_vals, color=colors, alpha=0.8,
                        edgecolor='black', linewidth=0.8)
    axes[0].set_ylabel("GPCI (Global Physical Consistency Index)", fontsize=11)
    axes[0].set_title("GPCI - Lower is Better", fontsize=11, fontweight='bold')
    axes[0].grid(axis='y', alpha=0.3, linestyle='--')
    axes[0].spines[['top', 'right']].set_visible(False)

    # Adiciona valores sobre as barras
    for bar, val in zip(bars1, gpci_vals):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                     f'{val:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    # ─────────────────────────────────────────────────────────────
    # GRÁFICO 2: PCS (maior é melhor, ideal = 1.0)
    # ─────────────────────────────────────────────────────────────
    bars2 = axes[1].bar(models, pcs_vals, color=colors, alpha=0.8,
                        edgecolor='black', linewidth=0.8)
    axes[1].set_ylabel("PCS (Physical Consistency Score)", fontsize=11)
    axes[1].set_title("PCS - Higher is Better", fontsize=11, fontweight='bold')
    axes[1].axhline(y=1.0, color='green', linestyle='--', linewidth=1.5,
                    label='Perfect Score (1.0)')
    axes[1].grid(axis='y', alpha=0.3, linestyle='--')
    axes[1].spines[['top', 'right']].set_visible(False)
    axes[1].legend(loc='lower right', fontsize=9)

    # Adiciona valores sobre as barras
    for bar, val in zip(bars2, pcs_vals):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                     f'{val:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    # Ajusta limite do eixo Y para PCS (máximo 1.0 + margem)
    axes[1].set_ylim(0, 1.1)

    plt.suptitle("Global Physical Consistency Metrics", fontsize=12, fontweight='bold')
    plt.tight_layout()

    p = os.path.join(OUTPUT_DIR, "gpci_pcs.png")
    plt.savefig(p, dpi=300, bbox_inches="tight", facecolor='white')
    plt.close()
    print(f"[Plot] GPCI/PCS: {p}")


def plot_correlation_scatter(df_real: pd.DataFrame, synth_dict: dict):
    """
    Scatter plot de Iγ vs Ra_eq com linha de regressão e valor de correlação.
    Este é um invariante físico importante da metodologia (Seção 3.3).
    """
    fig, axes = plt.subplots(1, len(synth_dict) + 1,
                             figsize=(5 * (len(synth_dict) + 1), 4.5))

    if len(synth_dict) == 0:
        return

    # Real data
    cr_real = df_real["IG"].corr(df_real["Raeq"])
    axes[0].scatter(df_real["IG"], df_real["Raeq"],
                    c='#4D4D4D', alpha=0.6, s=30, edgecolors='white')
    axes[0].set_title(f"Real Data\nρ = {cr_real:.4f}", fontsize=10, fontweight='bold')
    axes[0].set_xlabel("I_γ", fontsize=10)
    axes[0].set_ylabel("Ra_eq (Bq/kg)", fontsize=10)
    axes[0].grid(True, alpha=0.2, linestyle='--')
    axes[0].spines[['top', 'right']].set_visible(False)

    # Linha de referência (y = x * fator de escala aproximado)
    x_range = np.array([df_real["IG"].min(), df_real["IG"].max()])
    axes[0].plot(x_range, x_range * (df_real["Raeq"].mean() / df_real["IG"].mean()),
                 'k--', alpha=0.5, linewidth=1)

    # Synthetic models
    for i, (nome, df_syn) in enumerate(synth_dict.items()):
        ax = axes[i + 1]
        cr_syn = df_syn["IG"].corr(df_syn["Raeq"])

        ax.scatter(df_syn["IG"], df_syn["Raeq"],
                   c=PALETTE.get(nome, "#888888"), alpha=0.5, s=25, edgecolors='white')
        ax.set_title(f"{nome}\nρ = {cr_syn:.4f}", fontsize=10, fontweight='bold')
        ax.set_xlabel("I_γ", fontsize=10)
        ax.set_ylabel("Ra_eq (Bq/kg)", fontsize=10)
        ax.grid(True, alpha=0.2, linestyle='--')
        ax.spines[['top', 'right']].set_visible(False)

        # Destaca diferença de correlação
        delta = abs(cr_real - cr_syn)
        color = 'green' if delta < 0.05 else 'orange' if delta < 0.1 else 'red'
        status = "OK" if delta < 0.05 else "Warning" if delta < 0.1 else " Critical"

        ax.text(0.05, 0.95, f"Δρ = {delta:.4f}\n{status}",
                transform=ax.transAxes, fontsize=8, color=color, fontweight='bold',
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

    plt.suptitle("Physical Invariant: I_γ vs Ra_eq Correlation\n(Δρ < 0.05 indicates physical consistency)",
                 fontsize=11, fontweight='bold')
    plt.tight_layout()

    p = os.path.join(OUTPUT_DIR, "correlation_scatter.png")
    plt.savefig(p, dpi=300, bbox_inches="tight", facecolor='white')
    plt.close()
    print(f"[Plot] Correlation scatter: {p}")

def plot_bvr(run_dir: str = None, model_name: str = "WGAN-GP"):
    """
    Plota o Boundary Violation Rate (BVR) se o arquivo existir.

    O BVR é calculado durante o treinamento do WGAN-GP e salvo em
    bvr_results.json. Esta função verifica a existência do arquivo
    e plota os dados se disponíveis.

    Args:
        run_dir: Diretório da run (ex: outputs_grupo_A_2/run_01)
        model_name: Nome do modelo para o título do plot

    Returns:
        bool: True se o plot foi gerado, False caso contrário
    """
    import json

    # Lista de possíveis caminhos para o arquivo BVR
    possible_paths = []

    if run_dir is not None:
        possible_paths.append(os.path.join(run_dir, 'bvr_results.json'))
    else:
        # Tenta encontrar automaticamente nos diretórios padrão
        possible_paths = [
            os.path.join(FOLDER_RESULTS, 'outputs_grupo_A_2', 'run_01', 'bvr_results.json'),
            os.path.join(FOLDER_RESULTS, 'outputs_grupo_A_2', 'run_01', 'modelos', 'bvr_results.json'),
            os.path.join(FOLDER_RESULTS, 'outputs_grupo_A', 'run_01', 'bvr_results.json'),
            os.path.join(FOLDER_RESULTS, 'outputs_grupo_A', 'run_01', 'modelos', 'bvr_results.json'),
            os.path.join(OUTPUT_DIR, '..', 'bvr_results.json'),  # Diretório pai do OUTPUT_DIR
        ]

    # Procura o arquivo
    bvr_path = None
    for path in possible_paths:
        if os.path.exists(path):
            bvr_path = path
            break

    # Se o arquivo não existe, apenas retorna sem erro
    if bvr_path is None:
        print("[INFO] BVR file not found. Skipping BVR plot.")
        print(f"[INFO] Searched in: {possible_paths}")
        return False

    try:
        with open(bvr_path, 'r') as f:
            bvr_data = json.load(f)
    except Exception as e:
        print(f"[WARNING] Could not read BVR file: {e}")
        return False

    if not bvr_data:
        print("[WARNING] BVR file is empty. Skipping plot.")
        return False

    # Verifica se os dados estão no formato esperado
    if not isinstance(bvr_data, dict):
        print(f"[WARNING] BVR data has unexpected format: {type(bvr_data)}")
        return False

    # Extrai variáveis e valores
    variables = list(bvr_data.keys())
    bvr_values = [bvr_data[v] * 100 for v in variables]  # Converte para porcentagem

    # Cria o plot
    fig, ax = plt.subplots(figsize=(12, 5))

    # Cores baseadas no valor (verde <5%, laranja 5-10%, vermelho >10%)
    colors = []
    for v in bvr_values:
        if v < 5:
            colors.append('#2e7d32')  # Verde escuro (bom)
        elif v < 10:
            colors.append('#f9a825')  # Laranja (atenção)
        else:
            colors.append('#c62828')  # Vermelho (crítico)

    bars = ax.bar(variables, bvr_values, color=colors, alpha=0.8, edgecolor='black', linewidth=0.8)

    # Linha do threshold (5%)
    ax.axhline(y=5, color='red', linestyle='--', linewidth=1.5, label='Threshold (5%)')

    # Adiciona valores sobre as barras
    for bar, val in zip(bars, bvr_values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax.set_ylabel('Boundary Violation Rate (%)', fontsize=11)
    ax.set_xlabel('Variable', fontsize=11)
    ax.set_title(f'Boundary Violation Rate (BVR) - {model_name}\n(Values >5% indicate zero-inflation artifacts)',
                 fontsize=11, fontweight='bold')
    ax.set_ylim(0, max(bvr_values) * 1.15 if bvr_values else 10)
    ax.legend(loc='upper right')
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.spines[['top', 'right']].set_visible(False)

    # Rotaciona labels do eixo x para melhor legibilidade
    plt.xticks(rotation=45, ha='right')

    plt.tight_layout()

    # Salva o plot
    output_path = os.path.join(OUTPUT_DIR, f"bvr_{model_name.lower().replace('-', '_')}.png")
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor='white')
    plt.close()

    print(f"[Plot] BVR saved: {output_path}")

    # Exibe resumo no console
    print(f"\n  BVR Summary ({model_name}):")
    for var, val in zip(variables, bvr_values):
        status = "✓ OK" if val < 5 else ("⚠ Warning" if val < 10 else "❌ Critical")
        print(f"    {var:8s}: {val:5.1f}% [{status}]")

    return True


def plot_bvr_all_models(all_results: list, run_dirs: dict = None):
    """
    Tenta plotar BVR para todos os modelos que possuem o arquivo.

    Args:
        all_results: Lista de resultados das avaliações
        run_dirs: Dicionário com diretórios por modelo (opcional)

    Returns:
        int: Número de plots gerados
    """
    plots_generated = 0

    # Tenta para WGAN-GP (principal modelo com BVR)
    if plot_bvr(model_name="WGAN-GP"):
        plots_generated += 1

    # Para CTGAN e TVAE, o BVR não é tipicamente salvo devido à limitação do SDV
    # Mas se houver arquivos, tenta carregar
    for model_name in ["CTGAN", "TVAE"]:
        # Tenta encontrar BVR específico do modelo
        specific_paths = [
            os.path.join(FOLDER_RESULTS, f'outputs_grupo_A_2', 'run_01', f'bvr_{model_name.lower()}.json'),
            os.path.join(FOLDER_RESULTS, f'outputs_grupo_A_2', 'run_01', 'modelos', f'bvr_{model_name.lower()}.json'),
        ]

        bvr_found = False
        for path in specific_paths:
            if os.path.exists(path):
                # Cria um diretório temporário para passar para a função
                temp_dir = os.path.dirname(path)
                if plot_bvr(run_dir=temp_dir, model_name=model_name):
                    plots_generated += 1
                    bvr_found = True
                    break

        if not bvr_found:
            print(f"[INFO] BVR data for {model_name} not available (expected: not saved during training)")

    return plots_generated


def compute_physical_indices(df: pd.DataFrame, fr: float = 0.20) -> pd.DataFrame:
    """
    Calcula os K=6 índices físicos a partir das concentrações primárias.
    """
    ra = df["226Ra"].values.astype(float)
    th = df["232Th"].values.astype(float)
    k = df["40K"].values.astype(float)

    return pd.DataFrame({
        "Raeq": ra + 1.43 * th + 0.077 * k,
        "Theq": th + 0.700 * ra + 0.055 * k,
        "Keq": k + 18.46 * th + 13.24 * ra,
        "IG": ra / 150.0 + th / 100.0 + k / 1500.0,
        "IA": ra / 200.0,
        "IB": ra * (1.0 + fr) / 360.0 + th / 240.0 + k / 3600.0,
    }, index=df.index)


def compute_pce(df_syn: pd.DataFrame, df_ref: pd.DataFrame, fr: float = FR_DEFAULT) -> dict:
    """
    Calcula PCE, nPCE, GPCI, PCS para os 6 índices físicos.

    Parâmetros:
    -----------
    df_syn : DataFrame com dados sintéticos (deve conter '226Ra', '232Th', '40K')
    df_ref : DataFrame de referência (usado para normalização - geralmente df_real ou df_train)
    fr : Fração de emanação de radônio (padrão: 0.20)

    Retorna:
    --------
    Dicionário com chaves: 'PCE_Raeq', 'nPCE_Raeq', ..., 'GPCI', 'PCS'
    """
    # Índices físicos calculados a partir das atividades primárias SINTÉTICAS
    phys_syn = compute_physical_indices(df_syn, fr=fr)

    # Índices físicos calculados a partir das atividades primárias de REFERÊNCIA
    # (para normalização)
    phys_ref = compute_physical_indices(df_ref, fr=fr)

    indices = ["Raeq", "Theq", "Keq", "IG", "IA", "IB"]
    results = {}
    npce_values = []

    print("\n  [C.3] Physical Consistency Error (PCE):")
    print(f"    {'Index':8s} {'PCE':12s} {'nPCE':12s} {'Status':10s}")

    for idx in indices:
        # Verifica se o índice existe nos dataframes
        if idx not in df_syn.columns or idx not in phys_syn.columns:
            print(f"    {idx:8s} {'N/A':12s} {'N/A':12s} [SKIP]")
            continue

        # Resíduo: valor gerado pelo modelo − valor recalculado pelas fórmulas
        residual = df_syn[idx].values - phys_syn[idx].values
        pce = float(np.sqrt(np.mean(residual ** 2)))

        # Normalização pela média do índice no conjunto de referência
        mean_ref = float(phys_ref[idx].mean())
        npce = pce / (abs(mean_ref) + 1e-9)

        results[f"PCE_{idx}"] = round(pce, 6)
        results[f"nPCE_{idx}"] = round(npce, 6)
        npce_values.append(npce)

        # Status baseado no nPCE
        if npce < 0.10:
            status = "OK"
        elif npce < 0.20:
            status = "WARNING"
        else:
            status = "HIGH"

        print(f"    {idx:8s} {pce:12.4f} {npce:12.4f} [{status}]")

    # GPCI e PCS
    if npce_values:
        gpci = float(np.mean(npce_values))
        pcs = float(1.0 - np.mean([min(v, 1.0) for v in npce_values]))
        results["GPCI"] = round(gpci, 6)
        results["PCS"] = round(pcs, 6)
        print(f"\n    GPCI = {gpci:.6f}  |  PCS = {pcs:.6f}")
    else:
        results["GPCI"] = np.nan
        results["PCS"] = np.nan
        print("\n    GPCI = N/A  |  PCS = N/A (no indices computed)")

    return results

def save_metrics_publication(all_results: list):
    """Salva tabela de métricas formatada."""
    rows = []
    for r in all_results:
        rows.append({
            "Model": r.get("model", "Unknown"),
            "KS_mean": r.get("ks_mean", "—"),
            "KS_pass_%": r.get("ks_pass_pct", "—"),
            "W1_mean": r.get("w1_mean", "—"),
            "MMD²": r.get("mmd", "—"),
            "Frob(ΔCorr)": r.get("frob_corr", "—"),
            "R²(Corr)": r.get("r2_corr", "—"),
            "TSTR_R²": r.get("tstr_r2", "—"),
            "TSTR_RMSE": r.get("tstr_rmse", "—"),
            "Disc_AUC": r.get("discriminator_auc", "—"),
            "Δ(Ra/Th)_%": r.get("ratio_RaTh_delta_pct", "—"),
        })

    df_m = pd.DataFrame(rows)
    print("\n" + "=" * 100)
    print("  FINAL SUMMARY — GROUP A")
    print("=" * 100)
    print(df_m.to_string(index=False))
    print("=" * 100)

    p = os.path.join(OUTPUT_DIR, "metrics_summary.csv")
    df_m.to_csv(p, index=False)
    print(f"\n[CSV] Metrics saved: {p}")

    # Salva também em LaTeX para o artigo
    latex_path = os.path.join(OUTPUT_DIR, "metrics_table.tex")
    with open(latex_path, 'w') as f:
        f.write(df_m.to_latex(index=False, escape=False))
    print(f"[LaTeX] Table saved: {latex_path}")


# ============================================================
# FUNÇÕES DE CARREGAMENTO DE DADOS
# ============================================================

def load_real_data():
    """Carrega dados reais."""
    csv_path = os.path.join(FOLDER_DATA, 'Tabela_clean_radionuclideus.csv')
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Real data not found: {csv_path}")

    df = pd.read_csv(csv_path)
    print(f"[INFO] Real data: {df.shape[0]} samples × {df.shape[1]} columns")

    # Remove colunas categóricas
    categorical_cols = ['Material', 'Samples']
    cols_to_remove = [c for c in categorical_cols if c in df.columns]
    if cols_to_remove:
        df = df.drop(columns=cols_to_remove)

    df = df[CONTINUOUS_COLS]
    return df


def load_synthetic_data():
    """Carrega dados sintéticos usando MODEL_PATHS."""
    synth_dict = {}
    for model_name, filepath in MODEL_PATHS.items():
        if not os.path.exists(filepath):
            print(f"[WARNING] {model_name} not found: {filepath}")
            continue
        df = pd.read_csv(filepath)
        available_cols = [c for c in CONTINUOUS_COLS if c in df.columns]
        df = df[available_cols]
        synth_dict[model_name] = df
        print(f"[INFO] {model_name}: {df.shape}")
    return synth_dict


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():
    """Função principal."""
    print("\n" + "=" * 70)
    print("  EVALUATION OF SYNTHETIC DATA - GROUP A")
    print("=" * 70)
    print(f"  Output: {OUTPUT_DIR}")
    print("=" * 70 + "\n")

    # 1. Load data
    print("[STEP 1] Loading data...")
    df_real = load_real_data()
    synth_dict = load_synthetic_data()

    if not synth_dict:
        print("[ERROR] No synthetic data loaded.")
        sys.exit(1)

    # 2. Evaluate models
    print("\n[STEP 2] Evaluating models...")
    all_results = []
    for model_name, df_syn in synth_dict.items():
        result = evaluate(df_real, df_syn, model_name)
        all_results.append(result)

    # 3. Generate publication-ready plots
    print("\n[STEP 3] Generating publication-ready plots...")

    # Plots básicos
    plot_histogramas_publication(df_real, synth_dict)
    plot_violin_publication(df_real, synth_dict)
    plot_correlation_diff_publication(df_real, synth_dict)
    plot_scatter_balanced_publication(df_real, synth_dict)
    plot_pca_publication(df_real, synth_dict)
    plot_metrics_grouped_publication(all_results)
    plot_pairplot_balanced_publication(df_real, synth_dict)
    plot_unscear_publication(df_real, synth_dict)

    # NOVOS PLOTS (faltantes)
    print("\n  Generating KS heatmap...")
    plot_ks_heatmap(all_results, df_real, synth_dict)

    print("\n  Generating PCE bars...")
    plot_pce_bars_log(all_results)

    print("\n  Generating GPCI/PCS bars...")
    plot_gpci_pcs(all_results)

    print("\n  Generating correlation scatter...")
    plot_correlation_scatter(df_real, synth_dict)

    # BVR Plot (se disponível)
    print("\n  Generating BVR plot...")
    bvr_plotted = plot_bvr_all_models(all_results)

    if bvr_plotted > 0:
        print(f"BVR plots generated: {bvr_plotted}")
    else:
        print("No BVR data found (only saved during WGAN-GP training)")

    # 4. Save results
    print("\n[STEP 4] Saving results...")
    save_metrics_publication(all_results)

    # 5. Save statistics
    df_real.describe().round(4).to_csv(os.path.join(OUTPUT_DIR, "real_stats.csv"))
    for nome, df_syn in synth_dict.items():
        df_syn.describe().round(4).to_csv(os.path.join(OUTPUT_DIR, f"{nome}_stats.csv"))

    print("\n" + "=" * 70)
    print("  EVALUATION COMPLETE")
    print("=" * 70)
    print(f"  Output: {os.path.abspath(OUTPUT_DIR)}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()