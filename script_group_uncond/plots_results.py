"""
plots_results.py

Gera todas as figuras e tabelas para a seção "Resultados Experimentais" do
artigo, comparando CTGAN, TVAE, WGAN-GP e RealNVP no benchmark físico-
con

sistente de dados tabulares sintéticos radiológicos.

Consome diretamente o `all_runs_summary.json` (ou `.pkl`) produzido pelo
pipeline `train_group_A_corrected.py`, não precisa reprocessar nada, só
carrega os resultados já compilados.

USO BÁSICO

    python plots_results.py --results_dir outputs_grupo_A_2

USO COM COMPARAÇÃO DE CRITÉRIO DO REALNVP (nll vs mmd2)

    python plots_results.py --results_dir outputs_grupo_A_2 \\
        --realnvp_alt_dir outputs_grupo_A_2_realnvp_mmd2 \\
        --realnvp_alt_label "RealNVP (mmd2)"

Isso troca o RealNVP do --results_dir principal pelos dados do
--realnvp_alt_dir na maioria dos gráficos (rotulado conforme
--realnvp_alt_label), E gera uma figura extra comparando as duas versões
do RealNVP lado a lado (critério nll vs mmd2).

SAÍDAS:

Todas as figuras (.png, 300 dpi) e tabelas (.csv + .tex) vão para
--out_dir (default: figuras_resultados/), com um figures_manifest.txt
listando tudo que foi gerado.

DEPENDÊNCIAS:

pandas, numpy, matplotlib, scipy. seaborn é opcional (fallback automático
para matplotlib puro se não estiver instalado).
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

import stats_utils as sutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import seaborn as sns
    SEABORN_OK = True
    sns.set_style("whitegrid")
except ImportError:
    SEABORN_OK = False

#===
# CONSTANTES
#==

MODEL_ORDER = ["CTGAN", "TVAE", "WGAN-GP", "RealNVP"]
MODEL_COLORS = {
    "CTGAN": "#2176ae", "TVAE": "#e05c5c",
    "WGAN-GP": "#3a9e6a", "RealNVP": "#e07c2a",
}
PHYSICAL_INDICES = ["Raeq", "Theq", "Keq", "IG", "IA", "IB"]
INDEX_LABELS = {
    "Raeq": r"$Ra_{eq}$", "Theq": r"$Th_{eq}$", "Keq": r"$K_{eq}$",
    "IG": r"$I_G$", "IA": r"$I_A$", "IB": r"$I_B$",
}

# Valores críticos de Nemenyi (q_alpha=0.05) para k modelos (Demšar, 2006).
NEMENYI_Q005 = {
    2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728,
    6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164,
}

DPI = 300

#===
# CARREGAMENTO DE DADOS
#===

def load_all_runs(results_dir: Path) -> Dict[str, List[dict]]:
    """
    Carrega all_runs_summary.json (preferencial) ou .pkl (fallback) de um
    diretório de saída do pipeline train_group_A_corrected.py.
    """
    json_path = results_dir / "all_runs_summary.json"
    pkl_path = results_dir / "all_runs_summary.pkl"

    if json_path.exists():
        with open(json_path, "r", encoding="utf-8") as f:
            return json.load(f)
    if pkl_path.exists():
        with open(pkl_path, "rb") as f:
            return pickle.load(f)
    raise FileNotFoundError(
        f"Nenhum all_runs_summary.json/.pkl encontrado em: {results_dir}\n"
        f"Verifique se o pipeline rodou e salvou os resultados nessa pasta."
    )


def build_dataframe(all_runs: Dict[str, List[dict]],
                    model_relabel: Optional[Dict[str, str]] = None) -> pd.DataFrame:
    """
    Converte o dicionário {modelo: [runs...]} em um DataFrame "long format",
    uma linha por (modelo, run). Ignora modelos sem nenhuma run (ex.:
    quando enable_<modelo>=false foi usado no pipeline).

    model_relabel: dict opcional {nome_original: novo_nome}, usado para
    renomear (ex.: "RealNVP" -> "RealNVP (mmd2)") ao mesclar uma pasta
    alternativa.
    """
    rows = []
    keep_cols = [
        "model", "run_id", "seed", "ks_mean", "ks_pass_pct", "w1_mean",
        "mmd", "frob_corr", "r2_corr", "GPCI", "PCS",
        "nPCE_Raeq", "nPCE_Theq", "nPCE_Keq", "nPCE_IG", "nPCE_IA", "nPCE_IB",
        # [Apontamento 3] Versão sigma-normalizada, calculada lado a lado
        # com a original em compute_pce(). Ver train_group_A.py.
        "GPCIstd", "PCSstd",
        "nPCEstd_Raeq", "nPCEstd_Theq", "nPCEstd_Keq",
        "nPCEstd_IG", "nPCEstd_IA", "nPCEstd_IB",
        "ratio_RaTh_delta_pct", "delta_rho_IG_Raeq",
        "tstr_r2", "tstr_rmse", "trts_r2", "discriminator_auc",
    ]
    for model_name, runs in all_runs.items():
        if not runs:
            continue
        label = (model_relabel or {}).get(model_name, model_name)
        for r in runs:
            row = {c: r.get(c, np.nan) for c in keep_cols}
            row["model"] = label
            rows.append(row)

    if not rows:
        raise ValueError("Nenhuma run encontrada em all_runs, todos os modelos vazios?")

    df = pd.DataFrame(rows)
    for c in df.columns:
        if c not in ("model",):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def merge_realnvp_alt(df_main: pd.DataFrame, alt_dir: Optional[Path],
                      alt_label: str) -> pd.DataFrame:
    """
    Se --realnvp_alt_dir for fornecido, substitui as linhas "RealNVP" de
    df_main pelas linhas carregadas de alt_dir (rotuladas como alt_label).
    Usado para comparar, por exemplo, criterion=nll vs criterion=mmd2.
    """
    if alt_dir is None:
        return df_main
    all_runs_alt = load_all_runs(alt_dir)
    df_alt = build_dataframe(all_runs_alt, model_relabel={"RealNVP": alt_label})
    df_alt = df_alt[df_alt["model"] == alt_label]
    if df_alt.empty:
        print(f"[AVISO] Nenhuma run de RealNVP encontrada em {alt_dir}, ignorando.",
              file=sys.stderr)
        return df_main
    df_main = df_main[df_main["model"] != "RealNVP"]
    return pd.concat([df_main, df_alt], ignore_index=True)


def ordered_models(df: pd.DataFrame) -> List[str]:
    """Ordena os modelos presentes no DataFrame seguindo MODEL_ORDER, com
    quaisquer rótulos extras (ex.: 'RealNVP (mmd2)') no final."""
    present = list(df["model"].unique())
    ordered = [m for m in MODEL_ORDER if m in present]
    extra = sorted(m for m in present if m not in MODEL_ORDER)
    return ordered + extra


def color_for(model: str) -> str:
    if model in MODEL_COLORS:
        return MODEL_COLORS[model]
    # Cor determinística para rótulos extras (ex. "RealNVP (mmd2)")
    base = model.split(" (")[0]
    return MODEL_COLORS.get(base, "#8b5cf6")

#===
# ESTATÍSTICA: FRIEDMAN + NEMENYI
#===

def friedman_nemenyi(df: pd.DataFrame, metric: str = "PCS"
                     ) -> Optional[dict]:
    """
    Teste de Friedman (pareado por run_id) + pós-hoc de Nemenyi para o
    `metric` informado. Requer que todos os modelos tenham o MESMO
    conjunto de run_id (comparação pareada); se não tiverem, alinha pela
    interseção e avisa quantas runs foram descartadas.
    """
    models = ordered_models(df)
    if len(models) < 3:
        print(f"[Friedman] Menos de 3 modelos com dados,pulando teste "
              f"formal para '{metric}'.", file=sys.stderr)
        return None

    pivot = df.pivot_table(index="run_id", columns="model", values=metric)
    pivot = pivot.dropna(axis=0, how="any")  # mantém só run_ids completos em todos os modelos
    if len(pivot) < 3:
        print(f"[Friedman] Menos de 3 run_ids pareados em comum para "
              f"'{metric}', pulando teste.", file=sys.stderr)
        return None

    pivot = pivot[models]
    matrix = pivot.values.T  # shape (k modelos, n runs)
    k, n = matrix.shape

    stat, p = stats.friedmanchisquare(*[matrix[i] for i in range(k)])

    ranks = np.apply_along_axis(stats.rankdata, 0, matrix)
    avg_ranks = ranks.mean(axis=1)

    q_alpha = NEMENYI_Q005.get(k)
    if q_alpha is None:
        # Aproximação conservadora para k>10 (extrapolação linear grosseira)
        q_alpha = NEMENYI_Q005[10] + 0.06 * (k - 10)
    cd = q_alpha * np.sqrt(k * (k + 1) / (6 * n))

    pairwise = []
    for i in range(k):
        for j in range(i + 1, k):
            diff = abs(avg_ranks[i] - avg_ranks[j])
            pairwise.append({
                "model_a": models[i], "model_b": models[j],
                "rank_diff": diff, "significant": bool(diff > cd),
            })

    return {
        "metric": metric, "models": models, "n_runs_paired": n,
        "chi2": float(stat), "p_value": float(p), "df": k - 1,
        "avg_ranks": dict(zip(models, avg_ranks.tolist())),
        "means": {m: float(pivot[m].mean()) for m in models},
        "stds": {m: float(pivot[m].std()) for m in models},
        "CD": float(cd), "pairwise": pairwise,
    }

#===
# ESTATÍSTICA: NADEAU-BENGIO CORRIGIDO + HOLM-BONFERRONI
#
#===

def nadeau_bengio_holm_analysis(df: pd.DataFrame, metric: str = "PCS",
                                n_splits: int = 3, n_repeats: int = 10,
                                n_total: int = 109,
                                alpha: float = 0.05) -> Optional[List[dict]]:
    """
    Complementa friedman_nemenyi(): roda os 6 testes t pareados
    corrigidos de Nadeau-Bengio (2003) entre TODOS os pares de modelos,
    com correção de Holm-Bonferroni para as múltiplas comparações.

    Por quê isso é necessário além do Friedman-Nemenyi: os folds de uma
    CV repetida NÃO são independentes (o mesmo dado de treino se repete
    em múltiplos folds), o que subestima a variância nos testes padrão e
    infla artificialmente a significância. O Friedman-Nemenyi continua
    sendo a análise principal (visão global + CD diagram); o
    Nadeau-Bengio+Holm aqui serve como VALIDAÇÃO de que os pares
    apontados como significativamente diferentes pelo Nemenyi realmente
    diferem mesmo sob a correção de variância apropriada para CV repetida.

    n_train/n_test são derivados de n_total e n_splits (n_test ≈
    n_total/n_splits, n_train ≈ n_total - n_test), assumindo k-fold
    estratificado padrã.  NÃO precisam ser reescritos manualmente a
    cada mudança de protocolo de CV (ver descricao_C4.txt, que continha
    um erro numérico exatamente nesse cálculo).
    """
    models = ordered_models(df)
    if len(models) < 2:
        print(f"[Nadeau-Bengio] Menos de 2 modelos com dados,pulando "
              f"para '{metric}'.", file=sys.stderr)
        return None

    pivot = df.pivot_table(index="run_id", columns="model", values=metric)
    pivot = pivot.dropna(axis=0, how="any")
    n_folds = len(pivot)
    expected_folds = n_splits * n_repeats
    if n_folds != expected_folds:
        print(f"[Nadeau-Bengio] AVISO: {n_folds} folds pareados disponíveis "
              f"para '{metric}', mas n_splits*n_repeats={n_splits}*{n_repeats}="
              f"{expected_folds}. Usando n_splits/n_repeats efetivos "
              f"consistentes com os dados (n_folds={n_folds}, r=1) para não "
              f"quebrar o teste. V verifique se algum run_id foi descartado "
              f"por dados faltantes em algum modelo.", file=sys.stderr)
        n_splits_eff, n_repeats_eff = n_folds, 1
    else:
        n_splits_eff, n_repeats_eff = n_splits, n_repeats

    if n_folds < 3:
        print(f"[Nadeau-Bengio] Menos de 3 folds pareados para '{metric}' "
              f". Pulando teste.", file=sys.stderr)
        return None

    n_test = max(1, round(n_total / n_splits))
    n_train = n_total - n_test

    scores_by_model = {m: pivot[m].values for m in models}
    try:
        results = sutil.pairwise_nadeau_bengio_holm(
            scores_by_model, n_splits=n_splits_eff, n_repeats=n_repeats_eff,
            n_train=n_train, n_test=n_test, alpha=alpha,
        )
    except ValueError as exc:
        print(f"[Nadeau-Bengio] Falhou: {exc}", file=sys.stderr)
        return None

    for r in results:
        r["metric"] = metric
    return results


def table_nadeau_bengio_holm(results: Optional[List[dict]], out_dir: Path) -> Optional[pd.DataFrame]:
    """Tabela dos testes t pareados corrigidos de Nadeau-Bengio + Holm-Bonferroni."""
    if not results:
        return None
    metric = results[0]["metric"]
    rows = []
    for r in results:
        rows.append({
            "Modelo A": r["model_a"], "Modelo B": r["model_b"],
            "$\\Delta$ média": round(r["mean_diff"], 4),
            "$t$": round(r["t_stat"], 3),
            "$p$ (bruto)": round(r["p_raw"], 4),
            "$p$ (Holm)": round(r["p_holm"], 4),
            "Significativo? ($\\alpha$=0.05)": "Sim" if r["reject_holm"] else "N\\~ao",
        })
    table = pd.DataFrame(rows)

    csv_path = out_dir / f"tabela4_nadeau_bengio_holm_{metric}.csv"
    table.to_csv(csv_path, index=False)
    print(f"  Tabela salva: {csv_path}")

    tex_path = out_dir / f"tabela4_nadeau_bengio_holm_{metric}.tex"
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(
            f"% Nadeau-Bengio corrigido (2003) + Holm-Bonferroni, {len(results)} "
            f"comparações pareadas, metric={metric}\n"
        )
        f.write(table.to_latex(
            index=False, escape=False,
            caption=(
                f"Testes t pareados corrigidos de Nadeau-Bengio (2003) para "
                f"{metric}, com correção de Holm-Bonferroni para "
                f"m\\'ultiplas compara\\c{{c}}\\~oes ($\\alpha=0.05$). "
                f"Complementa o teste de Friedman-Nemenyi (Tabela "
                f"anterior), corrigindo a subestima\\c{{c}}\\~ao de "
                f"vari\\^ancia induzida pela sobreposi\\c{{c}}\\~ao dos "
                f"conjuntos de treino entre folds de uma valida\\c{{c}}\\~ao "
                f"cruzada repetida."
            ),
            label=f"tab:nadeau_bengio_holm_{metric}",
        ))
    print(f"  Tabela LaTeX salva: {tex_path}")
    return table


#===
# ESTATÍSTICA: TOST (EQUIVALÊNCIA) + BOOTSTRAP
#
#===

def checkpoint_equivalence_analysis(df_nll: pd.DataFrame, df_alt: pd.DataFrame,
                                    metric: str = "PCS",
                                    low_bound: float = -0.02,
                                    high_bound: float = 0.02,
                                    alpha: float = 0.05,
                                    n_boot: int = 10_000,
                                    ci: float = 0.95) -> Optional[dict]:
    """
    TOST + IC bootstrap para a comparação de checkpoints do RealNVP
    (critério de early-stopping nll vs. mmd2, Seção 5.3).

    Substitui a alegação de "estatisticamente indistinguíveis" (baseada
    apenas na ausência de significância no teste de Wilcoxon) por um
    teste de equivalência PRÓPRIO: TOST testa diretamente se a diferença
    média está dentro de uma margem de equivalência pré-especificada
    [low_bound, high_bound] (definida a priori em config.yaml
    stats.tost_checkpoint_equivalence. NÃO ajustar após ver o
    resultado). O IC bootstrap acompanha, para reportar a incerteza da
    diferença de forma não-paramétrica (apropriado dado N_val pequeno,
    Seção 5.4).

    Requer folds pareados por run_id entre df_nll e df_alt (mesmos
    folds/seeds, apenas o critério de early-stopping muda).
    """
    if df_nll.empty or df_alt.empty:
        print("[TOST] df_nll ou df_alt vazio.Pulando.", file=sys.stderr)
        return None

    m_nll = df_nll[["run_id", metric]].dropna().set_index("run_id")[metric]
    m_alt = df_alt[["run_id", metric]].dropna().set_index("run_id")[metric]
    common = m_nll.index.intersection(m_alt.index)
    if len(common) < 3:
        print(f"[TOST] Apenas {len(common)} folds pareados em comum "
              f"(run_id) entre nll e alt. Pulando (mínimo 3).", file=sys.stderr)
        return None

    diffs = (m_nll.loc[common] - m_alt.loc[common]).values

    tost = sutil.tost_paired_equivalence(diffs, low_bound=low_bound,
                                         high_bound=high_bound, alpha=alpha)
    boot = sutil.bootstrap_ci(diffs, n_boot=n_boot, ci=ci)

    result = {
        "metric": metric, "n_folds_paired": len(common),
        "low_bound": low_bound, "high_bound": high_bound, "alpha": alpha,
        "mean_diff": tost.mean_diff,
        "p_lower": tost.p_lower, "p_upper": tost.p_upper, "p_tost": tost.p_tost,
        "equivalent": tost.equivalent,
        "bootstrap_ci_low": boot.ci_low, "bootstrap_ci_high": boot.ci_high,
        "bootstrap_ci_level": boot.ci_level,
    }
    print(f"[TOST] {metric}: Δmédia={tost.mean_diff:+.4f} | "
         f"margem=[{low_bound:+.3f},{high_bound:+.3f}] | "
         f"p_TOST={tost.p_tost:.4f} | equivalente={tost.equivalent} | "
         f"IC-bootstrap {ci*100:.0f}%=[{boot.ci_low:+.4f},{boot.ci_high:+.4f}]")
    return result


def table_checkpoint_equivalence(result: Optional[dict], out_dir: Path) -> None:
    """Tabela/nota TOST + bootstrap para a comparação de checkpoints RealNVP."""
    if result is None:
        return
    metric = result["metric"]
    csv_path = out_dir / f"tabela5_tost_checkpoint_equivalence_{metric}.csv"
    pd.DataFrame([result]).to_csv(csv_path, index=False)
    print(f"  Tabela salva: {csv_path}")

    tex_path = out_dir / f"tabela5_tost_checkpoint_equivalence_{metric}.tex"
    verdict = ("equivalentes dentro da margem pr\\'e-especificada"
              if result["equivalent"] else
              "NÃO estabelecida como equivalentes dentro da margem "
              "pr\\'e-especificada (o TOST falhou; isso não implica que "
              "sejam diferentes, apenas que a equivalência não foi "
              "demonstrada com a potência/margem usadas)")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(
            f"% TOST (Two One-Sided Tests) para equivalência de checkpoints "
            f"RealNVP (nll vs. mmd2), metric={metric}, "
            f"n_folds_paired={result['n_folds_paired']}\n"
            f"% Margem de equivalência pré-especificada: "
            f"[{result['low_bound']}, {result['high_bound']}] "
            f"(NÃO ajustada após ver o resultado)\n"
            f"% Δmédia={result['mean_diff']:.6f} | p_TOST={result['p_tost']:.6f} "
            f"| IC-bootstrap {result['bootstrap_ci_level']*100:.0f}%="
            f"[{result['bootstrap_ci_low']:.6f}, {result['bootstrap_ci_high']:.6f}]\n"
            f"% Veredito: checkpoints {verdict}.\n"
        )
    print(f"  Nota TOST salva: {tex_path}")

#==
# FIGURAS
#==

def _savefig(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Figura salva: {path}")

# fig1_pcs_boxplot:
def fig_pcs_boxplot(df: pd.DataFrame, out_dir: Path) -> None:
    """Boxplot + pontos individuais de PCS por modelo: figura principal."""
    models = ordered_models(df)
    fig, ax = plt.subplots(figsize=(1.8 * len(models) + 2, 5))

    data = [df.loc[df["model"] == m, "PCS"].dropna().values for m in models]
    bp = ax.boxplot(data, positions=range(len(models)), widths=0.55,
                    patch_artist=True, showmeans=True,
                    medianprops={"color": "black", "lw": 1.5},
                    meanprops={"marker": "D", "markerfacecolor": "white",
                              "markeredgecolor": "black", "markersize": 6})
    for patch, m in zip(bp["boxes"], models):
        patch.set_facecolor(color_for(m))
        patch.set_alpha(0.55)

    rng = np.random.default_rng(0)
    for i, m in enumerate(models):
        y = df.loc[df["model"] == m, "PCS"].dropna().values
        x = rng.normal(i, 0.06, size=len(y))
        ax.scatter(x, y, color=color_for(m), edgecolors="white",
                  linewidths=0.4, s=26, alpha=0.85, zorder=3)

    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, rotation=15 if len(models) > 4 else 0)
    ax.set_ylabel("Physical Consistency Score (PCS)")
    ax.set_ylim(0.4, 1.02)
    ax.axhline(1.0, color="green", lw=1, ls="--", alpha=0.5)
    #ax.set_title("Comparação de PCS entre modelos (todas as execuções)")
    ax.grid(axis="y", lw=0.3, alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _savefig(fig, out_dir / "fig1_pcs_boxplot.png")

#fig2:
def fig_metric_bars_ci(df: pd.DataFrame, out_dir: Path) -> None:
    """
    Barras com IC 95% (t de Student) para as métricas-chave: PCS, TSTR R2,
    Discriminator AUC, KS médio, MMD².
    """
    metrics = [
        ("PCS", "PCS", True),
        ("tstr_r2", "TSTR $R^2$", True),
        ("discriminator_auc", "Discriminator AUC", None),
        ("ks_mean", "Mean KS", False),
        ("mmd", r"MMD$^2$", False),
    ]
    models = ordered_models(df)
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.6 * len(metrics), 4.2))

    for ax, (col, label, _higher_better) in zip(axes, metrics):
        means, cis, colors = [], [], []
        for m in models:
            vals = df.loc[df["model"] == m, col].dropna().values
            n = len(vals)
            mean = vals.mean() if n else np.nan
            if n > 1:
                se = vals.std(ddof=1) / np.sqrt(n)
                ci = stats.t.ppf(0.975, n - 1) * se
            else:
                ci = 0.0
            means.append(mean); cis.append(ci); colors.append(color_for(m))
        ax.bar(range(len(models)), means, yerr=cis, capsize=4,
              color=colors, alpha=0.75, edgecolor="black", linewidth=0.6)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(models, rotation=30, ha="right", fontsize=8)
        ax.set_title(label, fontsize=9)
        ax.grid(axis="y", lw=0.3, alpha=0.4)
        ax.spines[["top", "right"]].set_visible(False)

    #fig.suptitle("Métricas-chave por modelo (média ± IC 95%, n por modelo variável)",
    #            fontsize=11)
    fig.tight_layout()
    _savefig(fig, out_dir / "fig2_metricas_barras_ci.png")

#fig3:
def fig_npce_grouped_bar(df: pd.DataFrame, out_dir: Path) -> None:
    """Barras agrupadas de nPCE médio por índice físico e por modelo."""
    models = ordered_models(df)
    x = np.arange(len(PHYSICAL_INDICES))
    w = 0.8 / max(len(models), 1)
    fig, ax = plt.subplots(figsize=(11, 5))

    for i, m in enumerate(models):
        sub = df[df["model"] == m]
        vals = [sub[f"nPCE_{idx}"].mean() for idx in PHYSICAL_INDICES]
        errs = [sub[f"nPCE_{idx}"].std() for idx in PHYSICAL_INDICES]
        offset = (i - len(models) / 2 + 0.5) * w
        ax.bar(x + offset, vals, w, yerr=errs, capsize=2, label=m,
              color=color_for(m), alpha=0.82, edgecolor="white", linewidth=0.5)

    ax.axhline(0.10, color="darkorange", lw=1.3, ls="--", label="nPCE=10% (warning)")
    ax.axhline(0.20, color="crimson", lw=1.3, ls="--", label="nPCE=20% (high)")
    ax.set_xticks(x)
    ax.set_xticklabels([INDEX_LABELS[i] for i in PHYSICAL_INDICES], fontsize=11)
    ax.set_ylabel("Mean nPCE (± DP)")
    #ax.set_title("Erro de Consistência Física normalizado por índice e modelo")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(axis="y", lw=0.3, alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _savefig(fig, out_dir / "fig3_nPCE_por_indice.png")

#fig4:
def fig_cd_diagram_0(result: dict, out_dir: Path, metric_label: str) -> None:
    """
    Diagrama de Diferença Crítica (Critical Difference / Demšar, 2006):
    posiciona os modelos por rank médio numa reta, com uma barra do
    tamanho do CD e conectando (barra horizontal) os grupos que NÃO
    diferem significativamente entre si.
    """
    models = result["models"]
    ranks = result["avg_ranks"]
    cd = result["CD"]
    k = len(models)

    order = sorted(models, key=lambda m: ranks[m])
    rank_vals = [ranks[m] for m in order]

    fig, ax = plt.subplots(figsize=(8, 1.6 + 0.4 * k))
    lo, hi = 1, k
    ax.plot([lo, hi], [1, 1], color="black", lw=1)
    for r in range(lo, hi + 1):
        ax.plot([r, r], [0.95, 1.05], color="black", lw=1)
        ax.text(r, 1.12, f"{r}", ha="center", fontsize=9)

    for i, m in enumerate(order):
        y_text = 0.6 - 0.12 * (i % 2)
        ax.plot([rank_vals[i], rank_vals[i]], [1, 0.85 - 0.1 * (i % 2)],
               color=color_for(m), lw=1.2)
        ax.text(rank_vals[i], y_text, f"{m}\n(rank={rank_vals[i]:.2f})",
               ha="center", fontsize=8.5, color=color_for(m), fontweight="bold")

    # Barra de CD
    cd_y = 1.35
    ax.plot([lo, lo + cd], [cd_y, cd_y], color="black", lw=2)
    ax.text(lo + cd / 2, cd_y + 0.08, f"CD = {cd:.3f}", ha="center", fontsize=9)

    # Conecta grupos não significativamente diferentes
    groups = []
    sorted_pairs = sorted(
        [(m, ranks[m]) for m in order], key=lambda t: t[1])
    i = 0
    while i < len(sorted_pairs):
        j = i
        while (j + 1 < len(sorted_pairs) and
               sorted_pairs[j + 1][1] - sorted_pairs[i][1] <= cd):
            j += 1
        if j > i:
            groups.append((sorted_pairs[i][1], sorted_pairs[j][1]))
        i = j + 1
    for gi, (r0, r1) in enumerate(groups):
        y = 1.20 + 0.06 * gi
        ax.plot([r0, r1], [y, y], color="gray", lw=3, alpha=0.7, solid_capstyle="round")

    ax.set_xlim(lo - 0.5, hi + 0.5)
    ax.set_ylim(-0.1, 1.7)
    ax.axis("off")
    ax.set_title(f"Diagrama de Diferença Crítica: {metric_label}\n"
                f"(Friedman $\\chi^2$={result['chi2']:.2f}, p={result['p_value']:.4f}, "
                f"n={result['n_runs_paired']} folds pareados)", fontsize=10)
    fig.tight_layout()
    _savefig(fig, out_dir / f"fig4_diagrama_diferenca_critica_{result['metric']}.png")


def fig_cd_diagram(result: dict, out_dir: Path, metric_label: str) -> None:
    """
    Diagrama de Diferença Crítica (Critical Difference / Demšar, 2006):
    posiciona os modelos por rank médio numa reta, com uma barra do
    tamanho do CD e conectando (barra horizontal) os grupos que NÃO
    diferem significativamente entre si.
    """
    models = result["models"]
    ranks = result["avg_ranks"]
    cd = result["CD"]
    k = len(models)

    order = sorted(models, key=lambda m: ranks[m])
    rank_vals = [ranks[m] for m in order]

    # Ajusta o tamanho da figura baseado no número de modelos
    # e no comprimento dos nomes
    max_name_len = max(len(m) for m in order)
    fig_width = max(8, 5 + 0.5 * max_name_len)  # Aumenta largura para nomes longos
    fig_height = 1.6 + 0.5 * k  # Aumenta altura para mais espaço vertical

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    lo, hi = 1, k

    # Linha principal do diagrama
    ax.plot([lo, hi], [1, 1], color="black", lw=1.5)

    # Marcadores de rank no eixo
    for r in range(lo, hi + 1):
        ax.plot([r, r], [0.95, 1.05], color="black", lw=1)
        ax.text(r, 1.12, f"{r}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    #Posicionamento vertical dos modelos com espaçamento adequado
    # e alternância para evitar sobreposição
    vertical_positions = []
    for i in range(k):
        # Posições alternadas com espaçamento maior
        if i % 2 == 0:
            y_pos = 0.65 - 0.15 * (i // 2)
        else:
            y_pos = 0.85 - 0.15 * (i // 2)
        vertical_positions.append(y_pos)

    #Ajusta as posições para evitar sobreposição extrema
    # Se houver muitas sobreposições, redistribui uniformemente
    if k > 4:
        # Distribuição uniforme no espaço disponível
        vertical_positions = np.linspace(0.85, 0.15, k)

    for i, m in enumerate(order):
        y_line = 0.85 - 0.1 * (i % 2)
        y_text = vertical_positions[i]

        # Linha vertical do modelo ao eixo
        ax.plot([rank_vals[i], rank_vals[i]], [1, y_line],
                color=color_for(m), lw=1.5, alpha=0.7)

        #Texto do modelo com posicionamento horizontal ajustado
        # Adiciona um pequeno offset horizontal para evitar sobreposição
        x_offset = 0.0
        # Verifica se há modelos com ranks muito próximos
        for j in range(i):
            if abs(rank_vals[i] - rank_vals[j]) < 0.3:
                x_offset = 0.15 if i % 2 == 0 else -0.15

        # Texto com o nome do modelo e seu rank
        ax.text(rank_vals[i] + x_offset, y_text,
                f"{m}\n(rank={rank_vals[i]:.2f})",
                ha='center' if x_offset == 0 else ('left' if x_offset > 0 else 'right'),
                va='center',
                fontsize=9,
                color=color_for(m),
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85, edgecolor="none"))

    # Barra de CD (Critical Difference)
    cd_y = 1.35
    ax.plot([lo, lo + cd], [cd_y, cd_y], color="black", lw=2.5)
    ax.plot([lo, lo], [cd_y - 0.05, cd_y + 0.05], color="black", lw=1.5)
    ax.plot([lo + cd, lo + cd], [cd_y - 0.05, cd_y + 0.05], color="black", lw=1.5)
    ax.text(lo + cd / 2, cd_y + 0.08, f"CD = {cd:.3f}",
            ha="center", va="bottom", fontsize=10, fontweight="bold")

    #Conecta grupos não significativamente diferentes
    groups = []
    sorted_pairs = sorted([(m, ranks[m]) for m in order], key=lambda t: t[1])
    i = 0
    while i < len(sorted_pairs):
        j = i
        while (j + 1 < len(sorted_pairs) and
               sorted_pairs[j + 1][1] - sorted_pairs[i][1] <= cd):
            j += 1
        if j > i:
            groups.append((sorted_pairs[i][1], sorted_pairs[j][1]))
        i = j + 1

    #Desenha grupos com espaçamento adequado
    for gi, (r0, r1) in enumerate(groups):
        y = 1.20 - 0.06 * gi  # Inverte direção para não sobrepor com textos
        ax.plot([r0, r1], [y, y], color="gray", lw=3, alpha=0.6, solid_capstyle="round")
        # Adiciona pequenas marcas nas extremidades
        ax.plot([r0, r0], [y - 0.03, y + 0.03], color="gray", lw=2, alpha=0.6)
        ax.plot([r1, r1], [y - 0.03, y + 0.03], color="gray", lw=2, alpha=0.6)

    # Ajusta limites para acomodar textos longos
    x_margin = max(0.5, 0.3 * max([len(m) for m in order]) / 10)
    ax.set_xlim(lo - x_margin, hi + x_margin)
    ax.set_ylim(-0.3, 1.8)
    ax.axis("off")

    fig.tight_layout()
    _savefig(fig, out_dir / f"fig4_diagrama_diferenca_critica_{result['metric']}.png")

#fig5:
def fig_pcs_vs_tstr(df: pd.DataFrame, out_dir: Path) -> None:
    """Dispersão PCS x TSTR R^2, colorido por modelo, mostra se os dois
    eixos (consistência física vs utilidade preditiva) divergem."""
    models = ordered_models(df)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for m in models:
        sub = df[df["model"] == m]
        ax.scatter(sub["PCS"], sub["tstr_r2"], label=m, color=color_for(m),
                  s=45, alpha=0.75, edgecolors="white", linewidths=0.5)
    ax.axhline(0, color="gray", lw=0.8, ls=":")
    ax.set_xlabel("PCS (Physical Consistency)")
    ax.set_ylabel(r"TSTR $R^2$ (Downstream Predictive Utility)")
    #ax.set_title("PCS vs. TSTR $R^2$ por execução")
    ax.legend(fontsize=9)
    ax.grid(lw=0.3, alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _savefig(fig, out_dir / "fig5_pcs_vs_tstr_scatter.png")

#fig6:
def fig_fold_difficulty(df: pd.DataFrame, out_dir: Path) -> None:
    """
    PCS por run_id (fold) e por modelo, diagnóstico de "folds difíceis"
    (partições de teste sistematicamente mais duras para todas as
    arquiteturas, independente de instabilidade de treino).
    """
    models = ordered_models(df)
    fig, ax = plt.subplots(figsize=(12, 5))
    for m in models:
        sub = df[df["model"] == m].sort_values("run_id")
        ax.plot(sub["run_id"], sub["PCS"], marker="o", ms=4, lw=1.3,
               label=m, color=color_for(m), alpha=0.85)

    mean_pcs_per_run = df.groupby("run_id")["PCS"].mean()
    hardest = mean_pcs_per_run.idxmin()
    ax.axvline(hardest, color="red", lw=1.2, ls="--", alpha=0.5,
               label=f"Hardest fold (average across models): run {int(hardest)}")
    ax.set_xlabel("run_id (fold)")
    ax.set_ylabel("PCS")
    #ax.set_title("PCS por fold/execução: diagnóstico de dificuldade sistemática do fold")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(lw=0.3, alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _savefig(fig, out_dir / "fig6_pcs_por_fold.png")

#Fig7:
def fig_realnvp_criterion_compare(df_main_only_nll: pd.DataFrame,
                                  df_alt: pd.DataFrame,
                                  alt_label: str, out_dir: Path,
                                  main_label: str = "RealNVP (nll)") -> None:
    """Compara RealNVP sob dois critérios de early stopping lado a lado
    (violin/box), só gerada se --realnvp_alt_dir foi fornecido.

    `main_label` era hardcoded como "RealNVP (nll)" independente
    do que de fato estivesse em `df_main_only_nll`. Se o chamador
    passasse `alt_label` igual a esse valor hardcoded (ex.: quando o
    pipeline principal na verdade usa criterion=mmd2, não nll), as duas
    séries colidiam sob a mesma chave `_grupo` e o gráfico misturava os
    dois grupos, produzindo Δmean=0 espúrio. Agora `main_label` é
    parâmetro explícito (default mantido por compatibilidade), e ambas
    as strings devem ser fornecidas pelo chamador, garantidamente
    distintas."""
    if main_label == alt_label:
        raise ValueError(
            f"main_label e alt_label não podem ser iguais ({main_label!r}) "
            f"-- isso mistura os dois grupos sob a mesma chave e corrompe "
            f"o gráfico silenciosamente (bug já visto em produção)."
        )
    combined = pd.concat([
        df_main_only_nll.assign(_grupo=main_label),
        df_alt.assign(_grupo=alt_label),
    ], ignore_index=True)

    fig, ax = plt.subplots(figsize=(6, 5))
    groups = [main_label, alt_label]
    data = [combined.loc[combined["_grupo"] == g, "PCS"].dropna().values for g in groups]
    bp = ax.boxplot(data, positions=[0, 1], widths=0.5, patch_artist=True,
                    showmeans=True, medianprops={"color": "black"})
    for patch, g in zip(bp["boxes"], groups):
        patch.set_facecolor("#e07c2a" if "nll" in g else "#8b5cf6")
        patch.set_alpha(0.6)
    rng = np.random.default_rng(1)
    for i, g in enumerate(groups):
        y = combined.loc[combined["_grupo"] == g, "PCS"].dropna().values
        ax.scatter(rng.normal(i, 0.05, size=len(y)), y, s=30, alpha=0.8,
                  color="black", zorder=3)
    ax.set_xticks([0, 1]); ax.set_xticklabels(groups)
    ax.set_ylabel("PCS")
    ax.set_ylim(0.6, 1.02)
    #ax.set_title("RealNVP: critério de early stopping NLL vs MMD²")
    ax.grid(axis="y", lw=0.3, alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)

    m0, m1 = data[0].mean(), data[1].mean()
    ax.text(0.5, 0.05, f"Δ mean = {m1 - m0:+.4f}", transform=ax.transAxes,
           ha="center", fontsize=9, style="italic")
    fig.tight_layout()
    _savefig(fig, out_dir / "fig7_realnvp_criterio_nll_vs_mmd2.png")

#===
# TABELAS
#===

def table_summary(df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """Tabela-resumo (média ± DP) de todas as métricas-chave por modelo."""
    models = ordered_models(df)
    # Labels em LaTeX puro (sem Unicode bruto), compatíveis com pdflatex
    # padrão (sem exigir XeLaTeX/LuaLaTeX para os símbolos gregos/Delta).
    metrics = [
        ("PCS", "PCS"), ("GPCI", "GPCI"), ("ks_mean", "KS m\\'edio"),
        ("mmd", "MMD$^2$"), ("r2_corr", "$R^2$(Corr)"),
        ("tstr_r2", "TSTR $R^2$"), ("trts_r2", "TRTS $R^2$"),
        ("discriminator_auc", "AUC discrim."),
        ("ratio_RaTh_delta_pct", "$\\Delta$(Ra/Th) \\%"),
        ("delta_rho_IG_Raeq", "$\\Delta\\rho(I_\\gamma,Ra_{eq})$"),
    ]
    rows = []
    for m in models:
        sub = df[df["model"] == m]
        row = {"Modelo": m, "n": len(sub)}
        for col, label in metrics:
            vals = sub[col].dropna()
            row[label] = f"{vals.mean():.4f} $\\pm$ {vals.std():.4f}" if len(vals) else "---"
        rows.append(row)
    table = pd.DataFrame(rows)

    csv_path = out_dir / "tabela1_resumo_metricas.csv"
    table.to_csv(csv_path, index=False)
    print(f"  Tabela salva: {csv_path}")

    tex_path = out_dir / "tabela1_resumo_metricas.tex"
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(table.to_latex(index=False, escape=False,
                               caption="Resumo comparativo das métricas-chave "
                                       "por modelo (média $\\pm$ desvio-padrão). "
                                       "Compilar com pdflatex padrão (sem "
                                       "necessidade de XeLaTeX/LuaLaTeX).",
                               label="tab:resumo_metricas"))
    print(f"  Tabela LaTeX salva: {tex_path}")
    return table


def table_npce_by_index(df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """Tabela de nPCE médio por índice físico e modelo."""
    models = ordered_models(df)
    rows = []
    for m in models:
        sub = df[df["model"] == m]
        row = {"Modelo": m}
        for idx in PHYSICAL_INDICES:
            vals = sub[f"nPCE_{idx}"].dropna()
            row[idx] = round(vals.mean(), 3) if len(vals) else np.nan
        rows.append(row)
    table = pd.DataFrame(rows)
    csv_path = out_dir / "tabela2_nPCE_por_indice.csv"
    table.to_csv(csv_path, index=False)
    print(f"  Tabela salva: {csv_path}")
    tex_path = out_dir / "tabela2_nPCE_por_indice.tex"
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(table.to_latex(index=False,
                               caption="nPCE médio por índice físico e modelo.",
                               label="tab:npce_indice"))
    print(f"  Tabela LaTeX salva: {tex_path}")
    return table


def table_significance(result: Optional[dict], out_dir: Path) -> Optional[pd.DataFrame]:
    """Tabela de significância pareada (Nemenyi) a partir do resultado de friedman_nemenyi()."""
    if result is None:
        return None
    rows = []
    for p in result["pairwise"]:
        rows.append({
            "Modelo A": p["model_a"], "Modelo B": p["model_b"],
            "$|\\Delta\\text{rank}|$": round(p["rank_diff"], 3),
            "CD ($\\alpha$=0.05)": round(result["CD"], 3),
            "Significativo?": "Sim" if p["significant"] else "N\\~ao",
        })
    table = pd.DataFrame(rows)
    csv_path = out_dir / f"tabela3_significancia_{result['metric']}.csv"
    table.to_csv(csv_path, index=False)
    print(f"  Tabela salva: {csv_path}")

    tex_path = out_dir / f"tabela3_significancia_{result['metric']}.tex"
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(
            f"% Friedman: chi2={result['chi2']:.4f}, df={result['df']}, "
            f"p={result['p_value']:.6f}, n={result['n_runs_paired']} folds pareados\n"
        )
        f.write(table.to_latex(index=False, escape=False,
                               caption=f"Teste post-hoc de Nemenyi ($\\alpha=0.05$) "
                                       f"para {result['metric']}, ap\\'os Friedman "
                                       f"($\\chi^2={result['chi2']:.2f}$, "
                                       f"$p={result['p_value']:.4f}$).",
                               label=f"tab:nemenyi_{result['metric']}"))
    print(f"  Tabela LaTeX salva: {tex_path}")
    return table

#==
# MAIN function
#==

def main() -> None:
    p = argparse.ArgumentParser(
        description="Gera figuras e tabelas comparativas para a seção de "
                    "Resultados Experimentais (Grupo A: CTGAN/TVAE/WGAN-GP/RealNVP).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos:
  python plots_results.py --results_dir outputs_grupo_A_2

  python plots_results.py --results_dir outputs_grupo_A_2 \\
      --realnvp_alt_dir outputs_grupo_A_2_realnvp_mmd2 \\
      --realnvp_alt_label "RealNVP (mmd2)"
        """)

    #  OBS:  outputs_grupo_A_2 é o folder dos resultados dos runs (já treinados)

    p.add_argument("--results_dir", type=Path, required=True,
                   help="Pasta de saída do pipeline (contém all_runs_summary.json)")
    p.add_argument("--out_dir", type=Path, default=Path("figuras_resultados"),
                   help="Pasta onde salvar figuras/tabelas (default: figuras_resultados/)")
    p.add_argument("--realnvp_alt_dir", type=Path, default=None,
                   help="Pasta alternativa com um rerun do RealNVP (ex.: "
                        "criterion=mmd2) para comparação dedicada")
    p.add_argument("--realnvp_alt_label", type=str, default="RealNVP (alt)",
                   help="Rótulo para o RealNVP alternativo nos gráficos")
    p.add_argument("--metric_stat_test", type=str, default="PCS",
                   help="Métrica usada no teste de Friedman/Nemenyi e no "
                        "diagrama de diferença crítica (default: PCS)")

    # [Apontamento 1] Nadeau-Bengio + Holm-Bonferroni.
    p.add_argument("--n_total", type=int, default=109,
                   help="Tamanho total do dataset (N), usado para derivar "
                        "n_train/n_test do teste de Nadeau-Bengio a partir "
                        "de --cv_n_splits (default: 109).")
    p.add_argument("--cv_n_splits", type=int, default=3,
                   help="experiment.cv.n_splits usado na run (default: 3, "
                        "protocolo de 30 folds k=3 x r=10).")
    p.add_argument("--cv_n_repeats", type=int, default=10,
                   help="experiment.cv.n_repeats usado na run (default: 10).")
    p.add_argument("--skip_nadeau_bengio", action="store_true", default=False,
                   help="Pula o teste de Nadeau-Bengio + Holm-Bonferroni "
                        "(Apontamento 1).")

    # [Apontamento 5] TOST + bootstrap para equivalência de checkpoints.
    p.add_argument("--tost_low_bound", type=float, default=-0.02,
                   help="Margem de equivalência inferior para o TOST "
                        "(Apontamento 5), pré-especificada a priori.")
    p.add_argument("--tost_high_bound", type=float, default=0.02,
                   help="Margem de equivalência superior para o TOST.")
    p.add_argument("--tost_alpha", type=float, default=0.05)
    p.add_argument("--bootstrap_n", type=int, default=10_000)
    p.add_argument("--bootstrap_ci", type=float, default=0.95)

    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest: List[str] = []

    print(f"[1/6]Carregando resultados de: {args.results_dir}")
    all_runs_main = load_all_runs(args.results_dir)
    df_main = build_dataframe(all_runs_main)
    df = merge_realnvp_alt(df_main.copy(), args.realnvp_alt_dir, args.realnvp_alt_label)
    print(f"Modelos encontrados: {ordered_models(df)} "
         f"(n de runs: {df.groupby('model').size().to_dict()})")

    print("[2/6]Gerando figuras comparativas principais...")
    fig_pcs_boxplot(df, args.out_dir)
    fig_metric_bars_ci(df, args.out_dir)
    fig_npce_grouped_bar(df, args.out_dir)
    fig_pcs_vs_tstr(df, args.out_dir)
    fig_fold_difficulty(df, args.out_dir)

    print(f"[3/7]Teste de Friedman + Nemenyi (métrica: {args.metric_stat_test})...")
    result = friedman_nemenyi(df, metric=args.metric_stat_test)
    if result is not None:
        print(f"chi2={result['chi2']:.4f}  p={result['p_value']:.6f}  "
             f"CD={result['CD']:.4f}  n_folds_pareados={result['n_runs_paired']}")
        fig_cd_diagram(result, args.out_dir, args.metric_stat_test)
    else:
        print("[pulado, ver aviso acima]")

    nb_result = None
    if args.skip_nadeau_bengio:
        print("[4/7]skip_nadeau_bengio: pulando Nadeau-Bengio + Holm-Bonferroni.")
    else:
        print(f"[4/7] Nadeau-Bengio corrigido + Holm-Bonferroni "
             f"(métrica: {args.metric_stat_test}, validação do Friedman-Nemenyi "
             f"acima, Apontamento 1)...")
        nb_result = nadeau_bengio_holm_analysis(
            df, metric=args.metric_stat_test,
            n_splits=args.cv_n_splits, n_repeats=args.cv_n_repeats,
            n_total=args.n_total,
        )
        if nb_result is not None:
            for r in nb_result:
                print(f"      {r['model_a']:10s} vs {r['model_b']:10s} | "
                     f"Δ={r['mean_diff']:+.4f}  t={r['t_stat']:+.3f}  "
                     f"p_raw={r['p_raw']:.4f}  p_holm={r['p_holm']:.4f}  "
                     f"sig={r['reject_holm']}")
        else:
            print("[pulado. Ver aviso acima]")

    if args.realnvp_alt_dir is not None:
        print(f"[5/7] Comparação dedicada RealNVP (critério original vs {args.realnvp_alt_label})...")
        df_nll_only = df_main[df_main["model"] == "RealNVP"]
        df_alt_only = df[df["model"] == args.realnvp_alt_label]
        tost_result = None
        if not df_nll_only.empty and not df_alt_only.empty:
            fig_realnvp_criterion_compare(df_nll_only, df_alt_only,
                                          args.realnvp_alt_label, args.out_dir)
            print(f"TOST + bootstrap (equivalência de checkpoints, "
                 f"Apontamento 5, margem=[{args.tost_low_bound:+.3f},"
                 f"{args.tost_high_bound:+.3f}]).......")
            tost_result = checkpoint_equivalence_analysis(
                df_nll_only, df_alt_only, metric=args.metric_stat_test,
                low_bound=args.tost_low_bound, high_bound=args.tost_high_bound,
                alpha=args.tost_alpha, n_boot=args.bootstrap_n, ci=args.bootstrap_ci,
            )
        else:
            print("[pulado. RealNVP ausente em uma das duas pastas]")
    else:
        tost_result = None
        print("[5/7] --realnvp_alt_dir não fornecido, pulando comparação de critério "
             "(e o TOST de equivalência associado).")

    print("[6/7] Gerando tabelas.......")
    table_summary(df, args.out_dir)
    table_npce_by_index(df, args.out_dir)
    table_significance(result, args.out_dir)
    table_nadeau_bengio_holm(nb_result, args.out_dir)
    table_checkpoint_equivalence(tost_result, args.out_dir)

    print("[7/7] Escrevendo manifest........")
    manifest = sorted(str(p_.name) for p_ in args.out_dir.glob("*") if p_.is_file())
    with open(args.out_dir / "figures_manifest.txt", "w", encoding="utf-8") as f:
        f.write("Arquivos gerados por plots_results.py:\n\n")
        for name in manifest:
            f.write(f"  - {name}\n")
    print(f"\nConcluído. {len(manifest)} arquivos em: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()




# Finished.

