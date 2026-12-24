"""
generate_results.py

Gera TODAS as figuras e tabelas do Experimento 2 (Grupo A) a partir das
saídas já treinadas por `train_group_A.py`,reescrita de `plots_results.py`
com visualizações adicionais mais sofisticadas e integração das 3 runs
(protocolo principal, sensibilidade C4, ablation RealNVP nll) e da análise
de memorização (`evaluate_memorization.py`) num único relatório, quando
disponíveis.

Não re-treina nada,só lê `all_runs_summary.json` (e, opcionalmente, os
CSVs gerados por `evaluate_memorization.py`).

USO MÍNIMO (só o protocolo principal)
    python generate_results.py --main_dir ../results_uncond/main_30folds \\
        --out_dir ../results_uncond/report

USO COMPLETO (as 3 runs + memorização, quando existirem)
    python generate_results.py \\
        --main_dir ../results_uncond/main_30folds \\
        --c4_dir ../results_uncond/sensitivity_c4_wgan_gp \\
        --realnvp_nll_dir ../results_uncond/realnvp_nll_check \\
        --memorization_dir ../results_uncond/main_30folds/memorization \\
        --out_dir ../results_uncond/report

Cada uma das 4 fontes (--c4_dir, --realnvp_nll_dir, --memorization_dir) é
OPCIONAL: se a pasta não existir ainda (ex.: a run correspondente ainda
está rodando), a seção de figuras associada é pulada com um aviso, e o
restante do relatório é gerado normalmente, o script nunca falha por
uma fonte estar ausente.
"""

from __future__ import annotations

import argparse
import paths_cfg
import mpl_compat
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

import stats_utils as sutil

# Reaproveita, sem duplicar, toda a infraestrutura já testada em
# plots_results.py: carregamento, dataframe longo, Friedman/Nemenyi,
# Nadeau-Bengio+Holm, TOST de checkpoint, e as figuras "clássicas" já
# validadas nesta pesquisa.
import plots_results as pr

DPI = 300
ARCHITECTURES = ("CTGAN", "TVAE", "WGAN-GP", "RealNVP")
ARCH_COLORS = {"CTGAN": "#1f77b4", "TVAE": "#d62728", "WGAN-GP": "#2ca02c", "RealNVP": "#ff7f0e"}


#==
# CARREGAMENTO (reaproveitando plots_results.py)
#==

def load_main(main_dir: Path) -> pd.DataFrame:
    all_runs = pr.load_all_runs(main_dir)
    return pr.build_dataframe(all_runs)


def load_optional_summary(results_dir: Optional[Path], expected_model: Optional[str] = None
                          ) -> Optional[pd.DataFrame]:
    """Carrega um all_runs_summary.json de uma pasta opcional (C4 ou
    RealNVP-nll), retornando None (com aviso) se a pasta/arquivo não
    existir -- nunca lança exceção, para que o restante do relatório
    continue sendo gerado."""
    if results_dir is None:
        return None
    summary_path = results_dir / "all_runs_summary.json"
    if not summary_path.exists():
        print(f"[AVISO] {summary_path} não encontrado. Seção associada será pulada "
             f"(a run provavelmente ainda não terminou).", file=sys.stderr)
        return None
    all_runs = pr.load_all_runs(results_dir)
    df = pr.build_dataframe(all_runs)
    if expected_model is not None:
        df = df[df["model"] == expected_model]
    return df


def load_memorization(memorization_dir: Optional[Path]) -> Optional[pd.DataFrame]:
    if memorization_dir is None:
        return None
    csv_path = memorization_dir / "memorization_summary.csv"
    if not csv_path.exists():
        print(f"[AVISO] {csv_path} não encontrado. Seção de memorização será pulada "
             f"(rode evaluate_memorization.py primeiro).", file=sys.stderr)
        return None
    return pd.read_csv(csv_path)


#==
# FIGURA: RADAR MULTI-MÉTRICA
#==

def fig_radar_multimetric(df: pd.DataFrame, out_dir: Path) -> None:
    """
    Radar chart com 5 eixos normalizados para [0,1] (1 = melhor):
    PCS, TSTR R2 (GBR), 1-AUC (distância do discriminador ao ideal),
    1-MMD2 (normalizado pelo pior valor observado), 1-KS (idem).
    Dá uma leitura "de relance" de qual modelo é mais forte em cada eixo,
    sem substituir as tabelas com os números exatos.
    """
    metrics = {
        "PCS": ("PCS", False),
        "TSTR $R^2$": ("tstr_r2", False),
        "1 - AUC": ("discriminator_auc", True),
        "1 - MMD²": ("mmd", True),
        "1 - KS": ("ks_mean", True),
    }
    models = pr.ordered_models(df)
    if not models:
        return

    agg = df.groupby("model")[[v[0] for v in metrics.values()]].mean()
    normed = pd.DataFrame(index=agg.index)
    for label, (col, invert) in metrics.items():
        if col not in agg.columns:
            continue
        vals = agg[col]
        lo, hi = vals.min(), vals.max()
        span = (hi - lo) if hi > lo else 1.0
        scaled = (vals - lo) / span
        normed[label] = (1 - scaled) if invert else scaled

    labels = list(normed.columns)
    n_axes = len(labels)
    angles = np.linspace(0, 2 * np.pi, n_axes, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(6.5, 6.5), subplot_kw={"polar": True}, constrained_layout=True)
    for model in models:
        if model not in normed.index:
            continue
        values = normed.loc[model].tolist()
        values += values[:1]
        color = ARCH_COLORS.get(model, "#7f7f7f")
        ax.plot(angles, values, color=color, linewidth=2, label=model)
        ax.fill(angles, values, color=color, alpha=0.08)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_yticklabels([])
    #ax.set_title("Perfil multi-métrica por arquitetura\n(cada eixo normalizado 0-1; mais externo = melhor)",
    #             fontsize=11, pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=9)

    path = out_dir / "fig_radar_multimetric.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Figura salva: {path}")


#=
# FIGURA: TSTR POR REGRESSOR (OLS vs GBR vs XGBoost)
#=

def fig_tstr_by_regressor(all_runs: Dict[str, List[dict]], out_dir: Path) -> None:
    """
    Barras agrupadas de TSTR R² por regressor (OLS/GBR/XGBoost) e por
    modelo. Preenche uma lacuna real: as tabelas "clássicas" só mostram
    o GBR (chave legada tstr_r2); a suíte completa só existe dentro de
    tstr_by_regressor em cada resultado por fold, sem nenhuma figura
    dedicada até agora.
    """
    rows = []
    for model, runs in all_runs.items():
        for r in runs:
            for reg_name, vals in r.get("tstr_by_regressor", {}).items():
                rows.append({"model": model, "regressor": reg_name, "tstr_r2": vals["tstr_r2"]})
    if not rows:
        print("[fig_tstr_by_regressor] Nenhum dado tstr_by_regressor encontrado. Pulando.",
             file=sys.stderr)
        return

    df_reg = pd.DataFrame(rows)
    models = [m for m in ARCHITECTURES if m in df_reg["model"].unique()]
    regressors = [r for r in ("ols", "gbr", "xgboost") if r in df_reg["regressor"].unique()]
    if not regressors:
        return

    means = df_reg.groupby(["model", "regressor"])["tstr_r2"].mean().unstack()
    stds = df_reg.groupby(["model", "regressor"])["tstr_r2"].std().unstack()

    fig, ax = plt.subplots(figsize=(7.5, 4.5), constrained_layout=True)
    x = np.arange(len(models))
    width = 0.8 / len(regressors)
    reg_colors = {"ols": "#9467bd", "gbr": "#8c564b", "xgboost": "#17becf"}
    for i, reg in enumerate(regressors):
        vals = [means.loc[m, reg] if m in means.index and reg in means.columns else np.nan for m in models]
        errs = [stds.loc[m, reg] if m in stds.index and reg in stds.columns else 0 for m in models]
        ax.bar(x + i * width - (len(regressors) - 1) * width / 2, vals, width,
              yerr=errs, capsize=3, label=reg.upper(), color=reg_colors.get(reg, "#999999"), alpha=0.85)

    ax.set_xticks(x); ax.set_xticklabels(models)
    ax.set_ylabel("\\textsf{TSTR} $R^2$" if False else "TSTR $R^2$}")
    #ax.set_title("Utilidade downstream (TSTR) por regressor. Sensibilidade à escolha de modelo")
    ax.legend(title="Regressor", fontsize=9)
    ax.axhline(0, color="gray", linewidth=0.8)

    path = out_dir / "fig_tstr_by_regressor.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Figura salva: {path}")


#=
# FIGURA:HEATMAP nPCE (índice x modelo)
#==

def fig_npce_heatmap(df: pd.DataFrame, out_dir: Path) -> None:
    indices = ["Raeq", "Theq", "Keq", "IG", "IA", "IB"]
    cols = [f"nPCE_{k}" for k in indices]
    cols = [c for c in cols if c in df.columns]
    if not cols:
        return
    models = pr.ordered_models(df)
    mat = df.groupby("model")[cols].mean().reindex(models)
    mat.columns = [c.replace("nPCE_", "") for c in mat.columns]

    fig, ax = plt.subplots(figsize=(6.5, 3.5), constrained_layout=True)
    im = ax.imshow(mat.values, cmap="RdYlGn_r", aspect="auto", vmin=0, vmax=max(0.25, mat.values.max()))
    ax.set_xticks(range(len(mat.columns))); ax.set_xticklabels(mat.columns)
    ax.set_yticks(range(len(mat.index))); ax.set_yticklabels(mat.index)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.values[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center",
                   color="white" if v > 0.15 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, label="Mean nPCE (lower is better)")
    #ax.set_title("nPCE por índice físico e arquitetura")

    path = out_dir / "fig_npce_heatmap.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Figura salva: {path}")


#==
# FIGURA:MATRIZ PCS (modelo x fold)
#==

def fig_pcs_fold_matrix(df: pd.DataFrame, out_dir: Path) -> None:
    """Heatmap completo de PCS por (modelo, fold), permite localizar
    visualmente, de uma vez, quais folds são difíceis para todos os
    modelos (coluna inteira escura) versus difíceis só para um modelo
    específico (célula isolada escura)."""
    models = pr.ordered_models(df)
    if not models:
        return
    pivot = df.pivot_table(index="model", values="PCS", columns="run_id").reindex(models)

    fig, ax = plt.subplots(figsize=(max(8, pivot.shape[1] * 0.35), 3.2), constrained_layout=True)
    im = ax.imshow(pivot.values, cmap="RdYlGn", aspect="auto", vmin=0.5, vmax=1.0)
    ax.set_yticks(range(len(pivot.index))); ax.set_yticklabels(pivot.index)
    ax.set_xticks(range(pivot.shape[1]))
    ax.set_xticklabels([int(c) for c in pivot.columns], fontsize=7, rotation=90)
    ax.set_xlabel("Fold (run_id)")
    fig.colorbar(im, ax=ax, label="PCS", shrink=0.8)
    #ax.set_title("Mapa de dificuldade: PCS por modelo e fold")

    path = out_dir / "fig_pcs_fold_matrix.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figura salva: {path}")


#==
# FIGURA:NEMENYI vs NADEAU-BENGIO (a tensão metodológica)
#==

def fig_significance_comparison(nemenyi_result: dict, nb_result: List[dict], out_dir: Path) -> None:
    """
    Visualiza lado a lado, para os 6 pares de modelos, o p-valor bruto
    do Nemenyi (via |Δrank|/CD como proxy de "quão além do limiar")
    contra o p_holm do Nadeau-Bengio -- a discrepância entre as duas
    análises é, ela mesma, um achado documentado no manuscrito.
    """
    if not nemenyi_result or not nb_result:
        return
    pairs_nb = {(r["model_a"], r["model_b"]): r["p_holm"] for r in nb_result}
    # pairwise do Nemenyi é uma lista de dicts (model_a, model_b, rank_diff);
    # indexa por par (nas duas ordens possíveis) para casar com pairs_nb.
    nemenyi_by_pair = {}
    for entry in nemenyi_result.get("pairwise", []):
        nemenyi_by_pair[(entry["model_a"], entry["model_b"])] = entry["rank_diff"]
        nemenyi_by_pair[(entry["model_b"], entry["model_a"])] = entry["rank_diff"]

    labels, nemenyi_ratio, nb_p = [], [], []
    for (a, b), p_nb in pairs_nb.items():
        key = f"{a} vs {b}"
        delta_rank = nemenyi_by_pair.get((a, b))
        labels.append(key)
        nemenyi_ratio.append((delta_rank / nemenyi_result["CD"]) if delta_rank is not None else np.nan)
        nb_p.append(p_nb)

    fig, ax1 = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    x = np.arange(len(labels))
    ax1.bar(x - 0.2, nemenyi_ratio, width=0.4, color="#1f77b4", alpha=0.8, label="Nemenyi: |Δrank|/CD (>1 indicates significance)")
    ax1.axhline(1.0, color="#1f77b4", linestyle="--", linewidth=1)
    ax1.set_ylabel("Nemenyi: |Δrank| / CD", color="#1f77b4")
    ax1.set_xticks(x); ax1.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)

    ax2 = ax1.twinx()
    ax2.bar(x + 0.2, nb_p, width=0.4, color="#d62728", alpha=0.8, label="Nadeau-Bengio: p (Holm)")
    ax2.axhline(0.05, color="#d62728", linestyle="--", linewidth=1)
    ax2.set_ylabel("Nadeau-Bengio: $p_{\\mathrm{Holm}}$", color="#d62728")

    #ax1.set_title("Nemenyi (não-corrigido) vs. Nadeau-Bengio+Holm (corrigido para não-independência de folds)")
    fig.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=9)

    path = out_dir / "fig_significance_comparison.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figura salva: {path}")


#==
# FIGURA de SENSIBILIDADE C4 (WGAN-GP: pipeline principal vs. C4)
#==

def fig_c4_sensitivity(df_main: pd.DataFrame, df_c4: pd.DataFrame, out_dir: Path,
                       metric: str = "PCS") -> Optional[dict]:
    """Compara WGAN-GP sob o pipeline principal vs. sob C4, pareado por
    fold (mesmos 30 folds, ver PROTOCOLO_EXECUCAO.md), com TOST de
    equivalência reaproveitado de stats_utils.py."""
    wgan_main = df_main[df_main["model"] == "WGAN-GP"][["run_id", metric]].dropna()
    wgan_c4 = df_c4[df_c4["model"] == "WGAN-GP"][["run_id", metric]].dropna() if df_c4 is not None else pd.DataFrame()
    if wgan_main.empty or wgan_c4.empty:
        print("[fig_c4_sensitivity] Dados insuficientes. Pulando.", file=sys.stderr)
        return None

    m = wgan_main.set_index("run_id")[metric]
    c4 = wgan_c4.set_index("run_id")[metric]
    common = m.index.intersection(c4.index)
    if len(common) < 3:
        print(f"[fig_c4_sensitivity] Só {len(common)} folds em comum. Pulando.", file=sys.stderr)
        return None

    fig, ax = plt.subplots(figsize=(5, 4.5), constrained_layout=True)
    bp = ax.boxplot([m.loc[common], c4.loc[common]],
                    **mpl_compat.bp_labels(["Main Pipeline", "C4"]),
                    patch_artist=True, showmeans=True)
    bp["boxes"][0].set_facecolor("#2ca02c"); bp["boxes"][0].set_alpha(0.6)
    bp["boxes"][1].set_facecolor("#9467bd"); bp["boxes"][1].set_alpha(0.6)
    for i, series in enumerate([m.loc[common], c4.loc[common]]):
        ax.scatter(np.random.normal(i + 1, 0.04, len(series)), series, alpha=0.5, s=15, color="black")
    ax.set_ylabel(metric)
    #ax.set_title(f"WGAN-GP: pipeline principal vs. C4\n({len(common)} folds pareados)")

    path = out_dir / "fig_c4_sensitivity_wgan_gp.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Figura salva: {path}")

    diffs = (m.loc[common] - c4.loc[common]).values
    boot = sutil.bootstrap_ci(diffs, n_boot=5000)
    return {"metric": metric, "n_folds_paired": len(common),
           "mean_diff_main_minus_c4": float(diffs.mean()),
           "bootstrap_ci_low": boot.ci_low, "bootstrap_ci_high": boot.ci_high}


#==
# FIGURA de  MEMORIZAÇÃO (integração com evaluate_memorization.py)
#==

def fig_memorization_summary(df_mem: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    colors = [ARCH_COLORS.get(m, "#7f7f7f") for m in df_mem["model"]]
    errs = np.array([df_mem["memorization_ratio_mean"] - df_mem["memorization_ratio_ci_low"],
                     df_mem["memorization_ratio_ci_high"] - df_mem["memorization_ratio_mean"]])
    ax.barh(df_mem["model"], df_mem["memorization_ratio_mean"], xerr=errs,
           color=colors, alpha=0.85, capsize=4)
    ax.axvline(1.0, color="black", linestyle="--", label="indicates significance")
    ax.set_xlabel("Memorization ratio (DCR-train / DCR-test)")
    #ax.set_title("Diagnóstico de memorização por arquitetura")
    ax.legend(fontsize=8)
    path = out_dir / "fig_memorization_summary.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Figura salva: {path}")


#==
# MAIN
#===

def main() -> None:
    p = argparse.ArgumentParser(description="Gera todas as figuras/tabelas do Experimento 2.")
    p.add_argument("--config", type=Path, default=Path("config_main.yaml"),
                   help="YAML de onde saem os caminhos padrão (output.root_dir, subdirs, figures_dir).")
    p.add_argument("--main_dir", type=Path, default=None,
                   help="Padrão: <root_dir>/<subdirs.main> do YAML.")
    p.add_argument("--c4_dir", type=Path, default=None,
                   help="Padrão: <root_dir>/<subdirs.c4_wgan_gp> (se existir).")
    p.add_argument("--realnvp_nll_dir", type=Path, default=None,
                   help="Padrão: <root_dir>/<subdirs.realnvp_nll> (se existir).")
    p.add_argument("--memorization_dir", type=Path, default=None,
                   help="Padrão: <root_dir>/<subdirs.memorization> (se existir).")
    p.add_argument("--out_dir", type=Path, default=None,
                   help="Tabelas e manifesto. Padrão: <root_dir>/<subdirs.report>. Figuras: <root_dir>/<figures_dir>/report.")
    p.add_argument("--metric_stat_test", type=str, default="PCS")
    p.add_argument("--cv_n_splits", type=int, default=3)
    p.add_argument("--cv_n_repeats", type=int, default=10)
    p.add_argument("--n_total", type=int, default=109)
    args = p.parse_args()

    P = paths_cfg.load_paths(args.config)
    args.main_dir = args.main_dir or P["main"]
    args.c4_dir = args.c4_dir or (P["c4"] if P["c4"].exists() else None)
    args.realnvp_nll_dir = args.realnvp_nll_dir or (P["realnvp_nll"] if P["realnvp_nll"].exists() else None)
    args.memorization_dir = args.memorization_dir or (P["memorization"] if P["memorization"].exists() else None)
    args.out_dir = args.out_dir or P["report"]
    figs_dir = P["fig_report"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    #1. Protocolo principal (obrigatório)
    print("[1/7]Carregando protocolo principal...")
    all_runs_main = pr.load_all_runs(args.main_dir)
    df = pr.build_dataframe(all_runs_main)
    print(f"      {len(df)} linhas ({df['model'].nunique()} modelos).")

    #2. Figuras/tabelas "clássicas" (reaproveitadas de plots_results.py)
    print("[2/7]Figuras e tabelas clássicas...")
    pr.fig_pcs_boxplot(df, figs_dir)
    pr.fig_metric_bars_ci(df, figs_dir)
    pr.fig_npce_grouped_bar(df, figs_dir)
    pr.fig_pcs_vs_tstr(df, figs_dir)
    pr.fig_fold_difficulty(df, figs_dir)
    pr.table_summary(df, args.out_dir)
    pr.table_npce_by_index(df, args.out_dir)

    nemenyi_result = pr.friedman_nemenyi(df, metric=args.metric_stat_test)
    if nemenyi_result is not None:
        pr.fig_cd_diagram(nemenyi_result, figs_dir, args.metric_stat_test)
        pr.table_significance(nemenyi_result, args.out_dir)

    nb_result = pr.nadeau_bengio_holm_analysis(
        df, metric=args.metric_stat_test, n_splits=args.cv_n_splits,
        n_repeats=args.cv_n_repeats, n_total=args.n_total)
    if nb_result is not None:
        pr.table_nadeau_bengio_holm(nb_result, args.out_dir)

    #3. Figuras sofisticadas novas (sempre disponíveis com só o protocolo principal)
    print("[3/7] Figuras sofisticadas (radar, TSTR-por-regressor, heatmaps).......")
    fig_radar_multimetric(df, figs_dir)
    fig_tstr_by_regressor(all_runs_main, figs_dir)
    fig_npce_heatmap(df, figs_dir)
    fig_pcs_fold_matrix(df, figs_dir)
    if nemenyi_result is not None and nb_result is not None:
        fig_significance_comparison(nemenyi_result, nb_result, figs_dir)

    # 4. Sensibilidade C4 (opcional)
    print("[4/7] Sensibilidade C4 (se disponível)...")
    df_c4 = load_optional_summary(args.c4_dir, expected_model="WGAN-GP")
    c4_result = None
    if df_c4 is not None:
        c4_result = fig_c4_sensitivity(df, df_c4, figs_dir, metric=args.metric_stat_test)
        if c4_result is not None:
            pd.DataFrame([c4_result]).to_csv(args.out_dir / "tabela_c4_sensitivity.csv", index=False)

    #5. Ablation RealNVP nll vs mmd2 (opcional)
    print("[5/7] Ablation RealNVP nll-vs-mmd2 (se disponível)...")
    df_nll = load_optional_summary(args.realnvp_nll_dir, expected_model="RealNVP")
    if df_nll is not None:
        df_mmd2_only = df[df["model"] == "RealNVP"]
        pr.fig_realnvp_criterion_compare(df_mmd2_only, df_nll, "RealNVP (nll)",
                                         figs_dir, main_label="RealNVP (mmd2)")
        tost_result = pr.checkpoint_equivalence_analysis(
            df_mmd2_only, df_nll, metric=args.metric_stat_test)
        if tost_result is not None:
            pr.table_checkpoint_equivalence(tost_result, args.out_dir)

    #6. Memorização (opcional)
    print("[6/7] Diagnóstico de memorização (se disponível).......")
    df_mem = load_memorization(args.memorization_dir)
    if df_mem is not None:
        fig_memorization_summary(df_mem, figs_dir)

    #7. Manifesto final
    print("[7/7] Escrevendo manifesto.......")
    manifest = sorted([f"tables/{f.name}" for f in args.out_dir.glob("*") if f.is_file()] + [f"figures/{f.name}" for f in figs_dir.glob("*") if f.is_file()])
    with open(args.out_dir / "figures_manifest.txt", "w", encoding="utf-8") as f:
        f.write("Arquivos gerados por generate_results.py (tables/ = %s ; figures/ = %s):\n\n" % (args.out_dir, figs_dir))
        for name in manifest:
            f.write(f"  - {name}\n")
        f.write("\nFontes incluídas nesta execução:\n")
        f.write(f"- Protocolo principal: {args.main_dir}\n")
        f.write(f"- Sensibilidade C4: {args.c4_dir if df_c4 is not None else '[NÃO incluída]'}\n")
        f.write(f"- Ablation RealNVP nll: {args.realnvp_nll_dir if df_nll is not None else '[NÃO incluída]'}\n")
        f.write(f"- Memorização: {args.memorization_dir if df_mem is not None else '[NÃO incluída]'}\n")

    print(f"\nConcluído. {len(manifest)} arquivos: tabelas em {args.out_dir.resolve()} ; figuras em {figs_dir.resolve()}")


if __name__ == "__main__":
    main()


#  Finished.



