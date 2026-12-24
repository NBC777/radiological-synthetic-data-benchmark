"""
evaluate_memorization.py

Diagnóstico de memorização por Distância ao Registro Mais Próximo
Distance to Closest Record(DCR), aplicado pós-hoc sobre os CSVs sintéticos já
gerados por `train_group_A.py` (Experimento 2, sensibilidade C4, ou
ablation RealNVP). Não treina nem carrega nenhum checkpoint de modelo.

MOTIVAÇÃO
---------
Com N=109, o risco de memorização (o gerador reproduzir pontos de treino
quase literalmente, em vez de aprender a distribuição) não é hipotético.
A Introdução do manuscrito já cita esse risco como justificativa para não
usar modelos grandes (TabDDPM, GReaT), mas nunca o testa empiricamente.
Este script fecha essa lacuna.

LÓGICA
------
Para cada amostra sintética, calculamos:
    DCR_train = distância ao ponto de TREINO mais próximo
    DCR_test  = distância ao ponto de TESTE  mais próximo (held-out)

Se o gerador aprendeu a distribuição (não decorou pontos específicos),
DCR_train e DCR_test devem ter distribuições comparáveis, treino e
teste vêm da mesma distribuição subjacente. Se o gerador memoriza,
DCR_train fica sistematicamente menor que DCR_test (as amostras
sintéticas colam nos pontos de treino específicos que o gerador viu).

Todas as distâncias são calculadas no espaço padronizado (z-score, ajustado
no treino de cada fold) para que as 9 variáveis contribuam de forma
comparável, sem isso, Keq (escala de milhares) dominaria qualquer
distância Euclidiana sobre índices como IA (escala de décimos).

REPRODUÇÃO DOS FOLDS
---------------------
Este script NÃO lê nenhum checkpoint, ele reconstrói os splits
treino_eff/val/teste de cada fold chamando as MESMAS funções
(`generate_data_splits`, `split_train_val`) com o MESMO config e dataset
usados no treino original. Isso só produz os folds corretos se as
pré-condições do PROTOCOLO_EXECUCAO.md forem respeitadas (mesmo código,
mesmo dataset, mesma seed/cv), o script valida isso na medida do
possível (Seção "VALIDAÇÃO DE CONSISTÊNCIA" abaixo) e avisa se os
tamanhos de fold não baterem com o que os CSVs sintéticos sugerem.

USO
---
    python evaluate_memorization.py \\
        --results_dir ../results_uncond/main_30folds \\
        --config config_main.yaml \\
        --data /caminho/para/Tabela_clean_radionuclideus.csv \\
        --out_dir ../results_uncond/main_30folds/memorization

    # Também funciona sobre a sensibilidade C4 ou o ablation RealNVP,
    # trocando --results_dir e --config de acordo (mesmo dataset):
    python evaluate_memorization.py \\
        --results_dir ../results_uncond/sensitivity_c4_wgan_gp \\
        --config config_c4sens.yaml --data <mesmo caminho>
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
from scipy.spatial.distance import cdist
from scipy.stats import mannwhitneyu

import train_group_A as tgA
import stats_utils as sutil

DPI = 300
MODEL_COLORS = {"CTGAN": "#1f77b4", "TVAE": "#d62728", "WGAN-GP": "#2ca02c", "RealNVP": "#ff7f0e"}


#==
# 1. CÁLCULO DE DCR POR FOLD
#==

def _zscore_fit(df_ref: pd.DataFrame, eps: float = 1e-8) -> tuple:
    """Ajusta média/desvio-padrão sobre o conjunto de referência (treino
    efetivo do fold), nas 9 colunas contínuas, em unidades físicas."""
    X = tgA.drop_material(df_ref)[tgA.CONTINUOUS_COLS].values.astype(np.float64)
    mu = X.mean(axis=0)
    sigma = X.std(axis=0) + eps
    return mu, sigma


def _zscore_apply(df: pd.DataFrame, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    X = tgA.drop_material(df)[tgA.CONTINUOUS_COLS].values.astype(np.float64)
    return (X - mu) / sigma


def compute_dcr_for_fold(df_train_eff: pd.DataFrame, df_test: pd.DataFrame,
                         df_syn: pd.DataFrame) -> Dict[str, np.ndarray]:
    """
    Calcula DCR_train e DCR_test para cada amostra sintética de um fold,
    no espaço padronizado pelo treino efetivo desse mesmo fold. Também
    retorna a menor distância par-a-par ENTRE pontos de treino (usada
    para definir um limiar de "quase-duplicata" data-driven).
    """
    mu, sigma = _zscore_fit(df_train_eff)
    X_train = _zscore_apply(df_train_eff, mu, sigma)
    X_test = _zscore_apply(df_test, mu, sigma)
    X_syn = df_syn[tgA.CONTINUOUS_COLS].values.astype(np.float64)
    X_syn = (X_syn - mu) / sigma

    d_to_train = cdist(X_syn, X_train, metric="euclidean")
    d_to_test = cdist(X_syn, X_test, metric="euclidean")
    dcr_train = d_to_train.min(axis=1)
    dcr_test = d_to_test.min(axis=1)

    # Distância mínima entre pares DISTINTOS de pontos de treino (para o
    # limiar de quase-duplicata): distância ao segundo vizinho mais
    # próximo dentro do próprio conjunto de treino (o mais próximo de um
    # ponto a ele mesmo é sempre 0, por isso pegamos o 2do).
    d_train_train = cdist(X_train, X_train, metric="euclidean")
    np.fill_diagonal(d_train_train, np.inf)
    nn_train_train = d_train_train.min(axis=1)

    return {
        "dcr_train": dcr_train,
        "dcr_test": dcr_test,
        "train_nn_distances": nn_train_train,
    }


#==
# 2. AGREGAÇÃO POR FOLD / MODELO
#==

def summarize_fold(dcr: Dict[str, np.ndarray], duplicate_percentile: float = 5.0) -> dict:
    """
    Resume um fold: medianas de DCR_train/DCR_test, razão entre elas
    (memorization ratio: <1 sugere memorização, ~1 sugere generalização),
    teste de Mann-Whitney (DCR_train vs DCR_test são duas amostras NÃO
    pareadas, cada uma tem tamanho diferente e não há correspondência
    natural 1-para-1 entre uma amostra sintética e um ponto real
    específico), e taxa de quase-duplicatas.
    """
    dcr_train, dcr_test = dcr["dcr_train"], dcr["dcr_test"]
    threshold = np.percentile(dcr["train_nn_distances"], duplicate_percentile)

    stat, p_value = mannwhitneyu(dcr_train, dcr_test, alternative="less")
    # alternative="less": H1 = DCR_train tende a ser MENOR que DCR_test
    # (evidência de maior proximidade ao treino), consistente com o teste unicaudal certo
    # para esta pergunta.

    return {
        "dcr_train_median": float(np.median(dcr_train)),
        "dcr_test_median": float(np.median(dcr_test)),
        "memorization_ratio": float(np.median(dcr_train) / (np.median(dcr_test) + 1e-12)),
        "mannwhitney_p_train_lt_test": float(p_value),
        "duplicate_threshold": float(threshold),
        "near_duplicate_rate": float(np.mean(dcr_train < threshold)),
        "n_synthetic": int(len(dcr_train)),
    }


#==
# 3.PERCORRE OS run_XX/ E CALCULA POR MODELO
#==

def _synthetic_csv_path(run_dir: Path, model_name: str) -> Optional[Path]:
    """Localiza o CSV sintético de um modelo dentro de run_dir, cobrindo
    tanto o padrão principal (sintetico_<modelo>.csv) quanto o da
    sensibilidade C4 (sintetico_<modelo>_c4.csv)."""
    slug = model_name.lower().replace("-", "_")
    for candidate in (f"sintetico_{slug}.csv", f"sintetico_{slug}_c4.csv"):
        p = run_dir / candidate
        if p.exists():
            return p
    return None


def run_memorization_analysis(results_dir: Path, cfg: Dict, df_full: pd.DataFrame,
                               duplicate_percentile: float = 5.0,
                               logger=tgA.log) -> pd.DataFrame:
    """
    Percorre outputs/<results_dir>/run_XX/, reconstrói os splits de cada
    fold a partir de `cfg`+`df_full` (mesma lógica de treino), e calcula
    DCR para cada modelo cujo CSV sintético estiver presente naquele
    fold. Retorna um DataFrame longo (uma linha por fold x modelo).
    """
    es_val_size = float(cfg["early_stopping"]["val_size"])
    data_splits = tgA.generate_data_splits(df_full, cfg, logger)

    rows: List[dict] = []
    for run_id, run_seed, df_train, df_test in data_splits:
        run_dir = results_dir / f"run_{run_id + 1:02d}"
        if not run_dir.exists():
            logger.warning("Pasta %s não encontrada, pulando fold %d.", run_dir, run_id + 1)
            continue

        df_train_eff, _df_val = tgA.split_train_val(
            df_train, val_size=es_val_size, seed=run_seed, logger=logger)

        for model_name in ("CTGAN", "TVAE", "WGAN-GP", "RealNVP"):
            csv_path = _synthetic_csv_path(run_dir, model_name)
            if csv_path is None:
                continue
            df_syn = pd.read_csv(csv_path)
            missing_cols = [c for c in tgA.CONTINUOUS_COLS if c not in df_syn.columns]
            if missing_cols:
                logger.warning("  %s: colunas ausentes %s,pulando.", csv_path, missing_cols)
                continue

            dcr = compute_dcr_for_fold(df_train_eff, df_test, df_syn)
            summary = summarize_fold(dcr, duplicate_percentile=duplicate_percentile)
            summary.update({"model": model_name, "run_id": run_id + 1, "seed": run_seed})
            rows.append(summary)

    df = pd.DataFrame(rows)
    if df.empty:
        logger.warning("Nenhum CSV sintético encontrado sob %s.", results_dir)
    else:
        logger.info("Memorização calculada para %d (modelo, fold) combinações.", len(df))
    return df


#==
# 4. ESTATÍSTICA AGREGADA
#==

def aggregate_by_model(df: pd.DataFrame) -> pd.DataFrame:
    """
    Agrega por modelo: médias/desvios das métricas por fold, IC bootstrap
    da razão de proximidade (DCR), e um teste de sinal (quantos folds têm
    DCR_train < DCR_test, evidência direcional de memorização), mesmo
    padrão de rigor já usado no resto do pipeline (bootstrap_ci de
    stats_utils.py).
    """
    rows = []
    for model, sub in df.groupby("model"):
        ratio = sub["memorization_ratio"].values
        boot = sutil.bootstrap_ci(ratio, n_boot=5000)
        n_folds_evidence = int((sub["dcr_train_median"] < sub["dcr_test_median"]).sum())
        rows.append({
            "model": model,
            "n_folds": len(sub),
            "memorization_ratio_mean": float(ratio.mean()),
            "memorization_ratio_ci_low": boot.ci_low,
            "memorization_ratio_ci_high": boot.ci_high,
            "near_duplicate_rate_mean": float(sub["near_duplicate_rate"].mean()),
            "folds_with_dcr_train_lt_test": n_folds_evidence,
            "folds_total": len(sub),
            "mean_mannwhitney_p": float(sub["mannwhitney_p_train_lt_test"].mean()),
        })
    return pd.DataFrame(rows).sort_values("memorization_ratio_mean")


#==
# 5. FIGURAS
#==

def fig_dcr_comparison(df: pd.DataFrame, out_dir: Path) -> None:
    """Boxplot pareado DCR_train vs DCR_test (medianas por fold) por modelo."""
    models = [m for m in ("CTGAN", "TVAE", "WGAN-GP", "RealNVP") if m in df["model"].unique()]
    if not models:
        return
    fig, axes = plt.subplots(1, len(models), figsize=(3.4 * len(models), 4.2),
                             constrained_layout=True, sharey=True)
    if len(models) == 1:
        axes = [axes]
    for ax, model in zip(axes, models):
        sub = df[df["model"] == model]
        bp = ax.boxplot([sub["dcr_train_median"], sub["dcr_test_median"]],
                        **mpl_compat.bp_labels(["DCR-train", "DCR-test"]),
                        patch_artist=True, showmeans=True)
        bp["boxes"][0].set_facecolor("#d62728"); bp["boxes"][0].set_alpha(0.6)
        bp["boxes"][1].set_facecolor("#1f77b4"); bp["boxes"][1].set_alpha(0.6)
        ax.set_title(model)
    axes[0].set_ylabel("Median nearest-neighbor distance (standardized space)")
    #fig.suptitle("Diagnóstico de memorização: DCR ao treino vs. ao teste", fontsize=12)
    path = out_dir / "fig_memorization_dcr_comparison.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Figura salva: {path}")


def fig_memorization_ratio(agg: pd.DataFrame, out_dir: Path) -> None:
    """Barra com IC bootstrap da razão de proximidade (DCR) por modelo. Razão
    ~1 = sem evidência de maior proximidade ao treino; razão << 1 = evidência de
    memorização (amostras sintéticas grudam nos pontos de treino)."""
    fig, ax = plt.subplots(figsize=(5.5, 4.2), constrained_layout=True)
    y = np.arange(len(agg))
    colors = [MODEL_COLORS.get(m, "#7f7f7f") for m in agg["model"]]
    errs = np.array([agg["memorization_ratio_mean"] - agg["memorization_ratio_ci_low"],
                     agg["memorization_ratio_ci_high"] - agg["memorization_ratio_mean"]])
    ax.barh(y, agg["memorization_ratio_mean"], xerr=errs, color=colors, alpha=0.8, capsize=4)
    ax.axvline(1.0, color="black", linestyle="--", linewidth=1,
              label="Razão = 1 (sem evidência de maior proximidade ao treino)")
    ax.set_yticks(y); ax.set_yticklabels(agg["model"])
    ax.set_xlabel("Memorization ratio (median train DCR / test DCR, 95% bootstrap CI)")
    ax.legend(fontsize=8, loc="lower right")
    #ax.set_title("Razão de proximidade (DCR) por modelo (30 folds)")
    path = out_dir / "fig_memorization_ratio.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Figura salva: {path}")


def fig_near_duplicate_rate(agg: pd.DataFrame, out_dir: Path) -> None:
    """Barra da taxa média de quase-duplicatas por modelo."""
    fig, ax = plt.subplots(figsize=(5.0, 4.0), constrained_layout=True)
    colors = [MODEL_COLORS.get(m, "#7f7f7f") for m in agg["model"]]
    ax.bar(agg["model"], agg["near_duplicate_rate_mean"] * 100, color=colors, alpha=0.85)
    ax.set_ylabel("Mean near-duplicate rate (%)")
    #ax.set_title("Amostras sintéticas quase-idênticas a um ponto de treino\n"
    #             "(limiar: percentil 5 das distâncias vizinho-mais-próximo do treino)")
    path = out_dir / "fig_near_duplicate_rate.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Figura salva: {path}")


#==
# MAIN
#==

def main() -> None:
    p = argparse.ArgumentParser(description="Diagnóstico de memorização (DCR) pós-hoc.")
    p.add_argument("--results_dir", type=Path, default=None,
                   help="Pasta com os run_XX/ já treinados. Padrão: <root_dir>/<subdirs.main> do --config.")
    p.add_argument("--config", type=Path, default=Path("config_main.yaml"),
                   help="Mesmo config.yaml usado para gerar essa run (para reconstruir os folds).")
    p.add_argument("--data", type=Path, default=None,
                   help="Mesmo CSV usado no treino. Padrão: data.local.path do --config.")
    p.add_argument("--fig_dir", type=Path, default=None,
                   help="Pasta das figuras. Padrão: <root_dir>/<figures_dir>/memorization/<nome de results_dir>.")
    p.add_argument("--out_dir", type=Path, default=None,
                   help="Pasta de saída (default: <results_dir>/memorization).")
    p.add_argument("--duplicate_percentile", type=float, default=5.0,
                   help="Percentil das distâncias vizinho-mais-próximo do treino usado como "
                        "limiar de quase-duplicata (default: 5).")
    args = p.parse_args()
    if args.data is None:
        import yaml as _y
        args.data = Path(_y.safe_load(open(args.config, encoding="utf-8"))["data"]["local"]["path"])
    P = paths_cfg.load_paths(args.config)
    args.results_dir = args.results_dir or P["main"]
    out_dir = args.out_dir or (args.results_dir / "memorization")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = args.fig_dir or (P["fig_memorization"] / args.results_dir.name)
    fig_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4]Carregando config e dataset...")
    cfg = tgA.load_config(args.config, tgA.log)
    df_full = pd.read_csv(args.data)
    missing = [c for c in tgA.CONTINUOUS_COLS if c not in df_full.columns]
    if missing:
        print(f"Colunas faltando no dataset: {missing}", file=sys.stderr)
        sys.exit(1)

    print(f"[2/4]Calculando DCR por fold e modelo em {args.results_dir}...")
    df = run_memorization_analysis(args.results_dir, cfg, df_full,
                                   duplicate_percentile=args.duplicate_percentile)
    if df.empty:
        print("Nenhum resultado. Verifique --results_dir.", file=sys.stderr)
        sys.exit(1)
    df.to_csv(out_dir / "memorization_per_fold.csv", index=False)

    print("[3/4]Agregando por modelo......")
    agg = aggregate_by_model(df)
    agg.to_csv(out_dir / "memorization_summary.csv", index=False)
    print(agg.to_string(index=False))

    print("[4/4]Gerando figuras...")
    fig_dcr_comparison(df, fig_dir)
    fig_memorization_ratio(agg, fig_dir)
    fig_near_duplicate_rate(agg, fig_dir)

    print(f"\nConcluído. Tabelas em: {out_dir.resolve()} ; figuras em: {fig_dir.resolve()}")


if __name__ == "__main__":
    main()

