"""
evaluate_memorization_baseline.py
════════════════════════════════════════════════════════════════════════════
Baseline nulo real-vs-real para o diagnóstico de memorização (Item 6 do
parecer). Responde à pergunta: mesmo sem NENHUM gerador envolvido, a razão
DCR_treino/DCR_teste já é < 1 só por causa da geometria intrínseca de uma
amostra pequena (N_eff≈58)? Se sim, parte do "sinal de memorização"
reportado em `evaluate_memorization.py` pode refletir redundância
geométrica pré-existente nos dados reais, não memorização pelo gerador.

MÉTODO
------
Para cada um dos 30 folds (mesma seed, mesmo config, mesmos splits de
`train_group_A.py::generate_data_splits`/`split_train_val`):

  1. Reconstrói df_train_eff (o mesmo conjunto que o gerador de fato viu)
     e df_test (o mesmo held-out real), exatamente como no pipeline
     principal.
  2. Ajusta um padronizador (média/desvio-padrão) em df_train_eff --
     IDÊNTICO ao espaço de distância usado em `evaluate_memorization.py`,
     para que a razão aqui seja diretamente comparável à razão real
     reportada para os quatro geradores.
  3. Para CADA ponto de df_train_eff (leave-one-out, sem reamostragem):
       - DCR-treino-nulo = distância euclidiana (espaço padronizado) ao
         vizinho mais próximo DENTRE OS OUTROS pontos de df_train_eff
         (todos os ~57-58 pontos restantes servem de referência -- o
         MESMO conjunto de referência, em tamanho e natureza, que
         `evaluate_memorization.py` usa para DCR-treino real);
       - DCR-teste-nulo = distância ao vizinho mais próximo em df_test.
  4. A razão nula do fold é mediana(DCR-treino-nulo) / mediana(DCR-teste-nulo)
     sobre todos os pontos de df_train_eff.

  [NOTA DE DESIGN] Uma versão anterior deste script particionava
  df_train_eff em duas metades DISJUNTAS (uma "sintético-substituta" de
  tamanho ≈36-37, outra de referência com apenas ≈20-22 pontos
  restantes). Isso mostrou-se uma comparação injusta: um conjunto de
  referência bem menor que o usado na análise real (~57-58 pontos)
  produz distâncias ao vizinho mais próximo sistematicamente maiores só
  por ser mais esparso, inflando a razão nula por um motivo puramente
  estatístico -- confirmado empiricamente ao rodar essa versão (razão
  nula média ≈1,33, com correlação negativa entre o tamanho do conjunto
  de referência e a razão obtida). O design leave-one-out acima elimina
  esse viés ao preservar o tamanho pleno do conjunto de referência.

Nenhum gerador é treinado ou usado neste script -- é inteiramente
pós-hoc sobre o CSV real, reaproveitando as mesmas funções de split de
`train_group_A.py`. Por ser leave-one-out (determinístico dado o fold),
não há repetições aleatórias a configurar.

USO
---
    python evaluate_memorization_baseline.py \\
        --config config_main.yaml \\
        --data /caminho/para/Tabela_clean_radionuclideus.csv \\
        --out_dir ../results_uncond/main_30folds/memorization_baseline
"""

from __future__ import annotations

import argparse
import paths_cfg
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

import train_group_A as tgA


# ════════════════════════════════════════════════════════════════════════
# CÁLCULO DO BASELINE NULO POR FOLD
# ════════════════════════════════════════════════════════════════════════

def _zscore_fit(df_ref: pd.DataFrame, eps: float = 1e-8):
    X = tgA.drop_material(df_ref)[tgA.CONTINUOUS_COLS].values.astype(np.float64)
    mu = X.mean(axis=0)
    sigma = X.std(axis=0) + eps
    return mu, sigma


def _zscore_apply(df: pd.DataFrame, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    X = tgA.drop_material(df)[tgA.CONTINUOUS_COLS].values.astype(np.float64)
    return (X - mu) / sigma


def null_baseline_for_fold(df_train_eff: pd.DataFrame, df_test: pd.DataFrame,
                           logger=None) -> Dict[str, float]:
    """
    Baseline nulo por *leave-one-out* dentro de df_train_eff.

    [CORREÇÃO] Uma versão anterior deste script particionava
    df_train_eff em duas metades disjuntas (H1/H2), usando H2 (apenas
    ~n_train_eff - n_synthetic pontos, tipicamente ~20-22) como
    referência de "treino". Isso é uma comparação injusta: a análise
    real de memorização (`evaluate_memorization.py`) usa TODO o
    df_train_eff (~57-58 pontos) como referência de DCR-treino, não um
    subconjunto reduzido pela metade. Um conjunto de referência menor
    produz distâncias ao vizinho mais próximo sistematicamente maiores
    (mais esparso), inflando artificialmente a razão nula para cima por
    um motivo puramente estatístico, não por ausência de redundância
    geométrica real -- confirmado empiricamente (correlação negativa
    entre o tamanho do conjunto de referência e a razão nula na
    primeira versão deste script).

    Design corrigido: para cada ponto em df_train_eff, calcula sua
    distância ao vizinho mais próximo DENTRE OS OUTROS pontos de
    df_train_eff (leave-one-out -- usa os mesmos ~57-58 pontos de
    referência que a análise real usa para DCR-treino, sem redução de
    tamanho) e ao vizinho mais próximo em df_test. A razão nula é a
    mediana dessas distâncias-treino dividida pela mediana das
    distâncias-teste, sobre TODOS os pontos de df_train_eff -- não há
    mais aleatoriedade a repetir, então `n_repeats` deixou de ser
    necessário.
    """
    mu, sigma = _zscore_fit(df_train_eff)
    X_train_eff = _zscore_apply(df_train_eff, mu, sigma)
    X_test = _zscore_apply(df_test, mu, sigma)
    n_total = len(df_train_eff)

    # DCR-treino-nulo: distancia de cada ponto ao vizinho mais proximo
    # DENTRE OS OUTROS pontos do MESMO df_train_eff (leave-one-out).
    d_train_train = cdist(X_train_eff, X_train_eff, metric="euclidean")
    np.fill_diagonal(d_train_train, np.inf)  # exclui a distancia de um ponto a si mesmo
    dcr_train_null = d_train_train.min(axis=1)

    # DCR-teste-nulo: distancia de cada ponto de df_train_eff ao
    # vizinho mais proximo em df_test (populacao de referencia igual
    # em tamanho e natureza a real, ~36-37 pontos).
    d_train_test = cdist(X_train_eff, X_test, metric="euclidean")
    dcr_test_null = d_train_test.min(axis=1)

    dcr_train_med = float(np.median(dcr_train_null))
    dcr_test_med = float(np.median(dcr_test_null))
    ratio = dcr_train_med / (dcr_test_med + 1e-12)

    return {
        "null_ratio_median": ratio,
        "null_dcr_train_median": dcr_train_med,
        "null_dcr_test_median": dcr_test_med,
        "n_reference_train": n_total,          # tamanho pleno, sem reducao
        "n_reference_test": len(df_test),
    }


# ════════════════════════════════════════════════════════════════════════
# ORQUESTRAÇÃO
# ════════════════════════════════════════════════════════════════════════

def run_baseline_analysis(cfg: Dict, df_full: pd.DataFrame,
                          logger=tgA.log) -> pd.DataFrame:
    es_val_size = float(cfg["early_stopping"]["val_size"])
    data_splits = tgA.generate_data_splits(df_full, cfg, logger)

    rows: List[dict] = []
    for run_id, run_seed, df_train, df_test in data_splits:
        df_train_eff, _df_val = tgA.split_train_val(
            df_train, val_size=es_val_size, seed=run_seed, logger=logger)

        result = null_baseline_for_fold(df_train_eff, df_test, logger=logger)
        result.update({"run_id": run_id + 1, "seed": run_seed,
                       "n_train_eff": len(df_train_eff), "n_test": len(df_test)})
        rows.append(result)
        logger.info(
            "Fold %2d: razao-nula (leave-one-out, ref.=%d pontos) = %.4f "
            "[DCR-treino-nulo=%.4f, DCR-teste-nulo=%.4f]",
            run_id + 1, result["n_reference_train"], result["null_ratio_median"],
            result["null_dcr_train_median"], result["null_dcr_test_median"],
        )

    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> dict:
    from scipy.stats import binomtest
    ratios = df["null_ratio_median"].values
    n_below_1 = int((ratios < 1.0).sum())
    sign_test = binomtest(n_below_1, len(ratios), 0.5, alternative="greater")
    return {
        "null_ratio_mean_across_folds": float(ratios.mean()),
        "null_ratio_std_across_folds": float(ratios.std(ddof=1)),
        "null_ratio_min": float(ratios.min()),
        "null_ratio_max": float(ratios.max()),
        "n_folds_ratio_below_1": n_below_1,
        "n_folds_total": len(ratios),
        "sign_test_p_value": sign_test.pvalue,
    }


# ════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════

def main() -> None:
    p = argparse.ArgumentParser(
        description="Baseline nulo real-vs-real para o diagnóstico de memorização.")
    p.add_argument("--config", type=Path, default=Path("config_main.yaml"))
    p.add_argument("--data", type=Path, default=None,
                   help="Padrão: data.local.path do --config.")
    p.add_argument("--out_dir", type=Path, default=None,
                   help="Padrão: <root_dir>/<subdirs.memorization_baseline> do --config.")
    args = p.parse_args()
    if args.data is None:
        import yaml as _y
        args.data = Path(_y.safe_load(open(args.config, encoding="utf-8"))["data"]["local"]["path"])
    args.out_dir = args.out_dir or paths_cfg.load_paths(args.config)["memorization_baseline"]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/3] Carregando config e dataset...")
    cfg = tgA.load_config(args.config, tgA.log)
    df_full = tgA.load_data(args.data, tgA.log)

    print(f"[2/3] Calculando baseline nulo por fold (leave-one-out)...")
    df_result = run_baseline_analysis(cfg, df_full)
    df_result.to_csv(args.out_dir / "memorization_baseline_per_fold.csv", index=False)

    print("[3/3] Resumo agregado...")
    summary = summarize(df_result)
    pd.DataFrame([summary]).to_csv(args.out_dir / "memorization_baseline_summary.csv", index=False)
    print()
    for k, v in summary.items():
        print(f"  {k}: {v}")

    print(f"\nConcluído. Saídas em: {args.out_dir.resolve()}")
    print(
        "\nComo interpretar: compare 'null_ratio_mean_across_folds' acima "
        "com a razao DCR de cada modelo em memorization_summary.csv. A razao "
        "real-real (sem gerador) e a referencia: razoes dos geradores "
        "proximas dela sao compativeis com a geometria intrinseca da amostra "
        "pequena, e razoes menores indicam maior proximidade ao conjunto de "
        "treino do que a observada entre dados reais. A razao DCR e uma "
        "medida relativa de proximidade, nao uma prova de memorizacao."
    )


if __name__ == "__main__":
    main()
