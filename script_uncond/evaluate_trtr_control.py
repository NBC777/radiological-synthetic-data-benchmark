"""
evaluate_trtr_control.py
════════════════════════════════════════════════════════════════════════════
Controle Treino-Real/Teste-Real (TRTR) para a dependência de TSTR ao
regressor (Item 8 do parecer). Responde à pergunta: o "gap" OLS >> GBR/
XGBoost observado no TSTR (dados sintéticos) já existe, na mesma
magnitude, quando OLS e GBR são treinados inteiramente com dados REAIS,
sob a mesma amostra pequena (n≈36)? Se sim, o gap não é evidência sobre a
qualidade dos dados sintéticos -- é uma propriedade genérica de
regressores de árvore flexíveis sob amostra pequena, independente de
qualquer geração sintética.

MÉTODO
------
Para cada um dos 30 folds (mesma seed, mesmos splits de
`train_group_A.py::generate_data_splits`):

  1. Reconstrói df_train_eff (treino real completo do fold, N_eff≈58) e
     df_test (o mesmo held-out real usado em TSTR/TRTS).
  2. Alvo: I_G, preditores: as 3 atividades primárias (226Ra, 232Th,
     40K) -- exatamente a mesma especificação usada no TSTR/TRTS real,
     evitando a circularidade já discutida na Metodologia.
  3. Dois regimes de tamanho de treino, para isolar separadamente o
     efeito de "amostra pequena" do efeito de "amostra sintética":
       (a) TRTR-n36: treina em uma sub-amostra ALEATÓRIA de tamanho
           n_synthetic = len(df_test) (o MESMO tamanho usado pelo TSTR
           real, ver Item 2 parte 3), repetida `--n_repeats` vezes por
           fold e agregada por mediana -- comparação mais diretamente
           pareada com o TSTR real.
       (b) TRTR-full: treina no df_train_eff completo (N_eff≈58) --
           mostra se aumentar o tamanho da amostra real (sem trocar
           sintético por real) já fecha o gap sozinho.
  4. Para cada regime, treina OLS e GBR com os MESMOS hiperparâmetros
     usados no TSTR/TRTS real (`tstr.ols`, `tstr.gbr` de config_main.yaml)
     e avalia R² em df_test.

Nenhum gerador é treinado ou usado neste script -- é inteiramente
pós-hoc sobre o CSV real.

USO
---
    python evaluate_trtr_control.py \\
        --config config_main.yaml \\
        --data /caminho/para/Tabela_clean_radionuclideus.csv \\
        --out_dir ../results_uncond/main_30folds/trtr_control \\
        --n_repeats 30
"""

from __future__ import annotations

import argparse
import paths_cfg
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score

import train_group_A as tgA

DEFAULT_N_REPEATS = 30
PREDICTORS = ["226Ra", "232Th", "40K"]
TARGET = "IG"


# ════════════════════════════════════════════════════════════════════════
# REGRESSORES (mesmos hiperparâmetros do TSTR/TRTS real)
# ════════════════════════════════════════════════════════════════════════

def _build_regressors(tstr_cfg: Dict) -> Dict[str, object]:
    ols_params = tstr_cfg.get("ols", {"fit_intercept": True})
    gbr_params = tstr_cfg.get(
        "gbr", {"n_estimators": 50, "max_depth": 3, "learning_rate": 0.05})
    return {
        "ols": LinearRegression(fit_intercept=bool(ols_params.get("fit_intercept", True))),
        "gbr": GradientBoostingRegressor(
            n_estimators=int(gbr_params.get("n_estimators", 50)),
            max_depth=int(gbr_params.get("max_depth", 3)),
            learning_rate=float(gbr_params.get("learning_rate", 0.05)),
            random_state=tgA.SEED,
        ),
    }


def _fit_eval(reg, df_train: pd.DataFrame, df_test: pd.DataFrame) -> float:
    X_train = df_train[PREDICTORS].values
    y_train = df_train[TARGET].values
    X_test = df_test[PREDICTORS].values
    y_test = df_test[TARGET].values
    reg.fit(X_train, y_train)
    y_pred = reg.predict(X_test)
    return float(r2_score(y_test, y_pred))


# ════════════════════════════════════════════════════════════════════════
# CONTROLE POR FOLD
# ════════════════════════════════════════════════════════════════════════

def trtr_control_for_fold(df_train_eff: pd.DataFrame, df_test: pd.DataFrame,
                          n_synthetic: int, tstr_cfg: Dict, n_repeats: int,
                          rng: np.random.Generator) -> dict:
    df_train_eff = tgA.drop_material(df_train_eff)
    df_test_clean = tgA.drop_material(df_test)

    result: Dict[str, float] = {}

    # --- Regime (b): TRTR-full, treino real completo (N_eff), sem repeticao ---
    regs_full = _build_regressors(tstr_cfg)
    for name, reg in regs_full.items():
        result[f"trtr_full_{name}_r2"] = _fit_eval(reg, df_train_eff, df_test_clean)

    # --- Regime (a): TRTR-n36, subamostra repetida, tamanho = n_synthetic ---
    n_total = len(df_train_eff)
    if n_synthetic >= n_total:
        n_synthetic = n_total - 1  # protecao defensiva, nao deveria ocorrer na pratica

    per_repeat: Dict[str, List[float]] = {"ols": [], "gbr": []}
    for _ in range(n_repeats):
        idx = rng.choice(n_total, size=n_synthetic, replace=False)
        df_sub = df_train_eff.iloc[idx]
        regs = _build_regressors(tstr_cfg)
        for name, reg in regs.items():
            per_repeat[name].append(_fit_eval(reg, df_sub, df_test_clean))

    # Nomes de coluna FIXOS (nao dependentes do valor de n_synthetic, que
    # varia por fold: 109/3 nao e exato, entao alguns folds tem teste=36
    # e outros=37). O tamanho real usado em cada fold fica registrado em
    # 'n_synthetic_matched', nao no nome da coluna.
    for name, vals in per_repeat.items():
        arr = np.array(vals)
        result[f"trtr_matched_{name}_r2_median"] = float(np.median(arr))
        result[f"trtr_matched_{name}_r2_mean"] = float(arr.mean())
        result[f"trtr_matched_{name}_r2_std"] = float(arr.std(ddof=1))

    result["n_synthetic_matched"] = n_synthetic
    result["n_train_eff_full"] = n_total
    return result


# ════════════════════════════════════════════════════════════════════════
# ORQUESTRAÇÃO
# ════════════════════════════════════════════════════════════════════════

def run_trtr_control(cfg: Dict, df_full: pd.DataFrame, n_repeats: int,
                     logger=tgA.log) -> pd.DataFrame:
    es_val_size = float(cfg["early_stopping"]["val_size"])
    tstr_cfg = cfg.get("tstr", {})
    data_splits = tgA.generate_data_splits(df_full, cfg, logger)

    rows: List[dict] = []
    for run_id, run_seed, df_train, df_test in data_splits:
        df_train_eff, _df_val = tgA.split_train_val(
            df_train, val_size=es_val_size, seed=run_seed, logger=logger)

        n_synthetic = len(df_test)
        rng = np.random.default_rng(run_seed)
        result = trtr_control_for_fold(
            df_train_eff, df_test, n_synthetic=n_synthetic,
            tstr_cfg=tstr_cfg, n_repeats=n_repeats, rng=rng)
        result.update({"run_id": run_id + 1, "seed": run_seed})
        rows.append(result)

        n_key = result["n_synthetic_matched"]
        logger.info(
            "Fold %2d: TRTR-pareado(n=%d) OLS=%.4f GBR=%.4f | TRTR-full(N=%d) OLS=%.4f GBR=%.4f",
            run_id + 1, n_key,
            result["trtr_matched_ols_r2_median"], result["trtr_matched_gbr_r2_median"],
            result["n_train_eff_full"], result["trtr_full_ols_r2"], result["trtr_full_gbr_r2"],
        )

    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    mean_n = df["n_synthetic_matched"].mean()
    rows = []
    for regime, ols_col, gbr_col in [
        (f"TRTR-pareado (n medio={mean_n:.1f}, mesmo tamanho do TSTR real por fold)",
         "trtr_matched_ols_r2_median", "trtr_matched_gbr_r2_median"),
        ("TRTR-full (N_eff completo)", "trtr_full_ols_r2", "trtr_full_gbr_r2"),
    ]:
        ols = df[ols_col].values
        gbr = df[gbr_col].values
        rows.append({
            "regime": regime,
            "ols_r2_mean": float(ols.mean()), "ols_r2_std": float(ols.std(ddof=1)),
            "gbr_r2_mean": float(gbr.mean()), "gbr_r2_std": float(gbr.std(ddof=1)),
            "gap_ols_minus_gbr": float(ols.mean() - gbr.mean()),
        })
    return pd.DataFrame(rows)


# ════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════

def main() -> None:
    p = argparse.ArgumentParser(
        description="Controle TRTR (real-real) para o gap OLS vs GBR no TSTR.")
    p.add_argument("--config", type=Path, default=Path("config_main.yaml"))
    p.add_argument("--data", type=Path, default=None,
                   help="Padrão: data.local.path do --config.")
    p.add_argument("--out_dir", type=Path, default=None,
                   help="Padrão: <root_dir>/<subdirs.trtr_control> do --config.")
    p.add_argument("--n_repeats", type=int, default=DEFAULT_N_REPEATS,
                   help="Numero de subamostras aleatorias (regime TRTR-n) por fold "
                        f"(default: {DEFAULT_N_REPEATS}).")
    args = p.parse_args()
    if args.data is None:
        import yaml as _y
        args.data = Path(_y.safe_load(open(args.config, encoding="utf-8"))["data"]["local"]["path"])
    args.out_dir = args.out_dir or paths_cfg.load_paths(args.config)["trtr_control"]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/3] Carregando config e dataset...")
    cfg = tgA.load_config(args.config, tgA.log)
    df_full = tgA.load_data(args.data, tgA.log)

    print(f"[2/3] Calculando controle TRTR por fold (n_repeats={args.n_repeats})...")
    df_result = run_trtr_control(cfg, df_full, n_repeats=args.n_repeats)
    df_result.to_csv(args.out_dir / "trtr_control_per_fold.csv", index=False)

    print("[3/3] Resumo agregado (compare com Table tstr_regressor do artigo)...")
    df_summary = summarize(df_result)
    df_summary.to_csv(args.out_dir / "trtr_control_summary.csv", index=False)
    print(df_summary.to_string(index=False))

    print(f"\nConcluído. Saídas em: {args.out_dir.resolve()}")
    print(
        "\nComo interpretar: compare 'gap_ols_minus_gbr' acima contra o gap "
        "real do TSTR (OLS medio - GBR medio, por volta de 0.37-0.40 na "
        "Tabela tstr_regressor do artigo). Se o gap aqui (dados 100% reais) "
        "for de magnitude semelhante, isso sustenta a explicacao ja dada no "
        "texto (propriedade generica do regressor sob n pequeno, nao efeito "
        "da sintese). Se o gap aqui for bem menor, isso sugere que a origem "
        "sintetica dos dados contribui adicionalmente para o gap observado, "
        "alem do tamanho da amostra."
    )


if __name__ == "__main__":
    main()
