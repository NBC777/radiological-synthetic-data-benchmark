"""
train_group_A3.py  --  Braco de 3 variaveis (resposta ao Revisor 1, comentario 1)

Treina os MESMOS quatro geradores nao condicionais (CTGAN, TVAE, WGAN-GP, RealNVP) do
protocolo principal, com os mesmos hiperparametros, folds, sementes, injecao de ruido e
criterios de parada, mas a rede ve e gera apenas as tres atividades primarias
(226Ra, 232Th, 40K). Os seis indices derivados sao calculados analiticamente
(Eqs. 1-6, fr = 0.20) a partir das atividades geradas, apos inverter o pre-processamento.

Implementacao: este arquivo NAO altera train_group_A.py. Ele importa o modulo e substitui
tres funcoes de pre-processamento (fit_preprocessor, transform, inverse_transform_unclipped).
Todo o restante do pipeline (splits, treino, early stopping, avaliacao, CSVs sinteticos
com 9 colunas, metricas) e reaproveitado sem mudancas. Por isso:
  * a dimensao de entrada/saida da rede passa de 9 para 3 (data_dim = X_norm.shape[1]);
  * o MMD^2 de validacao (early stopping) continua sendo calculado nas 9 colunas em
    unidades fisicas, como no braco de 9 variaveis;
  * o PCS deve ser 1 (PCE ~ 0) por construcao: serve como teste de sanidade.

Uso (mesmos argumentos do train_group_A.py):
  python train_group_A3.py --config config_main3var.yaml --data_path /caminho/Tabela_clean_radionuclideus.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer

import train_group_A as T

PRIMARY = ["226Ra", "232Th", "40K"]


def fit_preprocessor_3(df_train_eff: pd.DataFrame, logger=T.log) -> QuantileTransformer:
    """Igual a T.fit_preprocessor, mas ajustado apenas nas tres atividades primarias."""
    n_samples = len(df_train_eff)
    n_quantiles = min(500, n_samples)
    qt = QuantileTransformer(n_quantiles=n_quantiles, output_distribution="normal",
                             random_state=T.SEED)
    X = T.drop_material(df_train_eff)[PRIMARY].copy()
    X = T._apply_log_transform(X)          # log1p em 226Ra e 232Th (LOG_TRANSFORM_COLS)
    qt.fit(X.values.astype(np.float32))
    logger.info("[3VAR] QuantileTransformer fitado em %s | n_quantiles=%d | n_amostras=%d | "
                "log1p aplicado em: %s", PRIMARY, n_quantiles, n_samples, T.LOG_TRANSFORM_COLS)
    return qt


def transform_3(df: pd.DataFrame, qt, apply_log1p: bool = True) -> np.ndarray:
    """Igual a T.transform, mas devolve apenas as 3 colunas primarias normalizadas."""
    X = T.drop_material(df)[PRIMARY].copy()
    if apply_log1p:
        X = T._apply_log_transform(X)
    return qt.transform(X.values.astype(np.float32)).astype(np.float32)


def inverse_transform_unclipped_3(arr: np.ndarray, qt, apply_log1p: bool = True) -> pd.DataFrame:
    """
    Inverte o QT nas 3 colunas, aplica expm1 em 226Ra/232Th e CALCULA os 6 indices derivados
    pelas Eqs. 1-6 (T.compute_physical_indices, fr = T.FR_DEFAULT = 0.20). Devolve um DataFrame
    com as 9 colunas de T.CONTINUOUS_COLS, em unidades fisicas, sem clipping.
    """
    raw = qt.inverse_transform(arr)
    prim = pd.DataFrame(raw, columns=PRIMARY)
    if apply_log1p:
        for col in T.LOG_TRANSFORM_COLS:
            prim[col] = np.expm1(prim[col].values)
    derived = T.compute_physical_indices(prim, fr=T.FR_DEFAULT)
    out = pd.concat([prim, derived], axis=1)
    return out[T.CONTINUOUS_COLS]


def apply_patches() -> None:
    T.fit_preprocessor = fit_preprocessor_3
    T.transform = transform_3
    T.inverse_transform_unclipped = inverse_transform_unclipped_3
    # inverse_and_clip chama inverse_transform_unclipped pelo nome global do modulo T,
    # portanto usa automaticamente a versao de 3 variaveis.


def _self_test() -> None:
    """Teste rapido: ida e volta e consistencia exata dos indices derivados."""
    rng = np.random.default_rng(0)
    n = 60
    df = pd.DataFrame({"226Ra": rng.lognormal(3, .8, n), "232Th": rng.lognormal(3, .7, n),
                       "40K": rng.normal(400, 120, n).clip(10)})
    full = pd.concat([df, T.compute_physical_indices(df, fr=T.FR_DEFAULT)], axis=1)
    qt = fit_preprocessor_3(full)
    Z = transform_3(full, qt)
    assert Z.shape == (n, 3), Z.shape
    back = inverse_transform_unclipped_3(Z, qt)
    assert list(back.columns) == T.CONTINUOUS_COLS
    err = np.abs(back.values - full[T.CONTINUOUS_COLS].values).max()
    assert err < 1e-2 * np.abs(full.values).max(), err
    # indices derivados devem ser exatamente funcao dos primarios (PCE ~ 0)
    chk = T.compute_physical_indices(back[PRIMARY], fr=T.FR_DEFAULT)
    assert np.allclose(chk.values, back[T.PHYSICAL_INDICES].values, rtol=1e-9, atol=1e-9)
    print("[3VAR] self-test OK (ida e volta; indices derivados exatos).")


if __name__ == "__main__":
    apply_patches()
    if "--self_test" in sys.argv:
        _self_test()
        sys.exit(0)
    # Reaproveita o bloco __main__ de train_group_A.py sem duplicar codigo.
    args = T._build_parser().parse_args()
    cfg = T.load_config(args.config, T.log)
    cfg = T._apply_cli_overrides(cfg, args)
    T._validate_config(cfg, T.log)
    T.set_global_seed(int(cfg["experiment"]["seed"]))
    df_real = T.load_data(T.resolve_data_path(cfg, T.log))
    T.log.info("[3VAR] Braco de 3 variaveis: saida em %s", T.resolve_output_dir(cfg, subdir_key="main"))
    T.main(df_real, cfg)
