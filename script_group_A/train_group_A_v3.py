"""
train_group_A_v3.py  —  v7.0
==========================
Implementação da metodologia do artigo:

    "Physics-Aware Evaluation of Generative Models for Synthetic
     Tabular Data: A Benchmark in Low-Sample Scientific Settings"

Grupo A: CTGAN, TVAE e WGAN-GP (modelos não-condicionais).

Rationale para treinar todas as 9 features
-------------------------------------------
O espaço de entrada contém 3 atividades primárias (²²⁶Ra, ²³²Th, ⁴⁰K)
e 6 índices derivados (Ra_eq, Th_eq, K_eq, I_γ, I_α, I_BRA). Treinar
com todas as 9 variáveis é essencial porque:

  (1) CORRELAÇÃO MULTIVARIADA: os geradores devem aprender não apenas as
      distribuições marginais, mas a estrutura de dependência conjunta
      entre Ra e I_α, entre K e K_eq, etc. Reduzir a 3 features destruiria
      essa estrutura.

  (2) FIDELIDADE FÍSICA: o PCE (Physical Consistency Error) mede se os
      geradores reproduzem corretamente as equações físicas. Com N=9
      colunas, o gerador tem sinal direto dos índices e pode aprender
      implicitamente as restrições. Se treinado só em 3 features, o
      recálculo dos índices eliminaria o PCE por construção — o que seria
      cientificamente desonesto (não avaliaria fidelidade física).

  (3) ECOLOGIA DO DATASET REAL: o CSV real contém as 9 colunas. Gerar
      dados sintéticos realistas exige reproduzir a mesma estrutura.

Aderência à metodologia (Seção 3)
-----------------------------------
[M-1]  Split estratificado por C=7 classes (Seção 3.2 — Preprocessing).
[M-2]  QuantileTransformer: n_quantiles=min(1000, N_eff), fit somente em
       D_train_eff (Seção 3.2). A limitação de quantis com N=64 é
       documentada e esperada — o QT degrada graciosamente.
[M-3]  BVR calculado pré-clipping para TODOS os modelos (Seção 3.2).
       Threshold τ=5% com flag automática.
[M-4]  PCE para K=6 índices físicos (Seção 3.3).
[M-5]  nPCE normalizada pela média de D_train_eff (Seção 3.3).
[M-6]  GPCI e PCS com K=6 (Seção 3.3 e 3.4.3).
[M-7]  Correlação I_γ × Ra_eq global e por classe (Seção 3.3).
       Flag se Δρ > 0.05.
[M-8]  Scheduled Noise Injection (SNI) no WGAN-GP: φ=80% estabilização
       + 20% generalização (Seção 3.5). CTGAN/TVAE: SNI não aplicável
       via SDV API — regularização via ES e l2scale.
[M-9]  Conditioning Premium CP = (PCS_B − PCS_A) / PCS_A (Seção 3.6).
[M-10] MMD² U-statistic não-viesado com i≠j. Bandwidth via median
       heuristic excluindo diagonal. Bootstrap com 10 repetições para
       estabilidade com N_val pequeno (Seção 3.4.2).
[M-11] TSTR com GBM → I_γ; reporta RMSE e R² (Seção 3.4.4).
[M-12] Early stopping baseado em MMD²_val bootstrap (não W_dist).
[M-13] Fórmulas físicas UNSCEAR 2000 corrigidas.

Bugs corrigidos em relação à v5.0
-----------------------------------
[FIX-1] sni_sigma e sni_phi do CLI não eram sobrescritos por **wgan_params.
         Agora os params de arquitetura são separados dos params de treino.
[FIX-2] BVR calculado apenas no WGAN-GP. Agora calculado para todos os
         modelos via helper _compute_and_save_bvr().
[FIX-3] MMD²_val com N_val=12 causava colapso/instabilidade. Corrigido
         com bootstrap (B=10 repetições, subsampling).
[FIX-4] Token 'clear' solto no Sequential do WGenerator. Removido.
[FIX-5] evaluate() usava 'run_dir' in locals() — frágil. Agora run_dir
         é parâmetro explícito obrigatório.
[FIX-6] grid_search_all usava best_wgan={} vazio (TODO não implementado).
         Agora chama grid_search_wgan_gp() corretamente.
[FIX-7] Logger duplicava linhas em n_repeats>1. Corrigido com guard
         explícito no build_logger.
[FIX-8] es_val_size padrão aumentado de 0.15 para 0.20 para garantir
         N_val≥15 amostras no split interno (mínimo para MMD² estável).

Fórmulas físicas implementadas
--------------------------------
    Ra_eq  = A_Ra + 1.43·A_Th + 0.077·A_K           [UNSCEAR 2000]
    Th_eq  = A_Th + 0.700·A_Ra + 0.055·A_K           [derivado]
    K_eq   = A_K  + 18.46·A_Th + 13.24·A_Ra          [derivado]
    I_γ    = A_Ra/150 + A_Th/100 + A_K/1500          [UNSCEAR 2000]
    I_α    = A_Ra/200                                  [UNSCEAR 2000]
    I_BRA  = A_Ra·(1+Fr)/360 + A_Th/240 + A_K/3600   [Silva 2024]

Uso
----
    # Treinamento com 10 repetições independentes
    python train_group_A_v6.py --mode train --data dados.csv --repeats 10

    # Usando melhores hiperparâmetros do grid search
    python train_group_A_v6.py --mode train --data dados.csv \\
        --grid_search ./grid_search --repeats 10 --sni_sigma 0.05

    # Grid search individual por modelo
    python train_group_A_v6.py --mode grid_search_ctgan --data dados.csv
    python train_group_A_v6.py --mode grid_search_tvae  --data dados.csv
    python train_group_A_v6.py --mode grid_search_wgan  --data dados.csv

    # Grid search completo (todos os modelos)
    python train_group_A_v6.py --mode grid_search_all --data dados.csv
"""

# ════════════════════════════════════════════════════════════════════════════
# IMPORTS
# ════════════════════════════════════════════════════════════════════════════

from __future__ import annotations

import argparse
import itertools
import json
import logging
import os
import pickle
import random
import sys
import time
import warnings
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.spatial.distance import cdist
from scipy.stats import ks_2samp, pearsonr, wasserstein_distance
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import (StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.preprocessing import QuantileTransformer
from torch.utils.data import DataLoader, TensorDataset

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# ════════════════════════════════════════════════════════════════════════════
# LOGGING
# ════════════════════════════════════════════════════════════════════════════

_LOG_FMT = "%(asctime)s | %(levelname)-8s | %(name)-22s | %(message)s"
_DATE_FMT = "%Y-%m-%d %H:%M:%S"

# Registro global de loggers já construídos para evitar duplicação [FIX-7]
_LOGGERS_BUILT: set = set()


def build_logger(name: str,
                 log_file: Optional[Path] = None,
                 level: int = logging.DEBUG) -> logging.Logger:
    """
    Constrói logger nomeado com dois handlers:
      - StreamHandler (stdout): nível INFO — visível em tempo real.
      - FileHandler (log_file): nível DEBUG — diagnósticos completos.

    Guarda em _LOGGERS_BUILT para evitar adição duplicada de handlers
    em execuções com n_repeats > 1 [FIX-7].
    """
    logger = logging.getLogger(name)
    if name in _LOGGERS_BUILT:
        return logger
    _LOGGERS_BUILT.add(name)

    logger.setLevel(level)
    fmt = logging.Formatter(_LOG_FMT, datefmt=_DATE_FMT)
    logger.propagate = False  # evita propagação para root logger

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


log = build_logger("grupo_A")  # logger global de módulo

# ════════════════════════════════════════════════════════════════════════════
# CONSTANTES GLOBAIS
# ════════════════════════════════════════════════════════════════════════════

SEED: int = 42

# Ordem canônica das 9 colunas contínuas do dataset
CONTINUOUS_COLS: List[str] = [
    "226Ra", "232Th", "40K",
    "Raeq", "Theq", "Keq",
    "IG", "IA", "IB",
]

# Nomes K=6 índices físicos avaliados pelo PCE/nPCE
PHYSICAL_INDICES: List[str] = ["Raeq", "Theq", "Keq", "IG", "IA", "IB"]

# Rótulos para exibição em gráficos
COL_LABELS: Dict[str, str] = {
    "226Ra": "²²⁶Ra (Bq/kg)",
    "232Th": "²³²Th (Bq/kg)",
    "40K": "⁴⁰K (Bq/kg)",
    "Raeq": "Ra_eq (Bq/kg)",
    "Theq": "Th_eq (Bq/kg)",
    "Keq": "K_eq (Bq/kg)",
    "IG": "I_γ",
    "IA": "I_α",
    "IB": "I_BRA",
}

# Limites regulatórios UNSCEAR/ICRP — usados nos box plots
UNSCEAR_LIMITS: Dict[str, float] = {
    "Raeq": 370.0,
    "IG": 1.0,
    "IA": 1.0,
    "IB": 1.0,
}

# Fração de emanação de radônio para I_BRA [Silva 2024]
FR_DEFAULT: float = 0.20

# Threshold para Boundary Violation Rate [M-3]
BVR_THRESHOLD: float = 0.05

# Threshold para flag de correlação I_γ × Ra_eq por classe [M-7]
DELTA_RHO_THRESHOLD: float = 0.05

# Paleta de cores consistente entre todos os gráficos
PAL_REAL = "#888888"
PAL_MODELS = ["#2176ae", "#e05c5c", "#3a9e6a", "#e07c2a"]

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = Path("/home/laasc/NancyB_linux/testes_gan/Data/"
                    "Tabela_clean_radionuclideus.csv")
DEFAULT_OUT = SCRIPT_DIR / "outputs_grupo_A_v6"
DEFAULT_GS = SCRIPT_DIR / "grid_search"

# ════════════════════════════════════════════════════════════════════════════
# IMPORTS OPCIONAIS (SDV)
# ════════════════════════════════════════════════════════════════════════════

try:
    from sdv.metadata import SingleTableMetadata
    from sdv.single_table import CTGANSynthesizer, TVAESynthesizer

    SDV_OK = True
except ImportError:
    SDV_OK = False
    log.warning("SDV não instalado — CTGAN/TVAE serão pulados. "
                "Instale com: pip install sdv")


# ════════════════════════════════════════════════════════════════════════════
# REPRODUTIBILIDADE
# ════════════════════════════════════════════════════════════════════════════

def set_global_seed(seed: int, logger: logging.Logger = log) -> None:
    """Fixa seeds em Python, NumPy, PyTorch e CUDA para reprodutibilidade."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    logger.debug("Seed global fixada: %d", seed)


def log_hardware(logger: logging.Logger = log) -> None:
    """Registra disponibilidade de GPU e versão CUDA."""
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        logger.info("GPU: %s | Memória: %.1f GB | CUDA: %s",
                    torch.cuda.get_device_name(0),
                    props.total_memory / 1e9,
                    torch.version.cuda)
    else:
        logger.info("GPU não disponível — usando CPU.")


# ════════════════════════════════════════════════════════════════════════════
# FÓRMULAS FÍSICAS  [M-4] [M-13]
# ════════════════════════════════════════════════════════════════════════════

def compute_physical_indices(df: pd.DataFrame,
                             fr: float = FR_DEFAULT) -> pd.DataFrame:
    """
    Calcula os K=6 índices físicos a partir das atividades primárias.

    Parâmetros
    ----------
    df : DataFrame com colunas '226Ra', '232Th', '40K' (Bq/kg).
    fr : Fração de emanação de radônio para I_BRA (padrão: 0.20).

    Retorna
    -------
    DataFrame com 6 colunas de índices (mesmo índice que df).

    Fórmulas
    --------
        Ra_eq  = A_Ra + 1.43·A_Th + 0.077·A_K           [UNSCEAR 2000]
        Th_eq  = A_Th + 0.700·A_Ra + 0.055·A_K           [derivado]
        K_eq   = A_K  + 18.46·A_Th + 13.24·A_Ra          [derivado]
        I_γ    = A_Ra/150 + A_Th/100 + A_K/1500          [UNSCEAR 2000]
        I_α    = A_Ra/200                                  [UNSCEAR 2000]
        I_BRA  = A_Ra·(1+fr)/360 + A_Th/240 + A_K/3600   [Silva 2024]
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


# ════════════════════════════════════════════════════════════════════════════
# DADOS — CARREGAMENTO E SPLITS  [M-1]
# ════════════════════════════════════════════════════════════════════════════

def load_data(csv_path: Optional[Path] = None,
              logger: logging.Logger = log) -> pd.DataFrame:
    """
    Carrega o CSV de radionuclídeos e valida colunas obrigatórias.

    Preserva a coluna 'Material' para o split estratificado [M-1].
    Remove colunas auxiliares (Samples, id, sample).
    """
    path = csv_path or DEFAULT_DATA
    if not path.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {path}\n"
            f"Use: --data /caminho/para/arquivo.csv"
        )
    logger.info("Carregando: %s", path)
    df = pd.read_csv(path)
    logger.info("CSV lido: %d amostras × %d colunas", *df.shape)

    # Normaliza nome da coluna de classe
    mat_cols = [c for c in df.columns
                if c.lower() in {"material", "categoria", "category"}]
    if mat_cols and mat_cols[0] != "Material":
        df = df.rename(columns={mat_cols[0]: "Material"})

    # Remove colunas de identificação
    drop_cols = [c for c in df.columns
                 if c.lower() in {"samples", "id", "sample"}]
    if drop_cols:
        df = df.drop(columns=drop_cols)
        logger.info("Colunas auxiliares removidas: %s", drop_cols)

    # Valida presença de todas as features
    missing = [c for c in CONTINUOUS_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Colunas obrigatórias ausentes no CSV: {missing}")

    keep = CONTINUOUS_COLS + (["Material"] if "Material" in df.columns else [])
    df_out = df[keep].copy()
    logger.info("Dataset final: %d amostras × %d features contínuas + 1 classe",
                len(df_out), len(CONTINUOUS_COLS))
    return df_out


def split_data_stratified(df: pd.DataFrame,
                          test_size: float = 0.30,
                          seed: int = SEED,
                          logger: logging.Logger = log,
                          ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    [M-1] Split estratificado 70/30 por classe Material (C=7).

    Garante representação de todas as classes — incluindo a menor
    (CB, n=6) — em ambos os conjuntos. Requisito da Seção 3.2.
    """
    if "Material" not in df.columns:
        logger.warning("[M-1] Coluna 'Material' ausente — split não estratificado.")
        df_train, df_test = train_test_split(
            df, test_size=test_size, random_state=seed, shuffle=True)
    else:
        df_train, df_test = train_test_split(
            df, test_size=test_size, random_state=seed,
            stratify=df["Material"], shuffle=True)

    logger.info("[M-1] Split estratificado: treino=%d | teste=%d",
                len(df_train), len(df_test))
    if "Material" in df.columns:
        logger.info("  Treino: %s", df_train["Material"].value_counts().to_dict())
        logger.info("  Teste:  %s", df_test["Material"].value_counts().to_dict())

    return df_train, df_test


def split_train_val(df_train: pd.DataFrame,
                    val_size: float = 0.20,
                    seed: int = SEED,
                    logger: logging.Logger = log,
                    min_val_size: int = 3,
                    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split interno estratificado para early stopping via MMD²_val.

    val_size=0.20 garante N_val≥15 com N_train=76, mínimo para
    estabilidade do estimador MMD² U-statistic [FIX-8].

    [FIX-14] Adiciona min_val_size para garantir que validação nunca
    fique vazia, mesmo com datasets muito pequenos.

    Parâmetros
    ----------
    df_train : DataFrame de treino.
    val_size : Fração para validação (padrão: 0.20).
    seed : Semente aleatória.
    logger : Logger para mensagens.
    min_val_size : Número mínimo de amostras no conjunto de validação.
                   Se o split resultar em menos, ajusta para garantir.

    Retorna
    -------
    (df_train_eff, df_val) : Tupla com conjuntos de treino efetivo e validação.
    """
    n_total = len(df_train)

    # Garante tamanho mínimo para validação
    target_val = max(min_val_size, int(n_total * val_size))

    # Se o dataset é muito pequeno para ter val_size% + min_val_size
    if n_total <= target_val + 1:
        logger.warning(
            f"Dataset muito pequeno (n={n_total}) para split {val_size * 100:.0f}% "
            f"com mínimo de {min_val_size} amostras. "
            f"Usando leave-one-out: train_eff={n_total - 1}, val=1"
        )
        df_val = df_train.iloc[[-1]].copy()
        df_eff = df_train.iloc[:-1].copy()
        return df_eff, df_val

    if "Material" in df_train.columns:
        min_count = df_train["Material"].value_counts().min()
        if min_count < 2:
            logger.warning(
                f"Classe com <2 amostras ({min_count}) em df_train — "
                "split val sem estratificação."
            )
            df_eff, df_val = train_test_split(
                df_train, test_size=target_val / n_total,
                random_state=seed, shuffle=True
            )
        else:
            df_eff, df_val = train_test_split(
                df_train, test_size=target_val / n_total,
                random_state=seed,
                stratify=df_train["Material"]
            )
    else:
        df_eff, df_val = train_test_split(
            df_train, test_size=target_val / n_total,
            random_state=seed, shuffle=True
        )

    # Garantia final: se df_val estiver vazio, força uma amostra
    if len(df_val) == 0:
        logger.error(
            "df_val vazio após split! Isso não deveria acontecer. "
            "Forçando uso da última amostra como validação."
        )
        df_val = df_train.iloc[[-1]].copy()
        df_eff = df_train.iloc[:-1].copy()

    logger.info(
        "Split interno: treino_eff=%d | val=%d (%.0f%%, mínimo=%d)",
        len(df_eff), len(df_val),
        100 * len(df_val) / n_total, min_val_size
    )

    # Log da distribuição de classes na validação (se disponível)
    if "Material" in df_val.columns:
        logger.debug("  Validação por classe: %s",
                     df_val["Material"].value_counts().to_dict())

    return df_eff, df_val


def drop_material(df: pd.DataFrame) -> pd.DataFrame:
    """Remove coluna Material, retorna apenas CONTINUOUS_COLS."""
    return df.drop(columns=["Material"], errors="ignore")[CONTINUOUS_COLS].copy()


# ════════════════════════════════════════════════════════════════════════════
# PRÉ-PROCESSAMENTO  [M-2]
# ════════════════════════════════════════════════════════════════════════════
def fit_preprocessor(df_train_eff: pd.DataFrame,
                     logger: logging.Logger = log,
                     log_transform_ra: bool = False,
                     log_transform_th: bool = False,
                     n_quantiles: int = 500) -> Tuple[QuantileTransformer, Dict]:
    """
    [M-2] Ajusta QuantileTransformer APENAS em df_train_eff.
    """
    df_temp = drop_material(df_train_eff).copy()
    transform_info = {
        "log_transform_ra": log_transform_ra,
        "log_transform_th": log_transform_th,
        "n_quantiles_requested": n_quantiles,
    }

    # Aplica log1p no Rádio-226 se solicitado
    if log_transform_ra:
        logger.info("[M-2] Aplicando log1p no ²²⁶Ra antes do QuantileTransformer")
        ra_min = df_temp["226Ra"].min()
        ra_max = df_temp["226Ra"].max()
        transform_info["ra_original_range"] = (float(ra_min), float(ra_max))
        df_temp["226Ra"] = np.log1p(df_temp["226Ra"])
        logger.debug(
            f"  log1p(²²⁶Ra): [{ra_min:.2f}, {ra_max:.2f}] → [{df_temp['226Ra'].min():.4f}, {df_temp['226Ra'].max():.4f}]")

    # Aplica log1p no Tório-232 se solicitado
    if log_transform_th:
        logger.info("[M-2] Aplicando log1p no ²³²Th antes do QuantileTransformer")
        th_min = df_temp["232Th"].min()
        th_max = df_temp["232Th"].max()
        transform_info["th_original_range"] = (float(th_min), float(th_max))
        df_temp["232Th"] = np.log1p(df_temp["232Th"])
        logger.debug(
            f"  log1p(²³²Th): [{th_min:.2f}, {th_max:.2f}] → [{df_temp['232Th'].min():.4f}, {df_temp['232Th'].max():.4f}]")

    n = len(df_temp)
    # Calcula quantis efetivos (não pode exceder número de amostras)
    effective_quantiles = min(n_quantiles, n)

    qt = QuantileTransformer(
        n_quantiles=effective_quantiles,
        output_distribution="normal",
        random_state=SEED,
    )
    X = df_temp.values.astype(np.float32)
    qt.fit(X)

    # Log mais claro
    if effective_quantiles < n_quantiles:
        logger.info(
            "[M-2] QuantileTransformer | n_quantiles=%d (solicitado=%d, limitado por N_eff=%d) | log1p(²²⁶Ra)=%s | log1p(²³²Th)=%s",
            effective_quantiles, n_quantiles, n,
            "ON" if log_transform_ra else "OFF",
            "ON" if log_transform_th else "OFF")
    else:
        logger.info("[M-2] QuantileTransformer | n_quantiles=%d | N_eff=%d | log1p(²²⁶Ra)=%s | log1p(²³²Th)=%s",
                    effective_quantiles, n,
                    "ON" if log_transform_ra else "OFF",
                    "ON" if log_transform_th else "OFF")

    transform_info["n_quantiles_effective"] = effective_quantiles

    return qt, transform_info

def inverse_and_clip(arr: np.ndarray,
                     qt: QuantileTransformer,
                     transform_info: Dict = None) -> pd.DataFrame:
    """
    Reverte a normalização QT e aplica restrição de não-negatividade.
    Suporta inversão das transformações log1p se aplicadas.
    """
    # Primeiro: inversão do QT
    df = pd.DataFrame(
        qt.inverse_transform(arr),
        columns=CONTINUOUS_COLS,
    )

    # Segundo: inversão do log1p do Rádio-226 se aplicado
    if transform_info and transform_info.get("log_transform_ra", False):
        df["226Ra"] = np.expm1(df["226Ra"])

    # Terceiro: inversão do log1p do Tório-232 se aplicado
    if transform_info and transform_info.get("log_transform_th", False):
        df["232Th"] = np.expm1(df["232Th"])

    # Quarto: clipping para não-negatividade
    df = np.clip(df, 0.0, None)

    return df


def transform(df: pd.DataFrame,
              qt: QuantileTransformer,
              transform_info: Dict = None) -> np.ndarray:
    """
    Aplica transformação QT pré-ajustada.
    Suporta aplicação dos logs se configurados.
    """
    df_temp = drop_material(df).copy()

    # Aplica log1p no Rádio-226 se configurado
    if transform_info and transform_info.get("log_transform_ra", False):
        df_temp["226Ra"] = np.log1p(df_temp["226Ra"])

    # Aplica log1p no Tório-232 se configurado
    if transform_info and transform_info.get("log_transform_th", False):
        df_temp["232Th"] = np.log1p(df_temp["232Th"])

    return qt.transform(df_temp.values.astype(np.float32)).astype(np.float32)

# ════════════════════════════════════════════════════════════════════════════
# BVR — BOUNDARY VIOLATION RATE  [M-3]
# ════════════════════════════════════════════════════════════════════════════

def compute_bvr(arr_raw: np.ndarray,
                logger: logging.Logger = log) -> Dict[str, float]:
    """
    [M-3] Calcula BVR pré-clipping para cada variável.

    BVR_j = proporção de amostras geradas com valor < 0 ANTES do clipping.
    Um BVR alto indica que o gerador está produzindo valores fora do
    suporte físico, o que pode sinalizar colapso de modo ou overfitting.

    Parâmetros
    ----------
    arr_raw : array shape (M, 9) com valores NO ESPAÇO ORIGINAL
              (após inverse_transform, ANTES do clip).
    threshold : τ = 5%. Variáveis acima são flagadas.

    Retorna
    -------
    Dict {coluna: BVR_j} com valores em [0, 1].
    """
    bvr: Dict[str, float] = {}
    flags: List[str] = []

    for j, col in enumerate(CONTINUOUS_COLS):
        rate = float(np.mean(arr_raw[:, j] < 0))
        bvr[col] = round(rate, 6)
        if rate > BVR_THRESHOLD:
            flags.append(col)
        logger.debug("  BVR %-8s = %.4f%% [%s]",
                     col, rate * 100,
                     "FLAG" if rate > BVR_THRESHOLD else "OK")

    if flags:
        logger.warning("[M-3] BVR > %.0f%% detectado em: %s",
                       BVR_THRESHOLD * 100, flags)
    else:
        logger.info("[M-3] BVR: todas as variáveis abaixo de %.0f%% — OK",
                    BVR_THRESHOLD * 100)
    return bvr


def _compute_and_save_bvr(arr_raw: np.ndarray,
                          model_name: str,
                          run_dir: Path,
                          logger: logging.Logger) -> Dict[str, float]:
    """
    Calcula BVR pré-clipping e persiste em JSON nomeado por modelo [FIX-2].

    Centraliza a lógica de BVR para CTGAN, TVAE e WGAN-GP, evitando
    que apenas o WGAN-GP tivesse BVR disponível (bug da v5.0).
    """
    bvr = compute_bvr(arr_raw, logger)
    fname = f"bvr_{model_name.lower().replace('-', '_')}.json"
    bvr_path = run_dir / fname
    with open(bvr_path, "w") as f:
        json.dump(bvr, f, indent=2)
    logger.info("[M-3] BVR salvo: %s", bvr_path)
    return bvr


# ════════════════════════════════════════════════════════════════════════════
# PCE / nPCE / GPCI / PCS  [M-4] [M-5] [M-6]
# ════════════════════════════════════════════════════════════════════════════

def compute_pce(df_syn: pd.DataFrame,
                df_train_eff: pd.DataFrame,
                fr: float = FR_DEFAULT,
                logger: logging.Logger = log,
                ) -> Dict[str, float]:
    """
    [M-4][M-5][M-6] PCE, nPCE, GPCI e PCS para os K=6 índices físicos.

    PCE_k mede o quanto o gerador violou as equações físicas: é o RMSE
    entre o valor gerado pelo modelo para o índice k e o valor que esse
    índice deveria ter se calculado deterministicamente a partir das
    atividades primárias geradas.

    PCE_k  = RMSE(df_syn[k] − f_k(df_syn[Ra, Th, K]))
    nPCE_k = PCE_k / |mean(f_k(D_train_eff))|   [normalização por escala]
    GPCI   = mean(nPCE_k) para k=1..K           [índice global]
    PCS    = 1 − mean(min(nPCE_k, 1))           [score em [0,1]]

    Um PCE alto significa que o gerador aprendeu distribuições marginais
    razoáveis, mas não respeitou as equações físicas que relacionam as
    variáveis — o que é fisicamente inconsistente.
    """
    phys_syn = compute_physical_indices(df_syn, fr=fr)
    phys_train = compute_physical_indices(drop_material(df_train_eff), fr=fr)

    results: Dict[str, float] = {}
    npce_values: List[float] = []

    logger.info("[M-4] PCE / nPCE (K=%d índices físicos):", len(PHYSICAL_INDICES))
    logger.info("  %-8s  %12s  %12s  %12s  %s",
                "Índice", "PCE", "nPCE", "µ_train", "Status")

    for k in PHYSICAL_INDICES:
        if k not in df_syn.columns or k not in phys_syn.columns:
            logger.warning("  Índice '%s' ausente nos dados sintéticos.", k)
            continue

        residual = df_syn[k].values - phys_syn[k].values
        pce = float(np.sqrt(np.mean(residual ** 2)))
        mean_train = float(phys_train[k].mean())
        npce = pce / (abs(mean_train) + 1e-9)

        results[f"PCE_{k}"] = round(pce, 6)
        results[f"nPCE_{k}"] = round(npce, 6)
        npce_values.append(npce)

        status = "OK" if npce < 0.10 else ("AVISO" if npce < 0.20 else "ALTO")
        logger.info("  %-8s  %12.6f  %12.6f  %12.4f  [%s]",
                    k, pce, npce, mean_train, status)

    K = len(npce_values)
    if K > 0:
        gpci = float(np.mean(npce_values))
        pcs = float(1.0 - np.mean([min(v, 1.0) for v in npce_values]))
        results["GPCI"] = round(gpci, 6)
        results["PCS"] = round(pcs, 6)
        logger.info("[M-6] GPCI=%.6f | PCS=%.6f (K=%d)", gpci, pcs, K)
    else:
        results["GPCI"] = float("nan")
        results["PCS"] = float("nan")
        logger.warning("[M-6] Nenhum índice calculado — GPCI/PCS indefinidos.")

    return results


# ════════════════════════════════════════════════════════════════════════════
# CORRELAÇÃO I_γ × Ra_eq  [M-7]
# ════════════════════════════════════════════════════════════════════════════

def compute_correlation_by_class(df_syn: pd.DataFrame,
                                 df_test: pd.DataFrame,
                                 logger: logging.Logger = log,
                                 ) -> Dict[str, float]:
    """
    [M-7] Correlação de Pearson ρ(I_γ, Ra_eq) global e por classe.

    Para modelos não-condicionais (Grupo A), df_syn não contém coluna
    Material. A correlação global é comparada com a do conjunto de teste.
    Por classe, usa-se df_test como referência (real).

    Flag se |ρ_real − ρ_sint| > Δρ_threshold = 0.05.

    A correlação I_γ × Ra_eq é fisicamente esperada pois ambos dependem
    linearmente de A_Ra. Um Δρ alto indica que o gerador não aprendeu
    a co-variação física entre essas variáveis.
    """
    results: Dict[str, float] = {}
    if "IG" not in df_test.columns or "Raeq" not in df_test.columns:
        logger.warning("[M-7] Colunas IG/Raeq ausentes em df_test.")
        return results
    if "IG" not in df_syn.columns or "Raeq" not in df_syn.columns:
        logger.warning("[M-7] Colunas IG/Raeq ausentes em df_syn.")
        return results

    rho_real, _ = pearsonr(df_test["IG"].values, df_test["Raeq"].values)
    rho_syn, _ = pearsonr(df_syn["IG"].values, df_syn["Raeq"].values)
    delta_rho = abs(rho_real - rho_syn)
    flag = delta_rho > DELTA_RHO_THRESHOLD

    results["rho_IG_Raeq_real"] = round(float(rho_real), 4)
    results["rho_IG_Raeq_syn"] = round(float(rho_syn), 4)
    results["delta_rho_IG_Raeq"] = round(float(delta_rho), 4)

    logger.info("[M-7] ρ(I_γ, Ra_eq) | real=%.4f | sint=%.4f | "
                "Δρ=%.4f [%s]",
                rho_real, rho_syn, delta_rho,
                "FLAG: ruído físico detectado" if flag else "OK")

    if "Material" in df_test.columns:
        logger.info("[M-7] ρ por classe (df_test):")
        for cls in sorted(df_test["Material"].unique()):
            sub = df_test[df_test["Material"] == cls]
            if len(sub) < 3:
                logger.debug("  %-20s n=%d — insuficiente.", cls, len(sub))
                continue
            rho_cls, _ = pearsonr(sub["IG"].values, sub["Raeq"].values)
            results[f"rho_IG_Raeq_real_{cls}"] = round(float(rho_cls), 4)
            logger.info("  %-20s rho_real=%.4f (n=%d)", cls, rho_cls, len(sub))

    return results


# ════════════════════════════════════════════════════════════════════════════
# MMD²  [M-10]
# ══════════════════════════════════
def _mmd_sigma(X: np.ndarray, Y: np.ndarray,
               percentile: float = 50.0,
               logger: logging.Logger = None) -> float:
    """
    [FIX-26] Bandwidth via percentil da distribuição de distâncias.

    Para N pequeno, a mediana pode ser instável. Usar percentil 75%
    (ou 90%) dá uma estimativa mais robusta das distâncias típicas
    entre pontos diferentes.
    """
    Z = np.vstack([X, Y])
    d2 = cdist(Z, Z, "sqeuclidean")
    np.fill_diagonal(d2, np.nan)

    # Usa percentil configurável (default 75%)
    dist_threshold = float(np.nanpercentile(d2, percentile))

    # Piso mais realista: 1e-3 (não 1e-4)
    MIN_DIST = 1e-3
    if dist_threshold < MIN_DIST:
        if logger:
            logger.debug(f"_mmd_sigma: distância muito pequena ({dist_threshold:.2e}) → ajustada para {MIN_DIST:.2e}")
        dist_threshold = MIN_DIST

    sigma = float(np.sqrt(dist_threshold / 2.0))
    return sigma


def mmd_rbf(X: np.ndarray, Y: np.ndarray,
            biased: bool = True,  # NOVO: usar biased para N pequeno
            logger: logging.Logger = log) -> float:
    """
    [FIX-27] MMD² com opção de estimador biased para N pequeno.

    Para N < 50, o estimador unbiased (U-statistic) tem variância alta
    e frequentemente produz valores negativos. O estimador biased
    (V-statistic) é mais estável para amostras pequenas, mesmo sendo
    tecnicamente viesado.
    """
    n, m = len(X), len(Y)

    if n < 2 or m < 2:
        return 0.0

    sigma = _mmd_sigma(X, Y, percentile=75.0, logger=logger)  # usa percentil 75%
    gamma = 1.0 / (2.0 * sigma ** 2)

    Kxx = np.exp(-cdist(X, X, "sqeuclidean") * gamma)
    Kyy = np.exp(-cdist(Y, Y, "sqeuclidean") * gamma)
    Kxy = np.exp(-cdist(X, Y, "sqeuclidean") * gamma)

    if biased:
        # Estimador biased (V-statistic) - estável, sempre não-negativo
        term_xx = Kxx.mean()
        term_yy = Kyy.mean()
        term_xy = Kxy.mean()
        mmd2_raw = term_xx + term_yy - 2.0 * term_xy
    else:
        # Estimador unbiased (U-statistic) - correto mas instável para N pequeno
        np.fill_diagonal(Kxx, 0.0)
        np.fill_diagonal(Kyy, 0.0)
        term_xx = Kxx.sum() / (n * (n - 1))
        term_yy = Kyy.sum() / (m * (m - 1))
        term_xy = Kxy.mean()
        mmd2_raw = term_xx + term_yy - 2.0 * term_xy

    # Clipping apenas para valores muito negativos (erro numérico)
    if mmd2_raw < -1e-6:
        logger.debug(f"[M-10] MMD² negativo ({mmd2_raw:.6f}) — usando 0")
        return 0.0

    return float(mmd2_raw)


# ============================================================

def mmd_rbf_bootstrap(X: np.ndarray, Y: np.ndarray,
                      n_boot: int = 10,
                      subsample: int = None,
                      biased: bool = True,  # NOVO
                      seed: int = SEED,
                      logger: logging.Logger = log) -> float:
    """
    [FIX-28] MMD² com bootstrap para estabilidade em N pequeno.

    Usa estimador biased por padrão (mais estável para N_val pequeno).

    Parâmetros
    ----------
    X, Y : arrays de dados
    n_boot : número de amostras bootstrap
    subsample : tamanho da subamostra (default: min(50, len(X), len(Y)))
    biased : usar estimador biased (recomendado para N pequeno)
    seed : semente aleatória
    logger : logger
    """
    rng = np.random.default_rng(seed)
    vals = []
    nx, ny = len(X), len(Y)

    if subsample is None:
        subsample = min(50, nx, ny)

    for _ in range(n_boot):
        ix = rng.choice(nx, size=min(subsample, nx), replace=True)
        iy = rng.choice(ny, size=min(subsample, ny), replace=True)

        # Suprime warnings dentro do bootstrap
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="MMD² negativo")
            mmd_val = mmd_rbf(X[ix], Y[iy], biased=biased, logger=logger)
            vals.append(mmd_val)

    med = float(np.median(vals))
    logger.debug(f"[M-10] MMD² bootstrap | B={n_boot} | subsample={subsample} | "
                 f"biased={biased} | median={med:.6f} | std={float(np.std(vals)):.6f}")

    return med


def mmd_sanity_check(X_real: np.ndarray,
                     logger: logging.Logger = log) -> None:
    """
    Teste de sanidade do MMD² antes da avaliação principal.
    - MMD²(real, real) ≈ 0 (mesmo distribuição)
    - MMD²(real, ruído×10) >> 0 (distribuições distintas)
    """
    n = min(50, len(X_real))
    mmd_self = mmd_rbf(X_real[:n], X_real[:n], logger)
    noise = np.random.randn(n, X_real.shape[1]) * 10.0
    mmd_noise = mmd_rbf(X_real[:n], noise, logger)
    logger.info("Sanidade MMD² | (real,real)=%.6f [≈0] | "
                "(real,ruído×10)=%.6f [>>0]",
                mmd_self, mmd_noise)
    if mmd_self > 0.05:
        logger.warning("MMD²(real,real)=%.4f > 0.05 — possível bug.", mmd_self)
    if mmd_noise < 0.01:
        logger.warning("MMD²(real,ruído)=%.4f < 0.01 — σ pode estar colapsando.",
                       mmd_noise)


# ════════════════════════════════════════════════════════════════════════════
# EARLY STOPPING
# ════════════════════════════════════════════════════════════════════════════

@dataclass
class EarlyStopper:
    """
    Monitor de MMD²_val (menor = melhor) com restauração do melhor estado.

    Para n_checks <= warmup: nunca sinaliza parada (fase aquecimento).
    Após warmup: sinaliza se checks_no_improve >= patience.

    O estado do melhor modelo é armazenado em best_state para ser
    restaurado ao final do treinamento.
    """
    patience: int = 15
    min_delta: float = 1e-4
    warmup: int = 5

    best_score: float = field(default=float("inf"), init=False)
    best_state: object = field(default=None, init=False)
    checks_no_improve: int = field(default=0, init=False)
    n_checks: int = field(default=0, init=False)
    best_check: int = field(default=0, init=False)

    def step(self, score: float, state: object = None) -> bool:
        """Atualiza o estado. Retorna True se deve parar."""
        self.n_checks += 1
        if score < self.best_score - self.min_delta:
            self.best_score = score
            self.best_check = self.n_checks
            self.best_state = state
            self.checks_no_improve = 0
        else:
            self.checks_no_improve += 1
        if self.n_checks <= self.warmup:
            return False
        return self.checks_no_improve >= self.patience

    def summary(self) -> str:
        return (f"best={self.best_score:.6f}@ck{self.best_check} "
                f"no_improve={self.checks_no_improve}/{self.patience}")


def _eval_mmd_val(df_val: pd.DataFrame,
                  qt: QuantileTransformer,
                  transform_info: Dict,
                  n_samples: int,
                  logger: logging.Logger,
                  synth=None,
                  G: Optional[nn.Module] = None,
                  latent_dim: int = 64,
                  device: Optional[torch.device] = None) -> float:
    """
    [FIX-30] Avaliação MMD²_val com estimador biased (estável para N pequeno).
    """
    try:
        if G is not None:
            G.eval()
            with torch.no_grad():
                z = torch.randn(n_samples, latent_dim, device=device)
                fake = G(z).cpu().numpy()
            G.train()
            df_s = inverse_and_clip(fake, qt, transform_info)
            cols_to_use = CONTINUOUS_COLS
        else:
            df_s = synth.sample(n_samples)
            available_cols = [c for c in CONTINUOUS_COLS if c in df_s.columns]
            missing_cols = set(CONTINUOUS_COLS) - set(available_cols)

            if missing_cols:
                logger.error(f"[_eval_mmd_val] Colunas faltando: {missing_cols}")
                return float("inf")

            cols_to_use = available_cols if len(available_cols) != len(CONTINUOUS_COLS) else CONTINUOUS_COLS

            for col in cols_to_use:
                df_s[col] = np.clip(df_s[col], 0.0, None)

        X_val = drop_material(df_val)[cols_to_use].values.astype(float)
        X_syn = df_s[cols_to_use].values.astype(float)

        if len(X_val) < 2 or len(X_syn) < 2:
            logger.warning(f"[_eval_mmd_val] Amostras pequenas demais: val={len(X_val)}, syn={len(X_syn)}")
            return float("inf")

        subsample_size = min(50, len(X_val), len(X_syn))

        # USANDO biased=True para estabilidade com N pequeno
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="MMD² negativo")
            return mmd_rbf_bootstrap(
                X_val, X_syn,
                n_boot=10,
                subsample=subsample_size,
                biased=True,  # NOVO: estimador biased
                logger=logger
            )
    except Exception as exc:
        logger.warning(f"_eval_mmd_val falhou: {exc}", exc_info=True)
        return float("inf")

# ════════════════════════════════════════════════════════════════════════════
# SCHEDULED NOISE INJECTION (SNI)  [M-8]
# ════════════════════════════════════════════════════════════════════════════

def apply_sni(X: np.ndarray,
              epoch: int,
              total_epochs: int,
              phi: float = 0.80,
              sigma_eta: float = 0.05,
              logger: logging.Logger = log) -> np.ndarray:
    """
    [M-8] Scheduled Noise Injection — Seção 3.5 do artigo.

    Fase 1 — Estabilização (época ≤ φ·E):
        Batch sem perturbação. O gerador converge para uma solução
        estável que captura a geometria do manifold radiológico.

    Fase 2 — Generalização (época > φ·E):
        Injeta η ~ N(0, σ_η) em cada batch. A perturbação gaussiana
        'agita' a trajetória de otimização para fora de mínimos agudos
        (associados a overfitting em N pequeno), favorecendo regiões
        mais planas da loss landscape com melhor generalização
        (Izmailov et al., 2018; Blanc et al., 2020).

    Parâmetros
    ----------
    X           : batch normalizado pelo QT (shape: B × 9).
    epoch       : época atual (1-indexed).
    total_epochs: total de épocas planejadas (usado para calcular limiar).
    phi         : fração de épocas de estabilização (padrão: 0.80).
    sigma_eta   : desvio padrão do ruído injetado (padrão: 0.05).
    """
    threshold = int(phi * total_epochs)
    if epoch <= threshold:
        return X
    eta = np.random.normal(0.0, sigma_eta, X.shape).astype(np.float32)
    if epoch == threshold + 1:
        logger.info("[M-8] SNI ativado na época %d "
                    "(φ=%.0f%%, σ_η=%.4f)", epoch, phi * 100, sigma_eta)
    return X + eta


# ════════════════════════════════════════════════════════════════════════════
# ARQUITETURAS WGAN-GP  [FIX-4]
# ════════════════════════════════════════════════════════════════════════════

class WGenerator(nn.Module):
    """
    Generator MLP para WGAN-GP com LayerNorm.

    Arquitetura: z → [Linear → LayerNorm → LeakyReLU] × 3 → Linear → x̃

    LayerNorm (ao invés de BatchNorm) é preferível para batches pequenos
    (N=16), pois a BatchNorm colapsa com B pequeno.
    Inicialização Xavier uniform garante gradientes de escala adequada
    no início do treinamento.

    [FIX-4]: Removido token 'clear' solto que estava na v5.0.
    """

    def __init__(self, latent_dim: int, out_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, out_dim),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class WCritic(nn.Module):
    """
    Crítico MLP para WGAN-GP SEM normalização.

    Arquitetura: x → [Linear → LeakyReLU] × 3 → Linear → escalar

    BatchNorm é explicitamente proibida no crítico do WGAN-GP (Gulrajani
    et al., 2017) porque interfere com o gradient penalty. LayerNorm
    também pode causar problemas sutis — aqui usamos apenas LeakyReLU.
    """

    def __init__(self, in_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, 1),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def gradient_penalty(C: WCritic,
                     real: torch.Tensor,
                     fake: torch.Tensor,
                     device: torch.device,
                     lambda_gp: float) -> torch.Tensor:
    """
    Gradient Penalty (Gulrajani et al., 2017, Eq. 3).

    Penaliza o crítico quando a norma do gradiente em relação às
    interpolações entre real e fake se afasta de 1 (condição de
    1-Lipschitz). Sem este termo, o WGAN diverge numericamente.

    GP = λ · E[(||∇_x̂ C(x̂)||₂ − 1)²]
    onde x̂ ~ U(real, fake) são pontos de interpolação aleatórios.
    """
    n = min(real.size(0), fake.size(0))
    real, fake = real[:n], fake[:n]
    eps = torch.rand(n, 1, device=device)
    x_hat = (eps * real + (1.0 - eps) * fake).requires_grad_(True)
    c_hat = C(x_hat)
    grads = torch.autograd.grad(
        outputs=c_hat, inputs=x_hat,
        grad_outputs=torch.ones_like(c_hat),
        create_graph=True, retain_graph=True, only_inputs=True,
    )[0]
    gp = lambda_gp * ((grads.reshape(n, -1).norm(2, dim=1) - 1.0) ** 2).mean()
    return gp


# ════════════════════════════════════════════════════════════════════════════
# TREINAMENTO — CTGAN
# ════════════════════════════════════════════════════════════════════════════

def run_ctgan(df_train_eff: pd.DataFrame,
              qt: QuantileTransformer,
              transform_info: Dict,
              n_samples: int,
              run_dir: Path,
              epochs: int = 4500,
              logger: logging.Logger = log,
              df_val: Optional[pd.DataFrame] = None,
              es_patience: int = 15,
              es_min_delta: float = 1e-4,
              es_warmup: int = 5,
              es_block: int = 300,
              **kwargs) -> pd.DataFrame:
    """
    CTGAN com early stopping baseado em MMD²_val bootstrap.

    Estratégia de bloco: re-instancia CTGANSynthesizer a cada es_block
    épocas porque a API SDV não expõe estado interno para checkpoint.
    O early stopping salva o melhor synth encontrado.

    Nota sobre SNI [M-8]:
        A API pública do SDV não expõe o loop de treino interno do CTGAN,
        tornando impossível a injeção de ruído epoch-wise. A regularização
        é feita via early stopping (MMD²_val) e o parâmetro `pac`.

    Parâmetros via **kwargs (do grid search):
        batch_size, generator_dim, discriminator_dim,
        generator_lr, discriminator_steps, pac.
    """
    assert SDV_OK, "SDV não instalado — execute: pip install sdv"
    logger.info("=" * 62)
    logger.info("CTGAN | épocas_máx=%d | bloco=%d | patience=%d",
                epochs, es_block, es_patience)

    if df_val is None:
        df_train_eff, df_val = split_train_val(df_train_eff, logger=logger)
        logger.warning("CTGAN: df_val não fornecido — criado internamente.")

    df_num = drop_material(df_train_eff)
    meta = SingleTableMetadata()
    meta.detect_from_dataframe(df_num)

    # Parâmetros de arquitetura via kwargs
    batch_size = int(kwargs.get("batch_size", 32))
    generator_dim = tuple(kwargs.get("generator_dim", (256, 256)))
    discriminator_dim = tuple(kwargs.get("discriminator_dim", (256, 256)))
    generator_lr = float(kwargs.get("generator_lr", 2e-4))
    discriminator_lr = float(kwargs.get("discriminator_lr", 2e-4))
    discriminator_steps = int(kwargs.get("discriminator_steps", 2))
    pac = int(kwargs.get("pac", 1))
    enable_gpu = torch.cuda.is_available()

    # Garante batch_size válido e par
    batch_size = max(2, min(batch_size, len(df_num)))
    if batch_size % 2 != 0:
        batch_size -= 1
    batch_size = max(batch_size, 2)

    logger.info("  Params CTGAN: bs=%d gen=%s disc=%s lr=%.1e steps=%d pac=%d",
                batch_size, generator_dim, discriminator_dim,
                generator_lr, discriminator_steps, pac)

    es = EarlyStopper(patience=es_patience,
                      min_delta=es_min_delta,
                      warmup=es_warmup)
    n_blocos = max(1, epochs // es_block)
    ep_total = 0
    last_synth = None
    t0 = time.time()

    for bloco in range(1, n_blocos + 1):
        ep_bloco = min(es_block, epochs - ep_total)
        if ep_bloco <= 0:
            break
        synth = CTGANSynthesizer(
            meta, epochs=ep_bloco, batch_size=batch_size,
            generator_dim=generator_dim,
            discriminator_dim=discriminator_dim,
            generator_lr=generator_lr,
            discriminator_lr=discriminator_lr,
            discriminator_steps=discriminator_steps,
            pac=pac, verbose=False, enable_gpu=enable_gpu,
        )
        synth.fit(df_num)
        ep_total += ep_bloco
        last_synth = synth

        mmd2 = _eval_mmd_val(df_val, qt,  transform_info, min(len(df_val) * 3, 150),
                     logger, synth=synth)
        logger.info("CTGAN bloco %2d/%d | épocas=%d | MMD²_val=%.6f | %s",
                    bloco, n_blocos, ep_total, mmd2, es.summary())
        if es.step(mmd2, deepcopy(synth)):
            logger.info("CTGAN early stopping no bloco %d (melhor ck%d)",
                        bloco, es.best_check)
            break

    best = es.best_state if es.best_state is not None else last_synth
    logger.info("CTGAN | %.1f s | épocas_totais=%d | best_MMD²_val=%.6f",
                time.time() - t0, ep_total, es.best_score)

    # Persiste modelo
    mdir = run_dir / "modelos"
    mdir.mkdir(parents=True, exist_ok=True)
    best.save(str(mdir / "ctgan.pkl"))
    logger.info("CTGAN salvo: %s", mdir / "ctgan.pkl")

    # Gera amostras sintéticas com BVR [FIX-2]
    df_syn_raw = best.sample(n_samples)
    df_syn_raw = df_syn_raw[[c for c in CONTINUOUS_COLS if c in df_syn_raw.columns]]
    _compute_and_save_bvr(df_syn_raw.values, "CTGAN", run_dir, logger)

    # Aplica não-negatividade
    for col in CONTINUOUS_COLS:
        if col in df_syn_raw.columns:
            df_syn_raw[col] = np.clip(df_syn_raw[col], 0.0, None)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("CTGAN gerou %d amostras sintéticas.", len(df_syn_raw))
    return df_syn_raw[CONTINUOUS_COLS]


# ════════════════════════════════════════════════════════════════════════════
# TREINAMENTO — TVAE
# ════════════════════════════════════════════════════════════════════════════
def run_tvae(df_train_eff: pd.DataFrame,
            qt: QuantileTransformer,
            transform_info: Dict,
            n_samples: int,
            run_dir: Path,
            epochs: int = 5500,
            logger: logging.Logger = log,
            df_val: Optional[pd.DataFrame] = None,
            es_patience: int = 15,
            es_min_delta: float = 1e-4,
            es_warmup: int = 5,
            es_block: int = 300,
            **kwargs) -> pd.DataFrame:
    """
    TVAE com early stopping baseado em MMD²_val bootstrap.

    Nota sobre SNI [M-8]:
        Assim como no CTGAN, o SDV não expõe o loop interno de treino.
        Regularização via l2scale (equivalente funcional ao weight decay)
        e early stopping via MMD²_val.

    Parâmetros via **kwargs (do grid search):
        compress_dims, decompress_dims, embedding_dim, l2scale, batch_size.
    """
    assert SDV_OK, "SDV não instalado — execute: pip install sdv"
    logger.info("=" * 62)
    logger.info("TVAE | épocas_máx=%d | bloco=%d | patience=%d",
                epochs, es_block, es_patience)

    if df_val is None:
        df_train_eff, df_val = split_train_val(df_train_eff, logger=logger)
        logger.warning("TVAE: df_val não fornecido — criado internamente.")

    df_num = drop_material(df_train_eff)
    meta = SingleTableMetadata()
    meta.detect_from_dataframe(df_num)

    compress_dims = tuple(kwargs.get("compress_dims", (64, 32)))
    decompress_dims = tuple(kwargs.get("decompress_dims", (32, 64)))
    embedding_dim = int(kwargs.get("embedding_dim", 32))
    l2scale = float(kwargs.get("l2scale", 1e-3))
    batch_size = int(kwargs.get("batch_size", 32))
    enable_gpu = torch.cuda.is_available()

    logger.info("  Params TVAE: compress=%s decompress=%s emb=%d "
                "l2=%.1e bs=%d",
                compress_dims, decompress_dims, embedding_dim,
                l2scale, batch_size)

    es = EarlyStopper(patience=es_patience,
                      min_delta=es_min_delta,
                      warmup=es_warmup)
    n_blocos = max(1, epochs // es_block)
    ep_total = 0
    last_synth = None
    t0 = time.time()

    for bloco in range(1, n_blocos + 1):
        ep_bloco = min(es_block, epochs - ep_total)
        if ep_bloco <= 0:
            break
        synth = TVAESynthesizer(
            meta, epochs=ep_bloco, batch_size=batch_size,
            compress_dims=compress_dims,
            decompress_dims=decompress_dims,
            embedding_dim=embedding_dim,
            l2scale=l2scale,
            verbose=False, enable_gpu=enable_gpu,
        )
        synth.fit(df_num)
        ep_total += ep_bloco
        last_synth = synth

        mmd2 = _eval_mmd_val(df_val, qt, transform_info, min(len(df_val) * 3, 150), logger, synth=synth)
        logger.info("TVAE  bloco %2d/%d | épocas=%d | MMD²_val=%.6f | %s",
                    bloco, n_blocos, ep_total, mmd2, es.summary())
        if es.step(mmd2, deepcopy(synth)):
            logger.info("TVAE early stopping no bloco %d (melhor ck%d)",
                        bloco, es.best_check)
            break

    best = es.best_state if es.best_state is not None else last_synth
    logger.info("TVAE | %.1f s | épocas_totais=%d | best_MMD²_val=%.6f",
                time.time() - t0, ep_total, es.best_score)

    # Plot de loss (se disponível via SDV)
    try:
        lv = best.get_loss_values()
        if lv is not None and len(lv) > 0:
            _plot_tvae_loss(lv, embedding_dim, run_dir, logger)
    except Exception as exc:
        logger.debug("Loss TVAE não disponível: %s", exc)

    # Persiste modelo
    mdir = run_dir / "modelos"
    mdir.mkdir(parents=True, exist_ok=True)
    best.save(str(mdir / "tvae.pkl"))
    logger.info("TVAE salvo: %s", mdir / "tvae.pkl")

    # Gera amostras sintéticas com BVR [FIX-2]
    df_syn_raw = best.sample(n_samples)
    df_syn_raw = df_syn_raw[[c for c in CONTINUOUS_COLS if c in df_syn_raw.columns]]
    _compute_and_save_bvr(df_syn_raw.values, "TVAE", run_dir, logger)

    for col in CONTINUOUS_COLS:
        if col in df_syn_raw.columns:
            df_syn_raw[col] = np.clip(df_syn_raw[col], 0.0, None)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("TVAE gerou %d amostras sintéticas.", len(df_syn_raw))
    return df_syn_raw[CONTINUOUS_COLS]


# ════════════════════════════════════════════════════════════════════════════
# TREINAMENTO — WGAN-GP  [M-8 SNI + early stopping]
# ════════════════════════════════════════════════════════════════════════════

def run_wgan_gp(df_train_eff: pd.DataFrame,
                qt: QuantileTransformer,
                transform_info: Dict,
                n_samples: int,
                run_dir: Path,
                epochs: int = 3000,
                latent_dim: int = 64,
                hidden: int = 256,
                lambda_gp: float = 20.0,
                n_critic: int = 5,
                lr: float = 2e-4,
                batch_size: int = 16,
                log_interval: int = 200,
                sni_phi: float = 0.80,
                sni_sigma: float = 0.05,
                df_val: Optional[pd.DataFrame] = None,
                es_patience: int = 20,
                es_min_delta: float = 1e-4,
                es_warmup: int = 5,
                es_check_interval: int = 100,
                logger: logging.Logger = log) -> pd.DataFrame:
    """
    WGAN-GP com Scheduled Noise Injection (SNI) [M-8] e early stopping
    via MMD²_val bootstrap [M-12].

    SNI [M-8] — Seção 3.5:
        Fase 1 (épocas 1..φ·E): treina com batch limpo.
        Fase 2 (épocas φ·E+1..E): injeta η ~ N(0, σ_η) em cada batch.

    MMD²_val [M-12]:
        Verificado a cada es_check_interval épocas.
        Usa bootstrap B=10 para estabilidade com N_val pequeno.
        O melhor state_dict do Generator é restaurado ao final.

    Parâmetros
    ----------
    sni_phi, sni_sigma : controlados EXCLUSIVAMENTE pelo CLI — nunca
        sobrescritos por **kwargs de grid search [FIX-1].
    es_patience : aumentado para 20 (vs 10 na v5.0) pois com
        es_check_interval=100 e 3000 épocas há apenas 30 checkpoints —
        patience=10 interrompia muito cedo.
    """
    logger.info("=" * 62)
    logger.info("WGAN-GP | épocas=%d | SNI φ=%.0f%% σ_η=%.4f | "
                "ES interval=%d patience=%d",
                epochs, sni_phi * 100, sni_sigma,
                es_check_interval, es_patience)
    logger.info("  Params: latent=%d hidden=%d λ_gp=%.1f n_critic=%d "
                "lr=%.1e bs=%d",
                latent_dim, hidden, lambda_gp, n_critic, lr, batch_size)

    if df_val is None:
        df_train_eff, df_val = split_train_val(df_train_eff, logger=logger)
        logger.warning("WGAN-GP: df_val não fornecido — criado internamente.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("  Dispositivo: %s", device)

    #X_norm = transform(df_train_eff, qt)
    X_norm = transform(df_train_eff, qt, transform_info)
    data_dim = X_norm.shape[1]
    logger.info("  X_norm | shape=%s | min=%.3f max=%.3f µ=%.3f σ=%.3f",
                X_norm.shape, X_norm.min(), X_norm.max(),
                X_norm.mean(), X_norm.std())

    # Garante batch_size válido
    bs = max(2, min(batch_size, len(df_train_eff)))
    if bs % 2 != 0:
        bs -= 1
    bs = max(bs, 2)

    loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_norm)),
        batch_size=bs, shuffle=True, drop_last=False,
        pin_memory=(device.type == "cuda"),
    )
    logger.debug("DataLoader: bs=%d | n_batches=%d", bs, len(loader))

    G = WGenerator(latent_dim, data_dim, hidden).to(device)
    C = WCritic(data_dim, hidden).to(device)
    optG = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.9))
    optC = torch.optim.Adam(C.parameters(), lr=lr, betas=(0.5, 0.9))

    # ReduceLROnPlateau com fator conservador para não matar o aprendizado
    schedulerG = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optG, mode="min", factor=0.7, patience=500, min_lr=1e-7)
    schedulerC = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optC, mode="min", factor=0.7, patience=500, min_lr=1e-7)

    hist: Dict[str, List] = {
        "epoch": [],
        "w_dist": [],
        "gp": [],
        "loss_G": [],
        "loss_C": [],
        "mmd_val": [],
        "mmd_val_epoch": [],
        "sni_active": [],
    }

    es = EarlyStopper(patience=es_patience,
                      min_delta=es_min_delta,
                      warmup=es_warmup)
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        eW, eGP, eG, eC = [], [], [], []

        for (xb,) in loader:
            xb_np = xb.numpy()

            # [M-8] SNI: aplica ruído na fase de generalização
            xb_np = apply_sni(xb_np, epoch, epochs,
                              phi=sni_phi, sigma_eta=sni_sigma,
                              logger=logger)
            xb = torch.FloatTensor(xb_np).to(device)
            n = xb.size(0)

            # Treina Crítico n_critic vezes por iteração de Generator
            for _ in range(n_critic):
                z = torch.randn(n, latent_dim, device=device)
                fake = G(z).detach()
                gp = gradient_penalty(C, xb, fake, device, lambda_gp)
                dr = C(xb).mean()
                df_ = C(fake).mean()
                lC = df_ - dr + gp
                optC.zero_grad()
                lC.backward()
                torch.nn.utils.clip_grad_norm_(C.parameters(), max_norm=1.0)
                optC.step()
                eW.append((dr - df_).item())
                eGP.append(gp.item())
                eC.append(lC.item())

            # Treina Generator
            z = torch.randn(n, latent_dim, device=device)
            fake = G(z)
            lG = -C(fake).mean()
            optG.zero_grad()
            lG.backward()
            torch.nn.utils.clip_grad_norm_(G.parameters(), max_norm=1.0)
            optG.step()
            eG.append(lG.item())

        mean_w = float(np.mean(eW))
        mean_gp = float(np.mean(eGP))
        mean_lG = float(np.mean(eG))
        mean_lC = float(np.mean(eC))
        sni_on = epoch > int(sni_phi * epochs)

        hist["epoch"].append(epoch)
        hist["w_dist"].append(mean_w)
        hist["gp"].append(mean_gp)
        hist["loss_G"].append(mean_lG)
        hist["loss_C"].append(mean_lC)
        hist["sni_active"].append(int(sni_on))

        schedulerG.step(mean_lG)
        schedulerC.step(mean_lC)

        if epoch % log_interval == 0:
            # GP ideal ≈ lambda_gp (norma do gradiente ≈ 1)
            gp_ok = "✓" if (0.8 * lambda_gp < mean_gp < 1.2 * lambda_gp) else "⚠"
            logger.info("Epoch %4d/%d | W=%+.4f | GP=%.2f%s | "
                        "lG=%+.4f | SNI=%s | lr=%.2e",
                        epoch, epochs, mean_w, mean_gp, gp_ok,
                        mean_lG, "ON" if sni_on else "off",
                        optG.param_groups[0]["lr"])

        # Early stopping via MMD²_val bootstrap
        if epoch % es_check_interval == 0:
            mmd2_val = _eval_mmd_val(
                df_val, qt, transform_info, min(len(df_val) * 3, 150), logger,
                G=G, latent_dim=latent_dim, device=device,
            )
            hist["mmd_val"].append(mmd2_val)
            hist["mmd_val_epoch"].append(epoch)
            logger.info("Epoch %4d | MMD²_val=%.6f | %s",
                        epoch, mmd2_val, es.summary())
            if es.step(mmd2_val, deepcopy(G.state_dict())):
                logger.info("WGAN-GP early stopping na época %d.", epoch)
                break

    elapsed = time.time() - t0
    logger.info("WGAN-GP | %.1f s | épocas=%d | best_MMD²_val=%.6f (ck%d)",
                elapsed, len(hist["epoch"]), es.best_score, es.best_check)

    if es.best_state is not None:
        G.load_state_dict(es.best_state)
        logger.info("Melhor Generator restaurado do check %d.", es.best_check)

    # Persiste modelo e QT
    mdir = run_dir / "modelos"
    mdir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": G.state_dict(),
        "latent_dim": latent_dim,
        "hidden": hidden,
        "data_dim": data_dim,
        "cols": CONTINUOUS_COLS,
        "best_mmd2_val": es.best_score,
        "best_check": es.best_check,
        "sni_phi": sni_phi,
        "sni_sigma": sni_sigma,
        "epochs_trained": len(hist["epoch"]),
    }, mdir / "wgan_gp_generator_best.pt")
    joblib.dump(qt, mdir / "wgan_gp_qt.pkl")
    logger.info("WGAN-GP salvo: %s", mdir)

    _plot_wgan_loss(hist, run_dir / "wgan_gp_loss.png", logger)

    # Geração de amostras com BVR pré-clipping [FIX-2]
    G.eval()
    with torch.no_grad():
        z = torch.randn(n_samples, latent_dim, device=device)
        fake_raw = G(z).cpu().numpy()

    # BVR no espaço original (após inverse_transform, antes do clip)
    arr_original = qt.inverse_transform(fake_raw)
    _compute_and_save_bvr(arr_original, "WGAN-GP", run_dir, logger)

    #df_syn = inverse_and_clip(fake_raw, qt)
    df_syn = inverse_and_clip(fake_raw, qt, transform_info)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("WGAN-GP gerou %d amostras sintéticas.", len(df_syn))
    return df_syn


# ════════════════════════════════════════════════════════════════════════════
# AVALIAÇÃO MULTIDIMENSIONAL  [M-3..M-11]
# ════════════════════════════════════════════════════════════════════════════

def evaluate(df_train_eff: pd.DataFrame,
             df_test: pd.DataFrame,
             df_syn: pd.DataFrame,
             model_name: str,
             run_dir: Path,
             fr: float = FR_DEFAULT,
             logger: logging.Logger = log) -> dict:
    """
    Avaliação multidimensional — Seção 3.4 do artigo.

    Dimensões avaliadas
    -------------------
    A. Fidelidade marginal   : KS, W1, Δμ%, Δσ%
    B. Estrutura multivariada: MMD², Frobenius(ΔCorr), R²(Corr)
    C. Fidelidade física     : BVR, PCE/nPCE/GPCI/PCS, ρ(I_γ, Ra_eq)
    D. Eficácia ML (TSTR)    : GBM → I_γ; RMSE e R²
    E. Separabilidade        : Discriminator AUC com correção de inversão

    [FIX-16] Adiciona:
        - Diagnóstico de inversão de labels no discriminador
        - Log detalhado de nPCE_IG para investigação
        - Bootstrap opcional para métricas instáveis
        - Validação de consistência das correlações
    """
    logger.info("─" * 64)
    logger.info("AVALIAÇÃO — %-10s | test=%d | syn=%d",
                model_name, len(df_test), len(df_syn))

    cols = [c for c in CONTINUOUS_COLS
            if c in df_test.columns and c in df_syn.columns]
    res: dict = {"model": model_name}

    # ═══════════════════════════════════════════════════════════════════
    # A. Fidelidade marginal
    # ═══════════════════════════════════════════════════════════════════
    logger.info("[A] Fidelidade marginal:")
    ks_r, w1_r, mu_r, sd_r = {}, {}, {}, {}

    for col in cols:
        r = drop_material(df_test)[col].dropna().values.astype(float)
        s = df_syn[col].dropna().values.astype(float)

        D, p = ks_2samp(r, s)
        w1 = wasserstein_distance(r, s)
        dmu = abs(r.mean() - s.mean()) / (abs(r.mean()) + 1e-9) * 100
        dsd = abs(r.std() - s.std()) / (abs(r.std()) + 1e-9) * 100
        ok = "PASS" if p > 0.05 else "FAIL"

        logger.info("  %-8s KS=%.4f(p=%.3f)[%s] W1=%8.2f Δµ=%5.1f%% Δσ=%5.1f%%",
                    col, D, p, ok, w1, dmu, dsd)

        ks_r[col] = {"D": round(D, 4), "p": round(p, 4)}
        w1_r[col] = round(w1, 4)
        mu_r[col] = round(dmu, 2)
        sd_r[col] = round(dsd, 2)

    ks_pass = sum(v["p"] > 0.05 for v in ks_r.values()) / len(ks_r) * 100
    res.update({
        "ks": ks_r, "w1": w1_r, "mean_err": mu_r, "std_err": sd_r,
        "ks_mean": round(float(np.mean([v["D"] for v in ks_r.values()])), 4),
        "w1_mean": round(float(np.mean(list(w1_r.values()))), 4),
        "ks_pass_pct": round(ks_pass, 1),
    })

    # ═══════════════════════════════════════════════════════════════════
    # B. Estrutura multivariada
    # ═══════════════════════════════════════════════════════════════════
    logger.info("[B] Estrutura multivariada:")
    nm = min(300, len(df_test), len(df_syn))
    X_r = drop_material(df_test)[cols].values[:nm].astype(float)
    X_s = df_syn[cols].values[:nm].astype(float)

    mmd_sanity_check(X_r, logger)
    mmd2 = mmd_rbf_bootstrap(X_r, X_s, n_boot=10, subsample=min(nm, 100),
                             logger=logger)

    Cr = drop_material(df_test)[cols].corr().values
    Cs = df_syn[cols].corr().values
    frob = float(np.linalg.norm(Cr - Cs, "fro"))
    r2c = float(np.corrcoef(Cr.flatten(), Cs.flatten())[0, 1] ** 2)

    logger.info("  MMD²=%.6f | Frob(ΔCorr)=%.4f | R²(Corr)=%.4f",
                mmd2, frob, r2c)
    res.update({"mmd": round(mmd2, 6),
                "frob_corr": round(frob, 4),
                "r2_corr": round(r2c, 4)})

    # ═══════════════════════════════════════════════════════════════════
    # C. Fidelidade física
    # ═══════════════════════════════════════════════════════════════════
    logger.info("[C] Fidelidade física:")

    # C.1 BVR pré-clipping
    fname = f"bvr_{model_name.lower().replace('-', '_')}.json"
    bvr_path = run_dir / fname
    if bvr_path.exists():
        with open(bvr_path) as f:
            bvr_data = json.load(f)
            bvr_pre = bvr_data if isinstance(bvr_data, dict) else bvr_data.get("bvr", {})
        res["bvr_pre_clipping"] = bvr_pre
        flagged = [c for c, v in bvr_pre.items() if v > BVR_THRESHOLD]
        if flagged:
            logger.warning("[M-3] BVR > %.0f%% em: %s",
                           BVR_THRESHOLD * 100, flagged)
        else:
            logger.info("[M-3] BVR pré-clipping: todas < %.0f%% — OK",
                        BVR_THRESHOLD * 100)
    else:
        logger.warning("[M-3] Arquivo BVR não encontrado: %s", bvr_path)

    # C.2 PCE / nPCE / GPCI / PCS [M-4][M-5][M-6]
    pce_res = compute_pce(df_syn, df_train_eff, fr=fr, logger=logger)
    res.update(pce_res)

    # [FIX-17] Diagnóstico específico para nPCE_IG (problema persistente)
    npce_ig = pce_res.get("nPCE_IG", float("nan"))
    if not np.isnan(npce_ig) and npce_ig > 0.50:
        # Chama diagnóstico aprofundado
        diagnosis = diagnose_npce_ig(df_syn, drop_material(df_test), df_train_eff, logger)
        res["npce_ig_diagnosis"] = diagnosis

        # Log adicional: comparação das médias das atividades primárias
        if "232Th" in cols and "40K" in cols:
            mean_th_real = drop_material(df_test)["232Th"].mean()
            mean_th_syn = df_syn["232Th"].mean()
            mean_k_real = drop_material(df_test)["40K"].mean()
            mean_k_syn = df_syn["40K"].mean()
            logger.info(
                f"  Diagnóstico rápido: μ(²³²Th) real={mean_th_real:.2f} sint={mean_th_syn:.2f} | "
                f"μ(⁴⁰K) real={mean_k_real:.2f} sint={mean_k_syn:.2f}"
            )

    # C.3 Razão Ra/Th (indicador geoquímico)
    if "226Ra" in cols and "232Th" in cols:
        rr = (drop_material(df_test)["226Ra"].mean() /
              (drop_material(df_test)["232Th"].mean() + 1e-9))
        rs = df_syn["226Ra"].mean() / (df_syn["232Th"].mean() + 1e-9)
        dp = abs(rr - rs) / (abs(rr) + 1e-9) * 100
        logger.info("  Ra/Th | real=%.4f | sint=%.4f | Δ=%.1f%%", rr, rs, dp)
        res["ratio_RaTh_delta_pct"] = round(dp, 2)

    # C.4 Correlação I_γ × Ra_eq por classe [M-7]
    corr_res = compute_correlation_by_class(df_syn, df_test, logger)
    res.update(corr_res)

    # ═══════════════════════════════════════════════════════════════════
    # D. ML-Efficacy — TSTR [M-11]
    # ═══════════════════════════════════════════════════════════════════
    logger.info("[D] ML-Efficacy (TSTR, target=I_γ):")
    target = "IG"
    feats = [c for c in cols if c != target]

    if target in df_syn.columns and target in drop_material(df_test).columns:
        gbm = GradientBoostingRegressor(
            n_estimators=200, max_depth=4,
            learning_rate=0.05, subsample=0.8,
            random_state=SEED,
        )

        # TSTR: treina no sintético, avalia no holdout real
        gbm.fit(df_syn[feats], df_syn[target])
        yp_tstr = gbm.predict(drop_material(df_test)[feats])
        r2_tstr = float(r2_score(drop_material(df_test)[target], yp_tstr))
        rmse_tstr = float(mean_squared_error(drop_material(df_test)[target],
                                             yp_tstr) ** 0.5)

        # TRTS: treina no real, avalia no sintético (baseline)
        gbm.fit(drop_material(df_train_eff)[feats],
                drop_material(df_train_eff)[target])
        yp_trts = gbm.predict(df_syn[feats])
        r2_trts = float(r2_score(df_syn[target], yp_trts))

        # Threshold adaptativo baseado na escala do target
        target_std = drop_material(df_test)[target].std()
        relative_rmse = rmse_tstr / (target_std + 1e-9)

        if relative_rmse < 0.15:
            status = "OK — boa fidelidade"
        elif relative_rmse < 0.30:
            status = "AVISO — ruído físico moderado"
        else:
            status = "ALERTA — ruído físico severo"

        logger.info("  TSTR R²=%.4f | RMSE=%.6f (rel=%.2fσ) [%s] | TRTS R²=%.4f",
                    r2_tstr, rmse_tstr, relative_rmse, status, r2_trts)

        res.update({"tstr_r2": round(r2_tstr, 4),
                    "tstr_rmse": round(rmse_tstr, 6),
                    "tstr_rmse_rel": round(relative_rmse, 3),
                    "trts_r2": round(r2_trts, 4)})

    # ═══════════════════════════════════════════════════════════════════
    # E. Separabilidade (Discriminador) com correção de inversão
    # ═══════════════════════════════════════════════════════════════════
    logger.info("[E] Separabilidade (Discriminador):")

    # Usa a nova função com correção automática
    auc_result = compute_discriminator_auc(
        drop_material(df_test)[cols],
        df_syn[cols],
        cols=cols,
        logger=logger,
        auto_correct=True
    )

    res["discriminator_auc_raw"] = auc_result["auc_raw"]
    res["discriminator_auc"] = auc_result["auc_corrected"]
    res["discriminator_inverted"] = auc_result["inverted"]
    res["discriminator_auc_ci_low"] = auc_result["ci_low"]
    res["discriminator_auc_ci_high"] = auc_result["ci_high"]

    return res



# ════════════════════════════════════════════════════════════════════════════
# CONDITIONING PREMIUM  [M-9]
# ════════════════════════════════════════════════════════════════════════════

def compute_conditioning_premium(pcs_group_a: float,
                                 pcs_group_b: float,
                                 logger: logging.Logger = log) -> float:
    """
    [M-9] CP = (PCS_B − PCS_A) / PCS_A   (Seção 3.6)

    Mede o ganho marginal de fidelidade física ao usar modelos
    condicionais (Grupo B) vs. não-condicionais (Grupo A):
      CP > 0 → condicionamento melhora a fidelidade física.
      CP < 0 → conditioning penalty (labels insuficientes para C=7 classes).
      CP ≈ 0 → condicionamento sem efeito prático.
    """
    if abs(pcs_group_a) < 1e-9:
        logger.warning("[M-9] PCS_A ≈ 0 — CP indefinido.")
        return float("nan")
    cp = (pcs_group_b - pcs_group_a) / pcs_group_a
    logger.info("[M-9] CP | PCS_A=%.4f | PCS_B=%.4f | CP=%.4f",
                pcs_group_a, pcs_group_b, cp)
    if cp > 0:
        logger.info("  → CP > 0: condicionamento melhora fidelidade física.")
    else:
        logger.warning("  → CP < 0: conditioning penalty detectado.")
    return round(cp, 4)


# ════════════════════════════════════════════════════════════════════════════
# VISUALIZAÇÕES
# ════════════════════════════════════════════════════════════════════════════

def _save_fig(fig: plt.Figure, path: Path, logger: logging.Logger = log) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Plot salvo: %s", path)


def _plot_tvae_loss(loss_df: pd.DataFrame,
                    emb_dim: int,
                    run_dir: Path,
                    logger: logging.Logger = log) -> None:
    """Plota curva de loss do TVAE com suavização por média móvel."""
    num_cols = loss_df.select_dtypes(include=[np.number]).columns
    if len(num_cols) == 0:
        return
    col = num_cols[0]
    window = max(5, len(loss_df) // 20)
    smooth = loss_df[col].rolling(window=window, min_periods=1).mean()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(loss_df[col].values, color="#2176ae", lw=1.2, alpha=0.9)
    axes[0].set(title=f"TVAE Loss (emb_dim={emb_dim})", xlabel="Época",
                ylabel="ELBO Loss")
    axes[1].plot(loss_df[col].values, color="#aaa", lw=0.8, alpha=0.5,
                 label="original")
    axes[1].plot(smooth.values, color="#e05c5c", lw=2.0,
                 label=f"média móvel (w={window})")
    axes[1].set(title="Tendência suavizada", xlabel="Época")
    axes[1].legend(fontsize=9)
    for ax in axes:
        ax.grid(lw=0.3, alpha=0.4)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"TVAE — Training Loss | emb_dim={emb_dim}", fontsize=11)
    fig.tight_layout()
    _save_fig(fig, run_dir / f"tvae_loss_emb{emb_dim}.png", logger)


def _plot_wgan_loss(hist: Dict[str, List],
                    path: Path,
                    logger: logging.Logger = log) -> None:
    """Plot das curvas de treino do WGAN-GP: W_dist, GP, Losses, MMD²_val."""
    if len(hist.get("epoch", [])) < 2:
        logger.warning("WGAN-GP: dados insuficientes para plot de loss.")
        return

    has_mmd = len(hist.get("mmd_val", [])) > 0
    n_cols = 4 if has_mmd else 3
    fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 4))
    ep = hist["epoch"]

    # Marca a região de SNI com fundo colorido
    phi_ep = int(0.80 * max(ep))
    for ax in axes:
        ax.axvspan(phi_ep, max(ep), alpha=0.08, color="#e07c2a",
                   label="SNI ativo")

    axes[0].plot(ep, hist["w_dist"], color="#2176ae", lw=1.3)
    axes[0].axhline(0, color="gray", lw=0.8, ls="--", alpha=0.6)
    axes[0].set(title="Distância de Wasserstein", xlabel="Época",
                ylabel="W_dist")

    axes[1].plot(ep, hist["gp"], color="#e05c5c", lw=1.3)
    axes[1].set(title="Gradient Penalty", xlabel="Época", ylabel="GP")

    axes[2].plot(ep, hist["loss_G"], label="Generator", color="#3a9e6a", lw=1.3)
    axes[2].plot(ep, hist["loss_C"], label="Crítico", color="#e07c2a", lw=1.3)
    axes[2].set(title="Losses G e C", xlabel="Época")
    axes[2].legend(fontsize=9)

    if has_mmd:
        axes[3].plot(hist["mmd_val_epoch"], hist["mmd_val"],
                     color="#8b5cf6", lw=1.5, marker="o", ms=4, zorder=3)
        best_idx = int(np.argmin(hist["mmd_val"]))
        axes[3].axvline(hist["mmd_val_epoch"][best_idx],
                        color="crimson", lw=1.5, ls="--", alpha=0.9,
                        label=f"melhor ep.{hist['mmd_val_epoch'][best_idx]}")
        axes[3].set(title="MMD²_val (bootstrap) — Early Stopping",
                    xlabel="Época", ylabel="MMD²")
        axes[3].legend(fontsize=8)

    for ax in axes:
        ax.grid(lw=0.3, alpha=0.4)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("WGAN-GP — Curvas de Treinamento | Grupo A", fontsize=11)
    fig.tight_layout()
    _save_fig(fig, path, logger)


def _plot_physical_fidelity(pce_results: Dict[str, dict],
                            run_dir: Path,
                            logger: logging.Logger = log) -> None:
    """
    Gráficos de fidelidade física [M-4][M-6]:
      (1) Barras de nPCE por índice e por modelo.
      (2) Barras de PCS e GPCI por modelo.
    """
    indices = PHYSICAL_INDICES
    models = list(pce_results.keys())
    if not models:
        return

    # Gráfico 1: nPCE por índice
    n_idx = len(indices)
    x = np.arange(n_idx)
    w = 0.75 / max(len(models), 1)
    fig, ax = plt.subplots(figsize=(12, 5))
    for i, (mname, res) in enumerate(pce_results.items()):
        vals = [res.get(f"nPCE_{k}", 0.0) for k in indices]
        offset = (i - len(models) / 2 + 0.5) * w
        ax.bar(x + offset, vals, w,
               label=mname, color=PAL_MODELS[i % len(PAL_MODELS)],
               alpha=0.82, edgecolor="white")
    ax.axhline(0.10, color="darkorange", lw=1.5, ls="--", alpha=0.9,
               label="nPCE = 10% (AVISO)")
    ax.axhline(0.20, color="crimson", lw=1.5, ls="--", alpha=0.9,
               label="nPCE = 20% (ALTO)")
    ax.set_xticks(x)
    ax.set_xticklabels(indices, rotation=20, ha="right", fontsize=10)
    ax.set_ylabel("nPCE (normalizado pela média do treino)", fontsize=10)
    ax.set_title("Grupo A — Normalized Physical Consistency Error", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(axis="y", lw=0.3, alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _save_fig(fig, run_dir / "physical_fidelity_nPCE.png", logger)

    # Gráfico 2: PCS e GPCI
    pcs_vals = [pce_results[m].get("PCS", 0.0) for m in models]
    gpci_vals = [pce_results[m].get("GPCI", 0.0) for m in models]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for i, (m, v) in enumerate(zip(models, pcs_vals)):
        axes[0].bar(i, v, color=PAL_MODELS[i % len(PAL_MODELS)], alpha=0.82)
    axes[0].set_xticks(range(len(models)))
    axes[0].set_xticklabels(models, rotation=20, ha="right")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("PCS")
    axes[0].set_title("Physical Consistency Score [0, 1]")
    axes[0].axhline(1.0, color="green", lw=1, ls="--", alpha=0.7)
    axes[0].grid(axis="y", lw=0.3, alpha=0.4)
    axes[0].spines[["top", "right"]].set_visible(False)

    for i, (m, v) in enumerate(zip(models, gpci_vals)):
        axes[1].bar(i, v, color=PAL_MODELS[i % len(PAL_MODELS)], alpha=0.82)
    axes[1].set_xticks(range(len(models)))
    axes[1].set_xticklabels(models, rotation=20, ha="right")
    axes[1].set_ylabel("GPCI")
    axes[1].set_title("Global Physical Consistency Index (menor = melhor)")
    axes[1].grid(axis="y", lw=0.3, alpha=0.4)
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.suptitle("Grupo A — GPCI e PCS por Modelo", fontsize=11)
    fig.tight_layout()
    _save_fig(fig, run_dir / "physical_fidelity_GPCI_PCS.png", logger)


def plot_all(df_test: pd.DataFrame,
             synth_dict: Dict[str, pd.DataFrame],
             run_dir: Path,
             all_results: Optional[List[dict]] = None,
             logger: logging.Logger = log) -> None:
    """Gera o conjunto completo de visualizações comparativas."""
    logger.info("Gerando visualizações em: %s", run_dir)
    df_test_num = drop_material(df_test)
    cols = [c for c in CONTINUOUS_COLS if c in df_test_num.columns]
    todos = {"Real": df_test_num, **synth_dict}
    nomes = list(todos.keys())
    cores = dict(zip(nomes, [PAL_REAL] + PAL_MODELS))

    # Violin plots
    key_cols = [c for c in ["226Ra", "232Th", "40K", "Raeq", "IG", "IA", "IB"]
                if c in df_test_num.columns]
    fig, axes = plt.subplots(1, len(key_cols),
                             figsize=(2.8 * len(key_cols), 5),
                             constrained_layout=True)
    if len(key_cols) == 1:
        axes = [axes]
    for ax, col in zip(axes, key_cols):
        data = [todos[n][col].dropna().values.astype(float)
                for n in nomes if col in todos[n].columns]
        parts = ax.violinplot(data, positions=range(len(nomes)),
                              showmedians=True, showextrema=True)
        for pc, nm in zip(parts["bodies"], nomes):
            pc.set_facecolor(cores[nm])
            pc.set_alpha(0.70)
        ax.set_xticks(range(len(nomes)))
        ax.set_xticklabels(nomes, rotation=35, ha="right", fontsize=8)
        ax.set_title(COL_LABELS.get(col, col), fontsize=8)
        ax.grid(axis="y", lw=0.3, alpha=0.4)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Group A — Violin Plots: Real vs. Synthetic", fontsize=11)
    _save_fig(fig, run_dir / "violins.png", logger)

    # Heatmaps de correlação + diferença
    n_models = len(synth_dict)
    if n_models > 0:
        fig, axes = plt.subplots(2, n_models, figsize=(4.8 * n_models, 9),
                                 constrained_layout=True)
        if n_models == 1:
            axes = axes.reshape(2, 1)
        Cr = df_test_num[cols].corr().values
        for j, (nome, df_s) in enumerate(synth_dict.items()):
            c_s = [c for c in cols if c in df_s.columns]
            Cs = df_s[c_s].corr().values
            sns.heatmap(pd.DataFrame(Cs, index=c_s, columns=c_s),
                        ax=axes[0, j], annot=True, fmt=".2f",
                        cmap="coolwarm", vmin=-1, vmax=1,
                        linewidths=0.4, annot_kws={"size": 6},
                        square=True, cbar=False)
            axes[0, j].set_title(nome, fontsize=10)
            axes[0, j].tick_params(labelsize=6)
            sns.heatmap(pd.DataFrame(Cs - Cr, index=c_s, columns=c_s),
                        ax=axes[1, j], annot=True, fmt="+.2f",
                        cmap="RdBu_r", vmin=-0.5, vmax=0.5,
                        linewidths=0.4, annot_kws={"size": 6},
                        square=True, cbar=(j == n_models - 1))
            axes[1, j].set_title(f"Δ({nome} − Real)", fontsize=9)
            axes[1, j].tick_params(labelsize=6)
        fig.suptitle("Group A — Correlation Matrices and Difference", fontsize=12)
        _save_fig(fig, run_dir / "corr_heatmaps.png", logger)

    # PCA 2D
    pca = PCA(n_components=2, random_state=SEED)
    Zr = pca.fit_transform(df_test_num[cols].values.astype(float))
    ev = pca.explained_variance_ratio_
    ml = list(synth_dict.keys())
    fig, axes = plt.subplots(1, len(ml), figsize=(4.8 * len(ml), 4.5),
                             constrained_layout=True)
    if len(ml) == 1:
        axes = [axes]
    for j, (nome, df_s) in enumerate(synth_dict.items()):
        cor = PAL_MODELS[j % len(PAL_MODELS)]
        c_s = [c for c in cols if c in df_s.columns]
        Zs = pca.transform(df_s[c_s].values.astype(float))
        ax = axes[j]
        ax.scatter(Zr[:, 0], Zr[:, 1], c=PAL_REAL, s=28, alpha=0.65,
                   label="Real", edgecolors="white", lw=0.3, zorder=2)
        ax.scatter(Zs[:, 0], Zs[:, 1], c=cor, s=28, alpha=0.60,
                   label=nome, edgecolors="white", lw=0.3, zorder=1)
        ax.set(xlabel=f"PC1 ({ev[0] * 100:.1f}%)",
               ylabel=f"PC2 ({ev[1] * 100:.1f}%)",
               title=f"PCA — {nome}")
        ax.legend(fontsize=8)
        ax.grid(lw=0.3, alpha=0.4)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Group A — PCA 2D: Real vs. Synthetic", fontsize=12)
    _save_fig(fig, run_dir / "pca.png", logger)

    # Scatter físico: ²²⁶Ra vs ²³²Th e I_γ vs Ra_eq
    for cx, cy in [("226Ra", "232Th"), ("IG", "Raeq")]:
        if cx not in df_test_num.columns or cy not in df_test_num.columns:
            continue
        fig, axes = plt.subplots(1, len(ml) + 1,
                                 figsize=(4.5 * (len(ml) + 1), 4.2),
                                 constrained_layout=True)
        axes[0].scatter(df_test_num[cx], df_test_num[cy],
                        c=PAL_REAL, s=35, alpha=0.75,
                        edgecolors="white", lw=0.3)
        axes[0].set(xlabel=COL_LABELS.get(cx, cx),
                    ylabel=COL_LABELS.get(cy, cy), title="Real")
        axes[0].grid(lw=0.3, alpha=0.4)
        axes[0].spines[["top", "right"]].set_visible(False)
        for k, (nome, df_s) in enumerate(synth_dict.items()):
            cor = PAL_MODELS[k % len(PAL_MODELS)]
            ax = axes[k + 1]
            if cx in df_s.columns and cy in df_s.columns:
                ax.scatter(df_test_num[cx], df_test_num[cy],
                           c=PAL_REAL, s=22, alpha=0.35,
                           edgecolors="white", lw=0.2, label="Real", zorder=1)
                ax.scatter(df_s[cx], df_s[cy],
                           c=cor, s=28, alpha=0.65,
                           edgecolors="white", lw=0.3, label=nome, zorder=2)
            ax.set(xlabel=COL_LABELS.get(cx, cx),
                   ylabel=COL_LABELS.get(cy, cy), title=nome)
            ax.legend(fontsize=8)
            ax.grid(lw=0.3, alpha=0.4)
            ax.spines[["top", "right"]].set_visible(False)
        fig.suptitle(f"Group A — {cx} × {cy}", fontsize=11)
        safe = f"scatter_{cx.replace('226', 'Ra').replace('232', 'Th')}_{cy}.png"
        _save_fig(fig, run_dir / safe, logger)

    # Box plots com limites UNSCEAR/CNEN
    idx_cols = [c for c in ["Raeq", "IG", "IA", "IB"]
                if c in df_test_num.columns]
    if idx_cols:
        fig, axes = plt.subplots(1, len(idx_cols),
                                 figsize=(4.5 * len(idx_cols), 5),
                                 constrained_layout=True)
        if len(idx_cols) == 1:
            axes = [axes]
        for ax, col in zip(axes, idx_cols):
            dl, tl = [], []
            for nm in todos:
                if col in todos[nm].columns:
                    dl.append(todos[nm][col].dropna().values.astype(float))
                    tl.append(nm)
            bp = ax.boxplot(dl, patch_artist=True, widths=0.55,
                            medianprops={"color": "#222", "lw": 1.5})
            for patch, nm in zip(bp["boxes"], tl):
                patch.set_facecolor(cores.get(nm, PAL_REAL))
                patch.set_alpha(0.72)
            lim = UNSCEAR_LIMITS.get(col)
            if lim:
                ax.axhline(lim, color="crimson", lw=1.5, ls="--",
                           label=f"UNSCEAR Limit = {lim}")
                ax.legend(fontsize=8)
            ax.set_xticks(range(1, len(tl) + 1))
            ax.set_xticklabels(tl, rotation=30, ha="right", fontsize=8)
            ax.set_title(COL_LABELS.get(col, col), fontsize=10)
            ax.grid(axis="y", lw=0.3, alpha=0.4)
            ax.spines[["top", "right"]].set_visible(False)
        fig.suptitle("Group A — Radiological Indices vs. UNSCEAR/CNEN Limits", fontsize=11)
        _save_fig(fig, run_dir / "indices_regulatorios.png", logger)

    # Physical fidelity plots
    if all_results:
        pce_dict = {r["model"]: r for r in all_results}
        _plot_physical_fidelity(pce_dict, run_dir, logger)

    logger.info("Visualizações concluídas.")


def compute_discriminator_auc(df_real: pd.DataFrame,
                              df_syn: pd.DataFrame,
                              cols: List[str],
                              logger: logging.Logger = log,
                              auto_correct: bool = True) -> Dict[str, float]:
    """
    Calcula AUC do discriminador com detecção e correção automática de inversão de labels.

    [FIX-19] Quando AUC < 0.45, assume inversão de labels (classificador prevendo
    o oposto) e retorna 1 - AUC como valor corrigido, com warning apropriado.

    Parâmetros
    ----------
    df_real : DataFrame com dados reais.
    df_syn : DataFrame com dados sintéticos.
    cols : Lista de colunas a serem usadas como features.
    logger : Logger para mensagens.
    auto_correct : Se True, corrige automaticamente AUC quando detectada inversão.

    Retorna
    -------
    Dict com:
        - auc_raw: AUC original (pode ser < 0.5)
        - auc_corrected: AUC corrigido (sempre >= 0.5)
        - inverted: bool indicando se houve inversão
        - confidence: intervalo de confiança (percentil 2.5-97.5)
    """
    from sklearn.model_selection import cross_val_predict, StratifiedKFold
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score, roc_curve

    # Prepara dados
    X_d = np.vstack([df_real[cols].values.astype(float),
                     df_syn[cols].values.astype(float)])
    y_d = np.array([0] * len(df_real) + [1] * len(df_syn))  # 0=real, 1=sintético

    cv = min(5, len(df_real) // 3)
    if cv < 2:
        logger.warning(f"[Disc AUC] Amostras insuficientes para validação cruzada (n_real={len(df_real)})")
        return {"auc_raw": 0.5, "auc_corrected": 0.5, "inverted": False, "ci_low": 0.5, "ci_high": 0.5}

    clf = RandomForestClassifier(100, random_state=SEED)

    # Obtém probabilidades via cross-validation
    y_proba = cross_val_predict(
        clf, X_d, y_d,
        cv=StratifiedKFold(cv, shuffle=True, random_state=SEED),
        method='predict_proba'
    )[:, 1]

    auc_raw = roc_auc_score(y_d, y_proba)

    # Bootstrap para intervalo de confiança
    n_boot = 100
    boot_aucs = []
    rng = np.random.default_rng(SEED)

    for _ in range(n_boot):
        idx = rng.choice(len(y_d), len(y_d), replace=True)
        try:
            boot_aucs.append(roc_auc_score(y_d[idx], y_proba[idx]))
        except ValueError:
            continue

    ci_low = np.percentile(boot_aucs, 2.5) if boot_aucs else 0.5
    ci_high = np.percentile(boot_aucs, 97.5) if boot_aucs else 0.5

    # Detecção de inversão
    inverted = auc_raw < 0.45
    auc_corrected = (1 - auc_raw) if inverted and auto_correct else auc_raw

    if inverted:
        logger.warning(
            f"  [Disc AUC] Inversão de labels detectada!\n"
            f"    AUC raw = {auc_raw:.4f} (classificador prevendo o oposto)\n"
            f"    AUC corrigido = {auc_corrected:.4f} (1 - AUC raw)\n"
            f"    IC 95%: [{ci_low:.4f}, {ci_high:.4f}]\n"
            f"    Interpretação: {interpret_auc(auc_corrected)}"
        )
    else:
        logger.info(
            f"  [Disc AUC] AUC = {auc_raw:.4f} | IC95%: [{ci_low:.4f}, {ci_high:.4f}] | "
            f"{interpret_auc(auc_raw)}"
        )

    return {
        "auc_raw": round(auc_raw, 4),
        "auc_corrected": round(auc_corrected, 4),
        "inverted": inverted,
        "ci_low": round(ci_low, 4),
        "ci_high": round(ci_high, 4),
    }


def interpret_auc(auc: float) -> str:
    """Retorna interpretação qualitativa do AUC."""
    if auc < 0.55:
        return "indistinguível (distribuições muito similares)"
    elif auc < 0.65:
        return "fracamente separável"
    elif auc < 0.75:
        return "moderadamente separável"
    elif auc < 0.85:
        return "fortemente separável"
    else:
        return "perfeitamente separável (possível overfitting)"


def diagnose_npce_ig(df_syn: pd.DataFrame,
                     df_real: pd.DataFrame,
                     df_train_eff: pd.DataFrame,
                     logger: logging.Logger = log) -> Dict[str, Any]:
    """
    Diagnóstico detalhado para nPCE_IG alto.

    [FIX-20] Analisa as causas do erro físico no índice I_γ:
        1. Erro nas atividades primárias (A_Ra, A_Th, A_K)
        2. Erro de correlação entre variáveis
        3. Efeito do QuantileTransformer
    """
    from scipy.stats import pearsonr

    results = {
        "npce_ig": None,
        "causes": [],
        "suggestions": [],
        "details": {}
    }

    # Verifica se as colunas necessárias existem
    required = ["226Ra", "232Th", "40K", "IG"]
    if not all(c in df_syn.columns and c in df_real.columns for c in required):
        logger.warning("[Diagnóstico] Colunas insuficientes para diagnóstico nPCE_IG")
        return results

    # Calcula nPCE_IG
    real_ig = df_real["IG"].values
    syn_ig = df_syn["IG"].values

    # I_γ calculado a partir das atividades sintéticas
    ra_syn = df_syn["226Ra"].values
    th_syn = df_syn["232Th"].values
    k_syn = df_syn["40K"].values
    ig_calc = ra_syn / 150.0 + th_syn / 100.0 + k_syn / 1500.0

    # Erro absoluto e relativo
    mae_ig = np.mean(np.abs(syn_ig - ig_calc))
    rmse_ig = np.sqrt(np.mean((syn_ig - ig_calc) ** 2))

    results["npce_ig"] = rmse_ig / (np.mean(real_ig) + 1e-9)
    results["details"]["mae_ig_vs_calculated"] = round(mae_ig, 6)
    results["details"]["rmse_ig_vs_calculated"] = round(rmse_ig, 6)

    # Causa 1: Erro nas médias das atividades primárias
    logger.info("  [Diagnóstico nPCE_IG] Analisando causas...")

    for var, name in [("226Ra", "Rádio-226"), ("232Th", "Tório-232"), ("40K", "Potássio-40")]:
        mean_real = df_real[var].mean()
        mean_syn = df_syn[var].mean()
        rel_error = abs(mean_real - mean_syn) / (abs(mean_real) + 1e-9) * 100

        results["details"][f"mean_{var}_real"] = round(mean_real, 2)
        results["details"][f"mean_{var}_syn"] = round(mean_syn, 2)
        results["details"][f"mean_{var}_error_pct"] = round(rel_error, 1)

        if rel_error > 20:
            results["causes"].append(f"Alta discrepância na média de {name} ({rel_error:.1f}%)")
            logger.warning(f"    {name}: média real={mean_real:.2f} sint={mean_syn:.2f} | Δ={rel_error:.1f}%")

    # Causa 2: Erro de correlação entre variáveis
    logger.info("  [Diagnóstico nPCE_IG] Verificando correlações...")

    for v1, v2, name in [("226Ra", "232Th", "Ra vs Th"),
                         ("226Ra", "40K", "Ra vs K"),
                         ("232Th", "40K", "Th vs K")]:

        r_real, _ = pearsonr(df_real[v1].values, df_real[v2].values)
        r_syn, _ = pearsonr(df_syn[v1].values, df_syn[v2].values)
        delta = abs(r_real - r_syn)

        results["details"][f"corr_{v1}_{v2}_real"] = round(r_real, 4)
        results["details"][f"corr_{v1}_{v2}_syn"] = round(r_syn, 4)
        results["details"][f"corr_{v1}_{v2}_delta"] = round(delta, 4)

        if delta > 0.2:
            results["causes"].append(f"Correlação {v1}×{v2} muito diferente (Δρ={delta:.3f})")
            logger.warning(f"    ρ({v1},{v2}): real={r_real:.4f} sint={r_syn:.4f} | Δ={delta:.4f}")

    # Causa 3: Efeito do QuantileTransformer (caudas)
    for var, name in [("226Ra", "Rádio-226"), ("232Th", "Tório-232"), ("40K", "Potássio-40")]:
        p95_real = np.percentile(df_real[var], 95)
        p95_syn = np.percentile(df_syn[var], 95)
        ratio = p95_syn / (p95_real + 1e-9)

        results["details"][f"p95_{var}_real"] = round(p95_real, 2)
        results["details"][f"p95_{var}_syn"] = round(p95_syn, 2)
        results["details"][f"p95_{var}_ratio"] = round(ratio, 3)

        if ratio < 0.7 or ratio > 1.3:
            results["causes"].append(f"Cauda superior de {name} distorcida (P95_syn/P95_real={ratio:.2f})")
            logger.warning(f"    P95({name}): real={p95_real:.2f} sint={p95_syn:.2f} | ratio={ratio:.2f}")

    # Gera sugestões
    if any("Tório-232" in c for c in results["causes"]):
        results["suggestions"].append(
            "Ajustar pré-processamento do ²³²Th: considerar transformação logarítmica"
        )

    if any("cauda" in c.lower() for c in results["causes"]):
        n_quantiles = min(1000, len(df_train_eff))
        results["suggestions"].append(
            f"Aumentar n_quantiles do QuantileTransformer (atual={n_quantiles}) para preservar caudas"
        )

    if any("correlação" in c for c in results["causes"]):
        results["suggestions"].append(
            "Aumentar épocas ou ajustar taxa de aprendizado para melhor capturar correlações"
        )

    # Log do diagnóstico completo
    if results["npce_ig"] and results["npce_ig"] > 0.50:
        logger.warning(
            f"\n  {'=' * 50}\n"
            f"  DIAGNÓSTICO nPCE_IG = {results['npce_ig']:.4f} (ALTO)\n"
            f"  {'=' * 50}\n"
        )
        if results["causes"]:
            logger.warning("  Causas identificadas:")
            for cause in results["causes"]:
                logger.warning(f"    • {cause}")
        if results["suggestions"]:
            logger.warning("\n  Sugestões de correção:")
            for sugg in results["suggestions"]:
                logger.warning(f"    • {sugg}")
        logger.warning(f"  {'=' * 50}\n")

    return results


def log_model_summary(model_name: str,
                      results: dict,
                      logger: logging.Logger = log) -> None:
    """
    Log consolidado dos principais resultados e diagnósticos para um modelo.
    """
    logger.info(f"\n{'=' * 60}")
    logger.info(f"RESUMO — {model_name}")
    logger.info(f"{'=' * 60}")

    # Métricas principais
    logger.info(f"  PCS: {results.get('PCS', 0):.4f} | GPCI: {results.get('GPCI', 0):.4f}")
    logger.info(f"  TSTR R²: {results.get('tstr_r2', 0):.4f} | RMSE: {results.get('tstr_rmse', 0):.6f}")

    # Discriminador
    auc = results.get('discriminator_auc', 0.5)
    inverted = results.get('discriminator_inverted', False)
    if inverted:
        auc_raw = results.get('discriminator_auc_raw', 0)
        logger.info(
            f"  Disc AUC: {auc_raw:.4f} → {auc:.4f} (corrigido, IC95%: [{results.get('discriminator_auc_ci_low', 0):.4f}-{results.get('discriminator_auc_ci_high', 0):.4f}])")
    else:
        logger.info(
            f"  Disc AUC: {auc:.4f} (IC95%: [{results.get('discriminator_auc_ci_low', 0):.4f}-{results.get('discriminator_auc_ci_high', 0):.4f}])")

    # nPCE_IG diagnóstico se disponível
    diagnosis = results.get('npce_ig_diagnosis', {})
    if diagnosis:
        npce_ig = diagnosis.get('npce_ig', 0)
        logger.info(f"  nPCE_IG: {npce_ig:.4f}")
        if diagnosis.get('causes'):
            logger.info(f"  Causas: {', '.join(diagnosis['causes'][:2])}")

    # Razão Ra/Th
    ratio_delta = results.get('ratio_RaTh_delta_pct', 0)
    logger.info(f"  Δ(Ra/Th): {ratio_delta:.1f}%")

    logger.info(f"{'=' * 60}\n")

# ════════════════════════════════════════════════════════════════════════════
# SALVAR MÉTRICAS E REPRODUTIBILIDADE
# ════════════════════════════════════════════════════════════════════════════

def save_metrics_csv(all_results: List[dict],
                     path: Path,
                     logger: logging.Logger = log) -> None:
    """Persiste tabela-resumo de métricas em CSV."""
    rows = []
    for r in all_results:
        row = {
            "Modelo": r.get("model"),
            "run_id": r.get("run_id"),
            "seed": r.get("seed"),
            # A. Marginal
            "KS_médio": r.get("ks_mean"),
            "KS_pass_%": r.get("ks_pass_pct"),
            "W1_médio": r.get("w1_mean"),
            # B. Multivariado
            "MMD²": r.get("mmd"),
            "Frob(ΔCorr)": r.get("frob_corr"),
            "R²(Corr)": r.get("r2_corr"),
            # C. Físico — PCE
            "PCE_Raeq": r.get("PCE_Raeq"),
            "nPCE_Raeq": r.get("nPCE_Raeq"),
            "PCE_Theq": r.get("PCE_Theq"),
            "nPCE_Theq": r.get("nPCE_Theq"),
            "PCE_Keq": r.get("PCE_Keq"),
            "nPCE_Keq": r.get("nPCE_Keq"),
            "PCE_IG": r.get("PCE_IG"),
            "nPCE_IG": r.get("nPCE_IG"),
            "PCE_IA": r.get("PCE_IA"),
            "nPCE_IA": r.get("nPCE_IA"),
            "PCE_IB": r.get("PCE_IB"),
            "nPCE_IB": r.get("nPCE_IB"),
            "GPCI": r.get("GPCI"),
            "PCS": r.get("PCS"),
            # C. Geoquímico
            "Δ(Ra/Th)_%": r.get("ratio_RaTh_delta_pct"),
            "ρ(IG,Raeq)_real": r.get("rho_IG_Raeq_real"),
            "ρ(IG,Raeq)_sint": r.get("rho_IG_Raeq_syn"),
            "Δρ(IG,Raeq)": r.get("delta_rho_IG_Raeq"),
            # D. ML
            "TSTR_R²(IG)": r.get("tstr_r2"),
            "TSTR_RMSE(IG)": r.get("tstr_rmse"),
            "TRTS_R²(IG)": r.get("trts_r2"),
            "Disc_AUC": r.get("discriminator_auc"),
        }
        rows.append(row)
    df_m = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    df_m.to_csv(path, index=False)
    logger.info("Métricas salvas: %s", path)
    logger.info("\n%s\n  RESUMO — GRUPO A\n%s\n%s\n%s",
                "=" * 100, "=" * 100,
                df_m.to_string(index=False), "=" * 100)


def _safe_float(v) -> float:
    """Converte valor para float, retornando nan se inválido."""
    try:
        f = float(v)
        return f if not np.isnan(f) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def save_reproducibility_summary(all_runs: Dict[str, List[dict]],
                                 output_dir: Path,
                                 logger: logging.Logger = log) -> None:
    """Salva estatísticas de reprodutibilidade: média ± DP por modelo."""
    metrics = [
        "ks_mean", "ks_pass_pct", "w1_mean", "mmd",
        "frob_corr", "r2_corr",
        "GPCI", "PCS",
        "nPCE_Raeq", "nPCE_Theq", "nPCE_Keq",
        "nPCE_IG", "nPCE_IA", "nPCE_IB",
        "tstr_r2", "tstr_rmse", "trts_r2",
        "discriminator_auc",
        "ratio_RaTh_delta_pct",
        "rho_IG_Raeq_real", "rho_IG_Raeq_syn", "delta_rho_IG_Raeq",
    ]
    rows = []
    for mname, rlist in all_runs.items():
        if not rlist:
            continue
        row = {"Modelo": mname, "n_runs": len(rlist)}
        for m in metrics:
            vals = [_safe_float(r[m]) for r in rlist
                    if m in r and not np.isnan(_safe_float(r[m]))]
            row[f"{m}_mean"] = round(np.mean(vals), 6) if vals else float("nan")
            row[f"{m}_std"] = round(np.std(vals), 6) if vals else float("nan")
        rows.append(row)

    df_rep = pd.DataFrame(rows)
    path = output_dir / "reproducibility_summary.csv"
    df_rep.to_csv(path, index=False)
    logger.info("Reprodutibilidade salva: %s", path)

    logger.info("\n%s\n  REPRODUTIBILIDADE (média ± DP, n=10 runs)\n%s",
                "=" * 80, "=" * 80)
    for _, row in df_rep.iterrows():
        logger.info(
            "%s (n=%d) | KS=%.4f±%.4f | MMD²=%.6f±%.6f | "
            "PCS=%.4f±%.4f | GPCI=%.4f±%.4f | "
            "TSTR_R²=%.4f±%.4f | TSTR_RMSE=%.6f±%.6f | AUC=%.4f±%.4f",
            row["Modelo"], int(row["n_runs"]),
            row.get("ks_mean_mean", np.nan), row.get("ks_mean_std", np.nan),
            row.get("mmd_mean", np.nan), row.get("mmd_std", np.nan),
            row.get("PCS_mean", np.nan), row.get("PCS_std", np.nan),
            row.get("GPCI_mean", np.nan), row.get("GPCI_std", np.nan),
            row.get("tstr_r2_mean", np.nan), row.get("tstr_r2_std", np.nan),
            row.get("tstr_rmse_mean", np.nan), row.get("tstr_rmse_std", np.nan),
            row.get("discriminator_auc_mean", np.nan),
            row.get("discriminator_auc_std", np.nan),
        )


def save_all_runs_json(all_runs: Dict[str, List[dict]],
                       output_dir: Path,
                       logger: logging.Logger = log) -> None:
    """Persiste all_runs em JSON (serialização robusta de tipos numpy)."""

    def _to_python(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    path = output_dir / "all_runs_summary.json"
    with open(path, "w") as f:
        json.dump(all_runs, f, indent=2, default=_to_python)
    logger.info("all_runs salvo em: %s", path)


# ════════════════════════════════════════════════════════════════════════════
# GRID SEARCH
# ════════════════════════════════════════════════════════════════════════════

def _quick_mmd_ctgan_tvae(df_train: pd.DataFrame,
                          model_name: str,
                          params: dict,
                          qt: QuantileTransformer,
                          run_dir: Path,
                          n_eval: int,
                          logger: logging.Logger) -> Optional[float]:
    """Treino rápido (200 épocas) para grid search de CTGAN/TVAE."""
    p = {**params, "epochs": 200}
    try:
        df_num = drop_material(df_train)
        if model_name == "CTGAN":
            df_s = run_ctgan(df_num, qt, n_eval, run_dir,
                             logger=logger, **p)
        elif model_name == "TVAE":
            df_s = run_tvae(df_num, qt, n_eval, run_dir,
                            logger=logger, **p)
        else:
            raise ValueError(f"Modelo '{model_name}' não suportado aqui.")
        nm = min(200, len(df_num), len(df_s))
        return mmd_rbf_bootstrap(
            df_num[CONTINUOUS_COLS].values[:nm].astype(float),
            df_s[CONTINUOUS_COLS].values[:nm].astype(float),
            n_boot=5, subsample=min(nm, 50), logger=logger,
        )
    except Exception as exc:
        logger.warning("Grid search [%s] falhou: %s", model_name, exc)
        return None


def grid_search(df_train: pd.DataFrame,
                qt: QuantileTransformer,
                model_name: str,
                param_grid: Dict,
                run_dir: Path,
                n_eval: int = 150,
                logger: logging.Logger = log,
                ) -> Tuple[Optional[Dict], pd.DataFrame]:
    """Grid search exaustivo para CTGAN ou TVAE."""
    keys = list(param_grid.keys())
    combos = list(itertools.product(*[param_grid[k] for k in keys]))
    logger.info("Grid search — %s | %d combinações", model_name, len(combos))
    results, best_mmd, best_params = [], float("inf"), None

    for idx, combo in enumerate(combos, 1):
        params = dict(zip(keys, combo))
        logger.info("[%d/%d] %s", idx, len(combos), params)
        t0 = time.time()
        mmd = _quick_mmd_ctgan_tvae(df_train, model_name, params,
                                    qt, run_dir, n_eval, logger)
        dt = time.time() - t0
        if mmd is not None:
            logger.info("  → MMD²=%.6f | %.1f s", mmd, dt)
            if mmd < best_mmd:
                best_mmd = mmd
                best_params = {k: v for k, v in params.items()}
                logger.info("  → Novo melhor: %.6f", best_mmd)
        results.append({**params, "mmd": mmd,
                        "status": "OK" if mmd is not None else "ERRO",
                        "time_s": round(dt, 2)})
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df_res = pd.DataFrame(results)
    csv_path = run_dir / f"grid_search_{model_name.lower()}.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df_res.to_csv(csv_path, index=False)
    logger.info("Grid search %s | melhor=%.6f | CSV: %s",
                model_name, best_mmd, csv_path)
    return best_params, df_res


def grid_search_wgan_gp(df_train: pd.DataFrame,
                        qt: QuantileTransformer,
                        param_grid: Dict,
                        run_dir: Path,
                        n_eval: int = 150,
                        logger: logging.Logger = log,
                        ) -> Tuple[Optional[Dict], pd.DataFrame]:
    """
    Grid search para WGAN-GP (parâmetros de arquitetura apenas).

    Parâmetros de treino (sni_phi, sni_sigma, es_*) são controlados
    pelo CLI e NÃO fazem parte do grid [FIX-1].
    """
    keys = list(param_grid.keys())
    combos = list(itertools.product(*[param_grid[k] for k in keys]))
    logger.info("Grid search WGAN-GP | %d combinações", len(combos))
    results, best_mmd, best_params = [], float("inf"), None

    for idx, combo in enumerate(combos, 1):
        params = dict(zip(keys, combo))
        logger.info("[%d/%d] %s", idx, len(combos), params)
        t0 = time.time()
        try:
            df_syn = run_wgan_gp(
                df_train, qt, n_eval, run_dir,
                epochs=300,
                logger=logger,
                df_val=None,
                es_patience=5,
                es_check_interval=50,
                **params,
            )
            nm = min(200, len(df_train), len(df_syn))
            X_r = drop_material(df_train)[CONTINUOUS_COLS].values[:nm].astype(float)
            X_s = df_syn[CONTINUOUS_COLS].values[:nm].astype(float)
            mmd2 = mmd_rbf_bootstrap(X_r, X_s, n_boot=5,
                                     subsample=min(nm, 50), logger=logger)
            dt = time.time() - t0
            logger.info("  → MMD²=%.6f | %.1f s", mmd2, dt)
            if mmd2 < best_mmd:
                best_mmd = mmd2
                best_params = params.copy()
                logger.info("  → NOVO MELHOR! %.6f", best_mmd)
            results.append({**params, "mmd": mmd2, "time_s": round(dt, 2)})
        except Exception as exc:
            logger.error("  → Falhou: %s", exc)
            results.append({**params, "mmd": None, "error": str(exc)})
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df_results = pd.DataFrame(results)
    csv_path = run_dir / "grid_search_wgan_gp.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df_results.to_csv(csv_path, index=False)
    logger.info("Grid search WGAN-GP | melhor=%.6f | CSV: %s",
                best_mmd, csv_path)
    return best_params, df_results


# ════════════════════════════════════════════════════════════════════════════
# LOOP PRINCIPAL
# ════════════════════════════════════════════════════════════════════════════

def main(df_full: pd.DataFrame,
         output_dir: Path,
         n_repeats: int = 1,
         fr: float = FR_DEFAULT,
         sni_phi: float = 0.80,
         sni_sigma: float = 0.05,
         es_patience: int = 20,
         es_min_delta: float = 1e-4,
         es_val_size: float = 0.20,
         es_block: int = 300,
         es_check_interval: int = 100,
         grid_search_dir: Optional[Path] = None,
         log_transform_ra: bool = False,
         log_transform_th: bool = False,      # ← ADICIONE ESTA LINHA
         n_quantiles: int = 500,              # ← ADICIONE ESTA LINHA
         ) -> None:
    """
    Loop principal — n_repeats execuções independentes do Grupo A.

    Partição de dados por run (Seção 3.2)
    ───────────────────────────────────────
    df_full (N=109)
      └── split estratificado 70/30 por Material (C=7)   [M-1]
            ├── df_train (≈76 amostras)
            │     └── split interno 80/20                 [FIX-8]
            │           ├── df_train_eff (≈61) → treino dos modelos
            │           └── df_val        (≈15) → MMD²_val (ES)
            └── df_test (≈33) → avaliação final (holdout puro)

    Separação de hiperparâmetros [FIX-1]
    ───────────────────────────────────────
    Os best_params carregados do grid search contêm APENAS parâmetros
    de arquitetura (latent_dim, hidden, lr, batch_size, etc.).
    Parâmetros de treinamento controlados pelo CLI (sni_phi, sni_sigma,
    es_patience, es_min_delta, es_check_interval) são passados
    explicitamente e NUNCA sobrescritos por **kwargs.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    log_g = build_logger("grupo_A.main",
                         log_file=output_dir / "grupo_A_global.log")

    log_g.info("=" * 72)
    log_g.info("GRUPO A — CTGAN, TVAE, WGAN-GP (não-condicionais) — v6.0")
    log_g.info("n_repeats=%d | fr=%.2f | SNI φ=%.0f%% σ_η=%.4f",
               n_repeats, fr, sni_phi * 100, sni_sigma)
    log_g.info("ES: patience=%d | min_delta=%.1e | val_size=%.0f%%",
               es_patience, es_min_delta, es_val_size * 100)
    log_g.info("Dataset: %d amostras × %d variáveis | C=7 classes",
               *df_full.shape)
    log_hardware(log_g)

    # ── Carregamento de hiperparâmetros do grid search ───────────────────
    # Parâmetros de arquitetura — carregados do JSON
    arch_params: Dict[str, Dict] = {"CTGAN": {}, "TVAE": {}, "WGAN-GP": {}}

    # Chaves de treino que NUNCA devem vir do grid search [FIX-1]
    TRAINING_KEYS = frozenset({
        "sni_phi", "sni_sigma", "es_patience", "es_min_delta",
        "es_check_interval", "es_block", "es_warmup",
    })

    if grid_search_dir is not None and grid_search_dir.exists():
        log_g.info("Hiperparâmetros do grid search: %s", grid_search_dir)
        for model_key, fname in [("CTGAN", "best_params_ctgan.json"),
                                 ("TVAE", "best_params_tvae.json"),
                                 ("WGAN-GP", "best_params_wgan-gp.json")]:
            fpath = grid_search_dir / fname
            if fpath.exists():
                with open(fpath) as f:
                    loaded = json.load(f)
                # Remove chaves de treino para evitar sobrescrita [FIX-1]
                arch = {k: v for k, v in loaded.items()
                        if k not in TRAINING_KEYS}
                arch_params[model_key] = arch
                log_g.info("  %s: %s", model_key, arch)
            else:
                log_g.warning("  Arquivo não encontrado: %s", fpath)
    else:
        log_g.info("Grid search não fornecido — usando parâmetros padrão.")

    log_g.info("=" * 72)

    all_runs: Dict[str, List[dict]] = {
        "CTGAN": [], "TVAE": [], "WGAN-GP": []
    }

    for run_id in range(n_repeats):
        run_seed = SEED + run_id * 1000
        run_dir = output_dir / f"run_{run_id + 1:02d}"
        run_dir.mkdir(parents=True, exist_ok=True)
        run_log = build_logger(f"grupo_A.run{run_id + 1:02d}",
                               log_file=run_dir / "run.log")

        run_log.info("━" * 64)
        run_log.info("RUN %d/%d | seed=%d", run_id + 1, n_repeats, run_seed)
        run_log.info("━" * 64)
        set_global_seed(run_seed, run_log)

        # [M-1] Split estratificado 70/30
        df_train, df_test = split_data_stratified(
            df_full, seed=run_seed, logger=run_log)

        # Split interno para early stopping [FIX-8: val_size=0.20]
        df_train_eff, df_val = split_train_val(
            df_train, val_size=es_val_size,
            seed=run_seed, logger=run_log)

        run_log.info("Partições | eff=%d | val=%d | test=%d",
                     len(df_train_eff), len(df_val), len(df_test))

        # [M-2] QT fitado exclusivamente em df_train_eff
        qt, transform_info =fit_preprocessor(
                        df_train_eff,
                        run_log,
                        log_transform_ra=log_transform_ra,
                        log_transform_th=log_transform_th,    # NOVO
                        n_quantiles=n_quantiles               # NOVO
                    )
        n_samples = len(df_test)
        synth_dict: Dict[str, pd.DataFrame] = {}

        # ── CTGAN ────────────────────────────────────────────────────────
        if SDV_OK:
            try:
                p = arch_params["CTGAN"].copy()
                run_log.info("CTGAN | params arquitetura: %s",
                             p if p else "padrão")
                synth_dict["CTGAN"] = run_ctgan(
                    df_train_eff, qt, transform_info,  n_samples, run_dir,
                    logger=run_log, df_val=df_val,
                    es_patience=es_patience,
                    es_min_delta=es_min_delta,
                    es_block=es_block,
                    **p,
                )
            except Exception as exc:
                run_log.error("CTGAN falhou: %s", exc, exc_info=True)

        # ── TVAE ─────────────────────────────────────────────────────────
        if SDV_OK:
            try:
                p = arch_params["TVAE"].copy()
                run_log.info("TVAE | params arquitetura: %s",
                             p if p else "padrão")
                synth_dict["TVAE"] = run_tvae(
                    df_train_eff, qt, transform_info, n_samples, run_dir,
                    logger=run_log, df_val=df_val,
                    es_patience=es_patience,
                    es_min_delta=es_min_delta,
                    es_block=es_block,
                    **p,
                )

            except Exception as exc:
                run_log.error("TVAE falhou: %s", exc, exc_info=True)

        # ── WGAN-GP ──────────────────────────────────────────────────────
        try:
            p = arch_params["WGAN-GP"].copy()
            run_log.info("WGAN-GP | params arquitetura: %s",
                         p if p else "padrão")
            # sni_phi, sni_sigma e es_* vêm do CLI — NUNCA de **p [FIX-1]
            synth_dict["WGAN-GP"] = run_wgan_gp(
                df_train_eff, qt, transform_info, n_samples, run_dir,
                logger=run_log, df_val=df_val,
                sni_phi=sni_phi,
                sni_sigma=sni_sigma,
                es_patience= 15,   #es_patience,
                es_min_delta= 0.0005,  #es_min_delta,
                es_check_interval=es_check_interval,
                **p,
            )
        except Exception as exc:
            run_log.error("WGAN-GP falhou: %s", exc, exc_info=True)

        # ── Avaliação ────────────────────────────────────────────────────
        run_results: List[dict] = []
        for mname, df_syn in synth_dict.items():
            try:
                res = evaluate(
                    df_train_eff, df_test, df_syn,
                    model_name=mname,
                    run_dir=run_dir,  # [FIX-5]
                    fr=fr,
                    logger=run_log,
                )
                res.update({"run_id": run_id + 1, "seed": run_seed})
                run_results.append(res)
                all_runs[mname].append(res)
                log_model_summary(mname, res, logger=run_log)
            except Exception as exc:
                run_log.error("Avaliação %s falhou: %s", mname, exc, exc_info=True)

        # ── Saída ────────────────────────────────────────────────────────
        for mname, df_syn in synth_dict.items():
            p_csv = run_dir / f"sintetico_{mname.lower().replace('-', '_')}.csv"
            df_syn.to_csv(p_csv, index=False)
            run_log.info("CSV sintético: %s", p_csv)

        if run_results:
            save_metrics_csv(run_results, run_dir / "metricas.csv", run_log)
            plot_all(df_test, synth_dict, run_dir,
                     all_results=run_results, logger=run_log)

        run_log.info("Run %d/%d concluída.", run_id + 1, n_repeats)

    # ── Reprodutibilidade (n_repeats > 1) ────────────────────────────────
    if n_repeats > 1:
        save_reproducibility_summary(all_runs, output_dir, log_g)
        save_all_runs_json(all_runs, output_dir, log_g)

    # ── PCS Group A — para Conditioning Premium [M-9] ───────────────────
    pcs_summary: Dict[str, dict] = {}
    for mname, runs in all_runs.items():
        pcs_vals = [_safe_float(r.get("PCS")) for r in runs
                    if not np.isnan(_safe_float(r.get("PCS", float("nan"))))]
        if pcs_vals:
            pcs_summary[mname] = {
                "mean": float(np.mean(pcs_vals)),
                "std": float(np.std(pcs_vals)),
                "n": len(pcs_vals),
            }
            log_g.info("[M-9] PCS %s: %.6f ± %.6f (n=%d)",
                       mname, pcs_summary[mname]["mean"],
                       pcs_summary[mname]["std"],
                       pcs_summary[mname]["n"])

    if pcs_summary:
        best_m = max(pcs_summary.items(), key=lambda x: x[1]["mean"])
        log_g.info("[M-9] Melhor PCS do Grupo A: %.6f (%s)",
                   best_m[1]["mean"], best_m[0])
    with open(output_dir / "pcs_group_a_summary.json", "w") as f:
        json.dump(pcs_summary, f, indent=2)

    log_g.info("Grupo A (v6.0) concluído. Saídas: %s", output_dir.resolve())


# ════════════════════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════════════════════
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Grupo A — CTGAN, TVAE, WGAN-GP (v6.0)\n"
            "Physics-Aware Evaluation of Generative Models for Synthetic "
            "Tabular Data — Low-Sample Scientific Settings"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos:
  # Treinamento com 10 repetições e grid search pré-calculado
  python train_group_A_v6.py --mode train --data dados.csv \\
      --repeats 10 --grid_search ./grid_search --sni_sigma 0.05

  # Grid search por modelo (recomendado rodar antes do train)
  python train_group_A_v6.py --mode grid_search_ctgan --data dados.csv
  python train_group_A_v6.py --mode grid_search_tvae  --data dados.csv
  python train_group_A_v6.py --mode grid_search_wgan  --data dados.csv

  # Grid search completo em sequência
  python train_group_A_v6.py --mode grid_search_all --data dados.csv
        """)

    p.add_argument("--mode", default="train",
                   choices=["train",
                            "grid_search_ctgan", "grid_search_tvae",
                            "grid_search_wgan", "grid_search_all"])
    p.add_argument("--data", type=Path, default=None,
                   help="Caminho para o CSV de dados reais")
    p.add_argument("--output", type=Path, default=DEFAULT_OUT,
                   help=f"Diretório de saída (padrão: {DEFAULT_OUT})")
    p.add_argument("--repeats", type=int, default=1,
                   help="Execuções independentes (padrão: 1)")
    p.add_argument("--fr", type=float, default=FR_DEFAULT,
                   help=f"Fração de emanação Fr para I_BRA (padrão: {FR_DEFAULT})")
    p.add_argument("--samples_gs", type=int, default=150,
                   help="Amostras para avaliação rápida no grid search (padrão: 150)")
    p.add_argument("--grid_search", type=Path, default=None,
                   help="Diretório com best_params_*.json do grid search")

    sni = p.add_argument_group("Scheduled Noise Injection [M-8] — WGAN-GP only")
    sni.add_argument("--sni_phi", type=float, default=0.80,
                     help="Fração φ de épocas de estabilização (padrão: 0.80)")
    sni.add_argument("--sni_sigma", type=float, default=0.05,
                     help="Desvio padrão σ_η do ruído injetado (padrão: 0.05)")

    es = p.add_argument_group("Early Stopping (todos os modelos)")
    es.add_argument("--es_patience", type=int, default=20,
                    help="Verificações sem melhoria para parar (padrão: 20)")
    es.add_argument("--es_min_delta", type=float, default=1e-4,
                    help="Melhoria mínima em MMD²_val (padrão: 1e-4)")
    es.add_argument("--es_val_size", type=float, default=0.20,
                    help="Fração do val set interno — padrão 0.20 [FIX-8]")
    es.add_argument("--es_block", type=int, default=300,
                    help="Épocas por bloco CTGAN/TVAE (padrão: 300)")
    es.add_argument("--es_check_interval", type=int, default=100,
                    help="Épocas entre checks MMD²_val no WGAN-GP (padrão: 100)")

    # [FIX-25] NOVO GRUPO: Pré-processamento para EXP6

    preprocess = p.add_argument_group("Pré-processamento")
    preprocess.add_argument("--log_transform_ra", action="store_true",
                            help="Aplica log1p no ²²⁶Ra antes do QuantileTransformer")
    preprocess.add_argument("--log_transform_th", action="store_true",  # NOVO
                            help="Aplica log1p no ²³²Th antes do QuantileTransformer")
    preprocess.add_argument("--n_quantiles", type=int, default=500,  # NOVO
                            help="Número de quantis para o QuantileTransformer (padrão: 500)")

    return p

if __name__ == "__main__":
    args = _build_parser().parse_args()

    try:
        df_real = load_data(args.data)
    except (FileNotFoundError, ValueError) as exc:
        log.error("%s", exc)
        sys.exit(1)

    set_global_seed(SEED)

    # ── MODO TRAIN ──────────────────────────────────────────────────────
    if args.mode == "train":
        gs_path = args.grid_search or DEFAULT_GS
        if gs_path and not gs_path.exists():
            log.warning("Grid search dir não encontrado: %s — usando defaults.", gs_path)
            gs_path = None

        main(
            df_real,
            output_dir=args.output,
            n_repeats=args.repeats,
            fr=args.fr,
            sni_phi=args.sni_phi,
            sni_sigma=args.sni_sigma,
            es_patience=args.es_patience,
            es_min_delta=args.es_min_delta,
            es_val_size=args.es_val_size,
            es_block=args.es_block,
            es_check_interval=args.es_check_interval,
            grid_search_dir=gs_path,
            log_transform_ra=args.log_transform_ra,
            log_transform_th=args.log_transform_th,      # ← ADICIONE
            n_quantiles=args.n_quantiles,               # ← ADICIONE
        )

    # ── MODO GRID SEARCH CTGAN ──────────────────────────────────────────
    elif args.mode == "grid_search_ctgan":
        if not SDV_OK:
            log.error("SDV não instalado.");
            sys.exit(1)
        gs_dir = args.output / "grid_search"
        gs_dir.mkdir(parents=True, exist_ok=True)
        df_tr, _ = split_data_stratified(df_real, seed=SEED)
        df_eff, _ = split_train_val(df_tr, seed=SEED)
        qt_gs = fit_preprocessor(df_eff)
        param_grid = {
            "batch_size": [16, 32],
            "generator_dim": [(128, 128), (256, 256)],
            "discriminator_dim": [(128, 128), (256, 256)],
            "generator_lr": [1e-4, 2e-4],
            "discriminator_steps": [2, 3],
        }
        best, _ = grid_search(df_eff, qt_gs, "CTGAN", param_grid,
                              gs_dir, args.samples_gs)
        with open(gs_dir / "best_params_ctgan.json", "w") as f:
            json.dump(best, f, indent=2)
        log.info("CTGAN best params: %s", best)

    # ── MODO GRID SEARCH TVAE ───────────────────────────────────────────
    elif args.mode == "grid_search_tvae":
        if not SDV_OK:
            log.error("SDV não instalado.");
            sys.exit(1)
        gs_dir = args.output / "grid_search"
        gs_dir.mkdir(parents=True, exist_ok=True)
        df_tr, _ = split_data_stratified(df_real, seed=SEED)
        df_eff, _ = split_train_val(df_tr, seed=SEED)
        qt_gs = fit_preprocessor(df_eff)
        param_grid = {
            "compress_dims": [(64, 32), (128, 64)],
            "decompress_dims": [(32, 64), (64, 128)],
            "embedding_dim": [24, 32, 64],
            "l2scale": [5e-4, 1e-3],
            "batch_size": [32, 64],
        }
        best, _ = grid_search(df_eff, qt_gs, "TVAE", param_grid,
                              gs_dir, args.samples_gs)
        with open(gs_dir / "best_params_tvae.json", "w") as f:
            json.dump(best, f, indent=2)
        log.info("TVAE best params: %s", best)

    # ── MODO GRID SEARCH WGAN-GP ────────────────────────────────────────
    elif args.mode == "grid_search_wgan":
        gs_dir = args.output / "grid_search"
        gs_dir.mkdir(parents=True, exist_ok=True)
        df_tr, _ = split_data_stratified(df_real, seed=SEED)
        df_eff, _ = split_train_val(df_tr, seed=SEED)
        qt_gs = fit_preprocessor(df_eff)
        # Apenas parâmetros de ARQUITETURA — sni_* e es_* são do CLI [FIX-1]
        param_grid = {
            "latent_dim": [32, 64],
            "hidden": [128, 256],
            "lr": [1e-4, 2e-4],
            "n_critic": [3, 5],
            "lambda_gp": [10.0, 20.0],
            "batch_size": [16, 32],
        }
        best, _ = grid_search_wgan_gp(df_eff, qt_gs, param_grid,
                                      gs_dir, args.samples_gs)
        with open(gs_dir / "best_params_wgan-gp.json", "w") as f:
            json.dump(best, f, indent=2)
        log.info("WGAN-GP best params: %s", best)

    # ── MODO GRID SEARCH COMPLETO
    elif args.mode == "grid_search_all":
        gs_dir = args.output / "grid_search"
        gs_dir.mkdir(parents=True, exist_ok=True)
        df_tr, _ = split_data_stratified(df_real, seed=SEED)
        df_eff, _ = split_train_val(df_tr, seed=SEED)
        qt_gs = fit_preprocessor(df_eff)
        all_best: Dict[str, Optional[dict]] = {}

        if SDV_OK:
            log.info(">>> Grid search CTGAN")
            pg_ctgan = {
                "batch_size": [16, 32],
                "generator_dim": [(128, 128), (256, 256)],
                "discriminator_dim": [(128, 128), (256, 256)],
                "generator_lr": [1e-4, 2e-4],
                "discriminator_steps": [2, 3],
            }
            best_ctgan, _ = grid_search(df_eff, qt_gs, "CTGAN",
                                        pg_ctgan, gs_dir, args.samples_gs)
            all_best["CTGAN"] = best_ctgan
            with open(gs_dir / "best_params_ctgan.json", "w") as f:
                json.dump(best_ctgan, f, indent=2)

            log.info(">>> Grid search TVAE")
            pg_tvae = {
                "compress_dims": [(64, 32), (128, 64)],
                "decompress_dims": [(32, 64), (64, 128)],
                "embedding_dim": [24, 32, 64],
                "l2scale": [5e-4, 1e-3],
                "batch_size": [32, 64],
            }
            best_tvae, _ = grid_search(df_eff, qt_gs, "TVAE",
                                       pg_tvae, gs_dir, args.samples_gs)
            all_best["TVAE"] = best_tvae
            with open(gs_dir / "best_params_tvae.json", "w") as f:
                json.dump(best_tvae, f, indent=2)
        else:
            log.warning("SDV não instalado — pulando CTGAN e TVAE.")

        log.info(">>> Grid search WGAN-GP")
        pg_wgan = {
            "latent_dim": [32, 64],
            "hidden": [128, 256],
            "lr": [1e-4, 2e-4],
            "n_critic": [3, 5],
            "lambda_gp": [10.0, 20.0],
            "batch_size": [16, 32],
        }
        # [FIX-6]: chama grid_search_wgan_gp — não mais {} vazio
        best_wgan, _ = grid_search_wgan_gp(df_eff, qt_gs, pg_wgan,
                                           gs_dir, args.samples_gs)
        all_best["WGAN-GP"] = best_wgan
        with open(gs_dir / "best_params_wgan-gp.json", "w") as f:
            json.dump(best_wgan, f, indent=2)

        with open(gs_dir / "best_params_all.json", "w") as f:
            json.dump(all_best, f, indent=2)
        log.info("Grid search completo. Resultados em: %s", gs_dir)
        #for m, bp in all_best.items():
        #    log.info("  %s: %s", m, bp)
        for m, bp in all_best.items():
                    log.info("  %s: %s", m, bp)

    # ── MODO INVÁLIDO (não deveria acontecer por causa do choices) ─────
    else:
        log.error("Modo inválido: %s", args.mode)
        sys.exit(1)
