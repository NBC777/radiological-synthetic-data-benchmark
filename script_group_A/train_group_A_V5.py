"""
train_grupo_A.py  —  v5.0
==========================
Implementação completa da metodologia do artigo:

    "Physics-Aware Evaluation of Generative Models for Synthetic
     Tabular Data: A Benchmark in Low-Sample Scientific Settings"

Grupo A: CTGAN, TVAE e WGAN-GP (modelos não-condicionais).

Aderência à metodologia (Seção 3)
-----------------------------------
[M-1]  Split estratificado por C=7 classes (Seção 3.2 — Preprocessing).
[M-2]  QuantileTransformer: 1000 quantis, fitado somente em D_train (Seção 3.2).
[M-3]  Boundary Violation Rate (BVR) com threshold τ=5% e flag automática (Seção 3.2).
[M-4]  PCE para K=6 índices físicos: Ra_eq, Th_eq, K_eq, I_γ, I_α, I_BRA (Seção 3.3).
[M-5]  nPCE normalizada pela média de D_train (Seção 3.3).
[M-6]  GPCI e PCS com K=6 (Seção 3.3 e 3.4.3).
[M-7]  Correlação por classe I_γ × Ra_eq; flag Δρ > 0.05 (Seção 3.3).
[M-8]  Scheduled Noise Injection (SNI): 80% estabilização + 20% ruído (Seção 3.5).
[M-9]  Conditioning Premium (CP) = (PCS_B − PCS_A) / PCS_A (Seção 3.6).
[M-10] MMD² U-statistic, i≠j, clipped para 0 na tabela (Seção 3.4.2).
[M-11] TSTR com GBM → I_γ; prioriza RMSE sobre R² (Seção 3.4.4).
[M-12] Early stopping baseado em MMD²_val (não W_dist de treino).
[M-13] Fórmulas físicas corrigidas (I_γ: denominadores 150/100/1500).

Fórmulas físicas implementadas
--------------------------------
    Ra_eq  = A_Ra + 1.43·A_Th + 0.077·A_K              [UNSCEAR 2000]
    Th_eq  = A_Th + 0.700·A_Ra + 0.055·A_K              [derivado]
    K_eq   = A_K  + 18.46·A_Th + 13.24·A_Ra             [derivado]
    I_γ    = A_Ra/150 + A_Th/100  + A_K/1500            [UNSCEAR 2000]
    I_α    = A_Ra/200                                     [UNSCEAR 2000]
    I_BRA  = A_Ra·(1+Fr)/360 + A_Th/240 + A_K/3600      [Silva 2024]

Uso
----
    # Execução única com early stopping
    python train_grupo_A.py --mode train --data dados.csv

    # 10 execuções independentes para artigo
    python train_grupo_A.py --mode train --data dados.csv --repeats 10

    # Controle do SNI e early stopping
    python train_grupo_A.py --mode train --data dados.csv \\
        --sni_sigma 0.05 --es_patience 10 --es_val_size 0.15

    # Grid search
    python train_grupo_A.py --mode grid_search_all --data dados.csv
"""

# ════════════════════════════════════════════════════════════════════════════
# IMPORTS
# ════════════════════════════════════════════════════════════════════════════

from __future__ import annotations

import argparse
import itertools
import logging
import os
import random
import sys
import time
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.spatial.distance import cdist
from scipy.stats import ks_2samp, wasserstein_distance, pearsonr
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
# LOGGING ESTRUTURADO
# ════════════════════════════════════════════════════════════════════════════

_LOG_FMT  = "%(asctime)s | %(levelname)-8s | %(name)-22s | %(message)s"
_DATE_FMT = "%Y-%m-%d %H:%M:%S"


def build_logger(name: str,
                 log_file: Optional[Path] = None,
                 level: int = logging.DEBUG) -> logging.Logger:
    """
    Logger nomeado com dois handlers:
      - Console : nível INFO  (o que o usuário vê em tempo real)
      - Arquivo  : nível DEBUG (tudo, incluindo diagnósticos internos)
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)
    fmt = logging.Formatter(_LOG_FMT, datefmt=_DATE_FMT)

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


log = build_logger("grupo_A")  # logger global — substituído por logger de run

def load_bvr_if_exists(run_dir: Path, logger: logging.Logger = log) -> Optional[Dict]:
    """
    Carrega o arquivo bvr_results.json se existir.
    Retorna None se não existir.
    """
    bvr_file = run_dir / "bvr_results.json"
    if bvr_file.exists():
        with open(bvr_file, "r") as f:
            bvr_pre = json.load(f)
        logger.info("[M-3] BVR pré-clipping carregado de: %s", bvr_file)
        return bvr_pre
    return None

# ════════════════════════════════════════════════════════════════════════════
# CONSTANTES GLOBAIS
# ════════════════════════════════════════════════════════════════════════════

SEED = 42

# Colunas contínuas na ordem canônica do dataset
CONTINUOUS_COLS: List[str] = [
    "226Ra", "232Th", "40K",
    "Raeq", "Theq", "Keq",
    "IG", "IA", "IB",
]

# Mapeamento para nomes de exibição LaTeX-friendly
COL_LABELS: Dict[str, str] = {
    "226Ra": "²²⁶Ra (Bq/kg)",
    "232Th": "²³²Th (Bq/kg)",
    "40K":   "⁴⁰K (Bq/kg)",
    "Raeq":  "Ra_eq (Bq/kg)",
    "Theq":  "Th_eq (Bq/kg)",
    "Keq":   "K_eq (Bq/kg)",
    "IG":    "I_γ",
    "IA":    "I_α",
    "IB":    "I_BRA",
}

# Limites regulatórios UNSCEAR/ICRP e CNEN
UNSCEAR_LIMITS: Dict[str, float] = {
    "Raeq": 370.0, "IG": 1.0, "IA": 1.0, "IB": 1.0,
}

# [M-4] Fração de emanação de radônio para I_BRA (Silva 2024)
FR_DEFAULT: float = 0.20

# [M-3] Threshold BVR — metodologia Seção 3.2
BVR_THRESHOLD: float = 0.05

# [M-7] Threshold para flag de correlação I_γ × Ra_eq por classe
DELTA_RHO_THRESHOLD: float = 0.05

# Paleta visual consistente
PAL_REAL   = "#888888"
PAL_MODELS = ["#2176ae", "#e05c5c", "#3a9e6a", "#e07c2a"]

SCRIPT_DIR   = Path(__file__).resolve().parent
DEFAULT_DATA = Path("/home/laasc/NancyB_linux/testes_gan/Data/"
                    "Tabela_clean_radionuclideus.csv")
DEFAULT_OUT  = SCRIPT_DIR / "outputs_grupo_A_2"
#FOLDER_GRID_SEARCH = SCRIPT_DIR  / "OUTPUTS_GROUP_A/grid_search/"
FOLDER_GRID_SEARCH = SCRIPT_DIR / "OUTPUTS_GROUP_A" / "grid_search"  # None
# ════════════════════════════════════════════════════════════════════════════
# IMPORTS OPCIONAIS
# ════════════════════════════════════════════════════════════════════════════

try:
    from sdv.metadata import SingleTableMetadata
    from sdv.single_table import CTGANSynthesizer, TVAESynthesizer
    SDV_OK = True
except ImportError:
    SDV_OK = False
    log.warning("SDV não instalado — CTGAN/TVAE serão pulados. "
                "Execute: pip install sdv")

# ════════════════════════════════════════════════════════════════════════════
# REPRODUTIBILIDADE
# ════════════════════════════════════════════════════════════════════════════

def set_global_seed(seed: int, logger: logging.Logger = log) -> None:
    """Fixa todas as seeds para reprodutibilidade total."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark     = False
    logger.debug("Seed fixada: %d", seed)


def log_hardware(logger: logging.Logger = log) -> None:
    """Loga informações de hardware."""
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        logger.info("GPU: %s | Memória: %.1f GB | CUDA: %s",
                    torch.cuda.get_device_name(0),
                    props.total_memory / 1e9,
                    torch.version.cuda)
    else:
        logger.info("GPU não disponível — usando CPU.")

# ════════════════════════════════════════════════════════════════════════════
# FÓRMULAS FÍSICAS  [M-4]
# ════════════════════════════════════════════════════════════════════════════

def compute_physical_indices(df: pd.DataFrame,
                             fr: float = FR_DEFAULT) -> pd.DataFrame:
    """
    Calcula os K=6 índices físicos a partir das concentrações primárias.

    Fórmulas (Seção 3.3 do artigo):
        Ra_eq  = A_Ra + 1.43·A_Th + 0.077·A_K          [UNSCEAR 2000]
        Th_eq  = A_Th + 0.700·A_Ra + 0.055·A_K          [derivado de Ra_eq]
        K_eq   = A_K  + 18.46·A_Th + 13.24·A_Ra         [derivado de Ra_eq]
        I_γ    = A_Ra/150 + A_Th/100  + A_K/1500        [UNSCEAR 2000]
        I_α    = A_Ra/200                                 [UNSCEAR 2000]
        I_BRA  = A_Ra·(1+fr)/360 + A_Th/240 + A_K/3600  [Silva 2024]

    Parâmetros
    ----------
    df : DataFrame com colunas '226Ra', '232Th', '40K'.
    fr : fração de emanação de radônio (padrão: 0.20).

    Retorna
    -------
    DataFrame com as 6 colunas de índices calculadas.
    """
    ra = df["226Ra"].values.astype(float)
    th = df["232Th"].values.astype(float)
    k  = df["40K"].values.astype(float)

    return pd.DataFrame({
        "Raeq": ra + 1.43 * th + 0.077 * k,
        "Theq": th + 0.700 * ra + 0.055 * k,
        "Keq":  k  + 18.46 * th + 13.24 * ra,
        "IG":   ra / 150.0 + th / 100.0 + k / 1500.0,
        "IA":   ra / 200.0,
        "IB":   ra * (1.0 + fr) / 360.0 + th / 240.0 + k / 3600.0,
    }, index=df.index)


# Nomes canônicos dos K=6 índices físicos avaliados
PHYSICAL_INDICES: List[str] = ["Raeq", "Theq", "Keq", "IG", "IA", "IB"]

# ════════════════════════════════════════════════════════════════════════════
# DADOS — CARREGAMENTO E SPLIT ESTRATIFICADO  [M-1]
# ════════════════════════════════════════════════════════════════════════════

def load_data(csv_path: Optional[Path] = None,
              logger: logging.Logger = log) -> pd.DataFrame:
    """
    Carrega CSV real.

    Para os modelos não-condicionais (Grupo A), a coluna 'Material'
    é preservada durante o split estratificado [M-1] e removida antes
    do treinamento. O dataset retornado contém CONTINUOUS_COLS + 'Material'.
    """
    path = csv_path or DEFAULT_DATA
    if not path.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {path}\n"
            f"Use --data /caminho/para/arquivo.csv"
        )
    logger.info("Carregando: %s", path)
    df = pd.read_csv(path)
    logger.info("CSV carregado: %d amostras × %d colunas", *df.shape)

    # Normaliza nome da coluna categórica
    mat_cols = [c for c in df.columns
                if c.lower() in {"material", "categoria", "category"}]
    if mat_cols and mat_cols[0] != "Material":
        df = df.rename(columns={mat_cols[0]: "Material"})

    # Remove colunas irrelevantes (ex.: 'Samples', 'id')
    drop = [c for c in df.columns
            if c.lower() in {"samples", "id", "sample"}]
    if drop:
        df = df.drop(columns=drop)
        logger.info("Colunas auxiliares removidas: %s", drop)

    missing = [c for c in CONTINUOUS_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Colunas obrigatórias ausentes: {missing}")

    keep = CONTINUOUS_COLS + (["Material"] if "Material" in df.columns else [])
    logger.info("Dataset pronto: %d amostras × %d variáveis (+classe)",
                len(df), len(CONTINUOUS_COLS))
    return df[keep].copy()


def split_data_stratified(df: pd.DataFrame,
                          test_size: float = 0.30,
                          seed: int = SEED,
                          logger: logging.Logger = log,
                          ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    [M-1] Split estratificado 70/30 por classe Material (C=7).

    Garante que nenhuma classe — incluindo a menor (n=6, Concrete Block
    Brick) — seja excluída do conjunto de teste. Requisito da Seção 3.2.
    """
    if "Material" not in df.columns:
        logger.warning("Coluna 'Material' ausente — split não estratificado.")
        df_train, df_test = train_test_split(
            df, test_size=test_size, random_state=seed, shuffle=True)
    else:
        df_train, df_test = train_test_split(
            df, test_size=test_size, random_state=seed,
            stratify=df["Material"], shuffle=True)

    logger.info("[M-1] Split estratificado: treino=%d | teste=%d",
                len(df_train), len(df_test))
    if "Material" in df.columns:
        dist_train = df_train["Material"].value_counts().to_dict()
        dist_test  = df_test["Material"].value_counts().to_dict()
        logger.info("  Distribuição treino: %s", dist_train)
        logger.info("  Distribuição teste:  %s", dist_test)

    return df_train, df_test


def split_train_val(df_train: pd.DataFrame,
                    val_size: float = 0.15,
                    seed: int = SEED,
                    logger: logging.Logger = log,
                    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split interno estratificado para early stopping.

    df_train → df_train_eff (85%) + df_val (15%)
    """
    if "Material" in df_train.columns:
        # Verifica se todas as classes têm amostras suficientes para split
        min_count = df_train["Material"].value_counts().min()
        if min_count < 2:
            logger.warning("Classe com <2 amostras — split val sem estratificação.")
            df_eff, df_val = train_test_split(
                df_train, test_size=val_size, random_state=seed)
        else:
            df_eff, df_val = train_test_split(
                df_train, test_size=val_size, random_state=seed,
                stratify=df_train["Material"])
    else:
        df_eff, df_val = train_test_split(
            df_train, test_size=val_size, random_state=seed)

    logger.info("Split interno: treino_eff=%d | val=%d (%.0f%%)",
                len(df_eff), len(df_val), val_size * 100)
    return df_eff, df_val


def drop_material(df: pd.DataFrame) -> pd.DataFrame:
    """Remove coluna Material para treinamento de modelos não-condicionais."""
    return df.drop(columns=["Material"], errors="ignore")[CONTINUOUS_COLS].copy()

# ════════════════════════════════════════════════════════════════════════════
# PRÉ-PROCESSAMENTO  [M-2]
# ════════════════════════════════════════════════════════════════════════════
def fit_preprocessor(df_train_eff: pd.DataFrame,
                     logger: logging.Logger = log) -> QuantileTransformer:
    n_samples = len(df_train_eff)
    # Se tivermos poucas amostras, usamos n_quantiles = n_samples
    # Caso contrário, usamos 1000 (ou o que for menor)
    n_quantiles = min(1000, n_samples)

    qt = QuantileTransformer(
        n_quantiles=n_quantiles,
        output_distribution="normal",
        random_state=SEED,
    )
    X = drop_material(df_train_eff)[CONTINUOUS_COLS].values.astype(np.float32)
    qt.fit(X)

    if n_quantiles < 1000:
        logger.info("[M-2] QuantileTransformer fitado: n_quantiles=%d (limitado por amostras=%d)",
                    n_quantiles, n_samples)
    else:
        logger.info("[M-2] QuantileTransformer fitado: n_quantiles=%d | n_amostras=%d",
                    n_quantiles, n_samples)
    return qt


def transform(df: pd.DataFrame, qt: QuantileTransformer) -> np.ndarray:
    """Aplica transformação pré-fitada. Não modifica o qt."""
    return qt.transform(
        drop_material(df)[CONTINUOUS_COLS].values.astype(np.float32)
    ).astype(np.float32)


def inverse_and_clip(arr: np.ndarray,
                     qt: QuantileTransformer) -> pd.DataFrame:
    """Reverte normalização e aplica non-negativity constraint."""
    return pd.DataFrame(
        np.clip(qt.inverse_transform(arr), 0.0, None),
        columns=CONTINUOUS_COLS,
    )

# ════════════════════════════════════════════════════════════════════════════
# MÉTRICAS FÍSICAS  [M-3] [M-4] [M-5] [M-6] [M-7]
# ════════════════════════════════════════════════════════════════════════════

def compute_bvr(arr_raw: np.ndarray,
                logger: logging.Logger = log) -> Dict[str, float]:
    """
    [M-3] Boundary Violation Rate por variável.

    BVR_j = proporção de amostras com valor < 0 antes do clipping.
    Threshold: τ_BVR = 5%. Modelos que excedem são flagados.

    Parâmetros
    ----------
    arr_raw : array shape (M, 9) com valores ANTES do clipping.
    """
    bvr = {}
    flags = []
    for j, col in enumerate(CONTINUOUS_COLS):
        rate = float(np.mean(arr_raw[:, j] < 0))
        bvr[col] = round(rate, 6)
        flag = rate > BVR_THRESHOLD
        if flag:
            flags.append(col)
        logger.debug("  BVR %-8s = %.4f%% [%s]",
                     col, rate * 100,
                     "FLAG zero-inflation" if flag else "OK")

    if flags:
        logger.warning("[M-3] BVR > %.0f%% em: %s — possível zero-inflation artifact.",
                       BVR_THRESHOLD * 100, flags)
    else:
        logger.info("[M-3] BVR: todas as variáveis abaixo de %.0f%% — OK",
                    BVR_THRESHOLD * 100)
    return bvr


def compute_pce(df_syn: pd.DataFrame,
                df_train_eff: pd.DataFrame,
                fr: float = FR_DEFAULT,
                logger: logging.Logger = log,
                ) -> Dict[str, float]:
    """
    [M-4][M-5] PCE e nPCE para os K=6 índices físicos.

    PCE_k = L2 norm do resíduo entre valor gerado e valor calculado
            pela fórmula física a partir das atividades primárias geradas.

    nPCE_k = PCE_k / média(v_k, D_train_eff)   ← normalizado por D_train

    Retorna dict com chaves: 'PCE_Raeq', ..., 'nPCE_Raeq', ..., 'GPCI', 'PCS'
    """
    # Índices físicos calculados a partir das atividades primárias SINTÉTICAS
    phys_syn  = compute_physical_indices(df_syn, fr=fr)
    # Índices físicos calculados a partir das atividades primárias do TREINO
    # (para normalização)
    phys_train = compute_physical_indices(drop_material(df_train_eff), fr=fr)

    results: Dict[str, float] = {}
    npce_values: List[float]  = []

    logger.info("[M-4] PCE e nPCE por índice físico (K=%d):", len(PHYSICAL_INDICES))
    logger.info("  %-8s  %12s  %12s  %12s  %s",
                "Índice", "PCE", "nPCE", "Média_train", "Status")

    for k in PHYSICAL_INDICES:
        if k not in df_syn.columns or k not in phys_syn.columns:
            logger.warning("  Índice %s não encontrado nos dados sintéticos.", k)
            continue

        # Resíduo: valor gerado pelo modelo − valor recalculado pelas fórmulas
        residual = df_syn[k].values - phys_syn[k].values
        pce      = float(np.sqrt(np.mean(residual ** 2)))

        # Normalização pela média do índice no conjunto de treino [M-5]
        mean_train = float(phys_train[k].mean())
        npce = pce / (abs(mean_train) + 1e-9)

        results[f"PCE_{k}"]  = round(pce,  6)
        results[f"nPCE_{k}"] = round(npce, 6)
        npce_values.append(npce)

        status = "OK" if npce < 0.10 else ("AVISO" if npce < 0.20 else "ALTO")
        logger.info("  %-8s  %12.6f  %12.6f  %12.4f  [%s]",
                    k, pce, npce, mean_train, status)

    # [M-6] GPCI e PCS
    K = len(npce_values)
    if K > 0:
        gpci = float(np.mean(npce_values))
        pcs  = float(1.0 - np.mean([min(v, 1.0) for v in npce_values]))
        results["GPCI"] = round(gpci, 6)
        results["PCS"]  = round(pcs,  6)
        logger.info("[M-6] GPCI=%.6f | PCS=%.6f (K=%d índices)", gpci, pcs, K)
    else:
        results["GPCI"] = np.nan
        results["PCS"]  = np.nan

    return results


def compute_correlation_by_class(df_syn: pd.DataFrame,
                                 df_test: pd.DataFrame,
                                 logger: logging.Logger = log,
                                 ) -> Dict[str, float]:
    """
    [M-7] Correlação I_γ × Ra_eq por classe material.

    Para cada classe presente em df_test, compara ρ(IG, Raeq) real
    com ρ(IG, Raeq) sintético. Flag se Δρ > 0.05.

    df_syn não contém coluna Material (modelos não-condicionais);
    usamos as classes do df_test como referência de distribuição.
    """
    results: Dict[str, float] = {}
    if "IG" not in df_test.columns or "Raeq" not in df_test.columns:
        return results
    if "IG" not in df_syn.columns or "Raeq" not in df_syn.columns:
        return results

    # Correlação global (Grupo A não tem classes nas amostras sintéticas)
    rho_real, _   = pearsonr(df_test["IG"].values, df_test["Raeq"].values)
    rho_syn,  _   = pearsonr(df_syn["IG"].values,  df_syn["Raeq"].values)
    delta_rho     = abs(rho_real - rho_syn)
    flag          = delta_rho > DELTA_RHO_THRESHOLD

    results["rho_IG_Raeq_real"] = round(float(rho_real), 4)
    results["rho_IG_Raeq_syn"]  = round(float(rho_syn),  4)
    results["delta_rho_IG_Raeq"] = round(float(delta_rho), 4)

    logger.info("[M-7] Corr(I_γ, Ra_eq) | real=%.4f | sint=%.4f | "
                "Δρ=%.4f [%s]",
                rho_real, rho_syn, delta_rho,
                "FLAG physical noise injection" if flag else "OK")

    # Correlação por classe (usando df_test como referência)
    if "Material" in df_test.columns:
        logger.info("[M-7] Correlação por classe (referência real):")
        for cls in sorted(df_test["Material"].unique()):
            sub = df_test[df_test["Material"] == cls]
            if len(sub) < 3:
                logger.debug("  %-20s n=%d — insuficiente para correlação.",
                             cls, len(sub))
                continue
            rho_cls, _ = pearsonr(sub["IG"].values, sub["Raeq"].values)
            results[f"rho_IG_Raeq_real_{cls}"] = round(float(rho_cls), 4)
            logger.info("  %-20s rho_real=%.4f", cls, rho_cls)

    return results

# ════════════════════════════════════════════════════════════════════════════
# MMD²  [M-10]
# ════════════════════════════════════════════════════════════════════════════

def _mmd_sigma(X: np.ndarray, Y: np.ndarray) -> float:
    """
    [M-10] Bandwidth pela median heuristic com i≠j.

    σ = sqrt( median{||zi-zj||² : i≠j} / 2 )

    A condição i≠j é essencial para evitar colapso do σ em regimes de
    pequena amostra (N=109). Sem ela, as distâncias zero da diagonal
    reduzem a mediana artificialmente, saturando o kernel → MMD²≈0.
    """
    Z  = np.vstack([X, Y])
    d2 = cdist(Z, Z, "sqeuclidean")           # shape (n+m, n+m)
    np.fill_diagonal(d2, np.nan)              # exclui diagonal (i=j)
    med   = np.nanmedian(d2)
    sigma = float(np.sqrt(max(med, 1e-6) / 2.0))
    return sigma


def mmd_rbf(X: np.ndarray, Y: np.ndarray,
            logger: logging.Logger = log) -> float:
    """
    [M-10] MMD² com estimador U-statistic não-viesado (Gretton 2012).

    Valores levemente negativos são esperados quando P_real ≈ P_syn
    (variância do estimador). Clipamos para 0 na apresentação tabular,
    preservando o valor signed para diagnóstico.
    """
    n, m  = len(X), len(Y)
    sigma = _mmd_sigma(X, Y)
    gamma = 1.0 / (2.0 * sigma ** 2)

    Kxx = np.exp(-cdist(X, X, "sqeuclidean") * gamma)
    Kyy = np.exp(-cdist(Y, Y, "sqeuclidean") * gamma)
    Kxy = np.exp(-cdist(X, Y, "sqeuclidean") * gamma)

    # U-statistic: diagonal excluída em Kxx e Kyy
    np.fill_diagonal(Kxx, 0.0)
    np.fill_diagonal(Kyy, 0.0)

    term_xx = Kxx.sum() / max(n * (n - 1), 1)
    term_yy = Kyy.sum() / max(m * (m - 1), 1)
    term_xy = Kxy.mean()
    mmd2_raw = term_xx + term_yy - 2.0 * term_xy

    logger.debug("[M-10] MMD² | σ=%.4f | E[Kxx]=%.6f | E[Kyy]=%.6f | "
                 "E[Kxy]=%.6f | raw=%.6f | clipped=%.6f",
                 sigma, term_xx, term_yy, term_xy,
                 mmd2_raw, max(mmd2_raw, 0.0))

    if mmd2_raw < -0.01:
        logger.warning("[M-10] MMD² muito negativo (%.6f) — verifique σ e N.",
                       mmd2_raw)

    return float(max(mmd2_raw, 0.0))   # clipped para tabela [M-10]


def mmd_sanity_check(X_real: np.ndarray,
                     logger: logging.Logger = log) -> None:
    """
    Teste de sanidade do MMD²:
      MMD²(real, real) ≈ 0
      MMD²(real, ruído×10) >> 0
    """
    mmd_self  = mmd_rbf(X_real[:50], X_real[:50], logger)
    noise     = np.random.randn(*X_real[:50].shape) * 10
    mmd_noise = mmd_rbf(X_real[:50], noise, logger)

    logger.info("Sanidade MMD² | (real,real)=%.6f (≈0) | "
                "(real,ruído×10)=%.6f (>>0)",
                mmd_self, mmd_noise)

    if mmd_self > 0.01:
        logger.warning("MMD²(real,real)>0.01 — possível bug.")
    if mmd_noise < 0.01:
        logger.warning("MMD²(real,ruído)<0.01 — σ pode estar colapsando.")

# ════════════════════════════════════════════════════════════════════════════
# ARQUITETURAS WGAN-GP
# ════════════════════════════════════════════════════════════════════════════

class WGenerator(nn.Module):
    """Generator MLP com LayerNorm."""
    def __init__(self, latent_dim: int, out_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden),     nn.LayerNorm(hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden),     nn.LayerNorm(hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, out_dim),clear

        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class WCritic(nn.Module):
    """Crítico MLP SEM BatchNorm — obrigatório no WGAN-GP."""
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


def gradient_penalty(C: WCritic, real: torch.Tensor, fake: torch.Tensor,
                     device: torch.device, lambda_gp: float) -> torch.Tensor:
    """Gradient Penalty — Gulrajani et al. 2017, Eq. 3."""
    n    = min(real.size(0), fake.size(0))
    real, fake = real[:n], fake[:n]
    eps  = torch.rand(n, 1, device=device)
    x_hat = (eps * real + (1.0 - eps) * fake).requires_grad_(True)
    c_hat = C(x_hat)
    grads = torch.autograd.grad(
        outputs=c_hat, inputs=x_hat,
        grad_outputs=torch.ones_like(c_hat),
        create_graph=True, retain_graph=True, only_inputs=True,
    )[0]
    return lambda_gp * ((grads.reshape(n, -1).norm(2, dim=1) - 1.0) ** 2).mean()

# ════════════════════════════════════════════════════════════════════════════
# EARLY STOPPING
# ════════════════════════════════════════════════════════════════════════════

@dataclass
class EarlyStopper:
    """
    Monitora MMD²_val (menor = melhor) e sinaliza parada quando não há
    melhoria por `patience` verificações consecutivas.
    """
    patience  : int   = 10
    min_delta : float = 1e-4
    warmup    : int   = 5

    best_score        : float  = field(default=float("inf"), init=False)
    best_state        : object = field(default=None,         init=False)
    checks_no_improve : int    = field(default=0,            init=False)
    n_checks          : int    = field(default=0,            init=False)
    best_check        : int    = field(default=0,            init=False)

    def step(self, score: float, state: object = None) -> bool:
        self.n_checks += 1
        if score < self.best_score - self.min_delta:
            self.best_score        = score
            self.best_check        = self.n_checks
            self.best_state        = state
            self.checks_no_improve = 0
        else:
            self.checks_no_improve += 1
        if self.n_checks <= self.warmup:
            return False
        return self.checks_no_improve >= self.patience

    def summary(self) -> str:
        return (f"best={self.best_score:.6f}(ck{self.best_check}) "
                f"no_improve={self.checks_no_improve}/{self.patience}")


def _eval_mmd_val(df_val: pd.DataFrame, qt: QuantileTransformer,
                  n_samples: int, logger: logging.Logger,
                  synth=None, G=None, latent_dim: int = 64,
                  device=None) -> float:
    """Gera amostras e calcula MMD²_val para early stopping."""
    try:
        if G is not None:
            G.eval()
            with torch.no_grad():
                z    = torch.randn(n_samples, latent_dim, device=device)
                fake = G(z).cpu().numpy()
            G.train()
            df_s = inverse_and_clip(fake, qt)
        else:
            df_s = synth.sample(n_samples)
            for col in CONTINUOUS_COLS:
                if col in df_s.columns:
                    df_s[col] = np.clip(df_s[col], 0.0, None)
        nm = min(len(df_val), len(df_s), 200)
        return mmd_rbf(
            drop_material(df_val)[CONTINUOUS_COLS].values[:nm].astype(float),
            df_s[CONTINUOUS_COLS].values[:nm].astype(float),
            logger,
        )
    except Exception as exc:
        logger.warning("_eval_mmd_val falhou: %s", exc)
        return float("inf")

# ════════════════════════════════════════════════════════════════════════════
# SCHEDULED NOISE INJECTION (SNI)  [M-8]
# ════════════════════════════════════════════════════════════════════════════

def apply_sni(X: np.ndarray, epoch: int, total_epochs: int,
              phi: float = 0.80, sigma_eta: float = 0.05,
              logger: logging.Logger = log) -> np.ndarray:
    """
    [M-8] Scheduled Noise Injection (SNI) — Seção 3.5.

    Fase de estabilização (0 ≤ t < φ·E): usa X sem perturbação.
    Fase de generalização  (φ·E ≤ t ≤ E): injeta η ~ N(0, σ_η).

    A perturbação 'agita' a trajetória de otimização, forçando a
    transição de mínimos agudos (overfitting) para regiões mais planas
    da loss landscape — associadas a melhor generalização (Izmailov 2018).

    Parâmetros
    ----------
    X           : batch de treino normalizado (shape: bs × d)
    epoch       : época atual (1-indexed)
    total_epochs: total de épocas planejadas
    phi         : fração de épocas de estabilização (padrão: 0.80)
    sigma_eta   : desvio padrão do ruído gaussiano (padrão: 0.05)
    """
    threshold = int(phi * total_epochs)
    if epoch <= threshold:
        return X   # Fase de estabilização — sem perturbação
    # Fase de generalização — injeta ruído isotrópico
    eta = np.random.normal(0.0, sigma_eta, X.shape).astype(np.float32)
    X_perturbed = X + eta
    if epoch == threshold + 1:
        logger.info("[M-8] SNI ativado na época %d (φ=%.0f%%, σ_η=%.4f)",
                    epoch, phi * 100, sigma_eta)
    return X_perturbed

# ════════════════════════════════════════════════════════════════════════════
# TREINAMENTO — CTGAN  [M-8 blocos + early stopping]
# ════════════════════════════════════════════════════════════════════════════

def run_ctgan(df_train_eff: pd.DataFrame,
              qt: QuantileTransformer,
              n_samples: int,
              run_dir: Path,
              epochs: int     = 4500,
              logger: logging.Logger = log,
              df_val: Optional[pd.DataFrame] = None,
              es_patience: int    = 10,
              es_min_delta: float = 1e-4,
              es_warmup: int      = 5,
              es_block: int       = 300,
              **kwargs) -> pd.DataFrame:
    """
    CTGAN com early stopping baseado em MMD²_val.

    [M-8] NOTA SOBRE SNI:
    O SDV (Synthetic Data Vault) não expõe o loop interno de treinamento
    do CTGAN, tornando impossível a injeção programada de ruído (SNI)
    conforme descrito na Seção 3.5 do artigo.

    A regularização do CTGAN ocorre via:
      - Conditional generator (pac=1, que reduz o viés de condicionamento)
      - Dropout interno (não configurável via API pública)
      - Early stopping baseado em MMD²_val (implementado abaixo)

    Para o Grupo A (não-condicional), esta limitação é aceitável pois
    o CTGAN opera sem o vetor condicional, mas ainda assim não há
    controle sobre o ruído de treinamento.

    O SNI completo está implementado APENAS no WGAN-GP (run_wgan_gp).

    Referência: SDV documentation - https://docs.sdv.dev/
    """

    assert SDV_OK, "SDV não instalado."
    logger.info("=" * 62)
    logger.info("CTGAN | épocas_máx=%d | bloco=%d | patience=%d",
                epochs, es_block, es_patience)

    if df_val is None:
        df_train_eff, df_val = split_train_val(df_train_eff, logger=logger)
        logger.warning("CTGAN: df_val criado internamente.")

    df_num = drop_material(df_train_eff)
    meta = SingleTableMetadata()
    meta.detect_from_dataframe(df_num)

    batch_size          = int(kwargs.get("batch_size", 32))
    generator_dim       = kwargs.get("generator_dim", (256, 256))
    discriminator_dim   = kwargs.get("discriminator_dim", (256, 256))
    generator_lr        = float(kwargs.get("generator_lr", 2e-4))
    discriminator_lr    = float(kwargs.get("discriminator_lr", 2e-4))
    discriminator_steps = int(kwargs.get("discriminator_steps", 2))
    pac                 = int(kwargs.get("pac", 1))
    enable_gpu          = torch.cuda.is_available()

    batch_size = max(2, min(batch_size, len(df_num)))
    if batch_size % 2 != 0:
        batch_size -= 1
    batch_size = max(batch_size, 2)

    logger.debug("Params CTGAN: bs=%d gen=%s disc=%s gen_lr=%.1e "
                 "disc_lr=%.1e steps=%d pac=%d gpu=%s",
                 batch_size, generator_dim, discriminator_dim,
                 generator_lr, discriminator_lr,
                 discriminator_steps, pac, enable_gpu)

    es         = EarlyStopper(patience=es_patience,
                              min_delta=es_min_delta,
                              warmup=es_warmup)
    n_blocos   = max(1, epochs // es_block)
    ep_total   = 0
    last_synth = None
    t0         = time.time()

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
        ep_total  += ep_bloco
        last_synth = synth
        mmd2 = _eval_mmd_val(df_val, qt, min(len(df_val), 100),
                              logger, synth=synth)
        logger.info("CTGAN bloco %2d/%d | épocas=%d | MMD²_val=%.6f | %s",
                    bloco, n_blocos, ep_total, mmd2, es.summary())
        if es.step(mmd2, deepcopy(synth)):
            logger.info("CTGAN early stopping no bloco %d", bloco)
            break

    best = es.best_state if es.best_state is not None else last_synth
    logger.info("CTGAN | %.1f s | épocas=%d | melhor MMD²_val=%.6f (bloco %d)",
                time.time() - t0, ep_total, es.best_score, es.best_check)

    mp = run_dir / "modelos" / "ctgan.pkl"
    mp.parent.mkdir(parents=True, exist_ok=True)
    best.save(str(mp))
    logger.info("CTGAN salvo: %s", mp)

    df_syn = best.sample(n_samples)[CONTINUOUS_COLS]
    for col in CONTINUOUS_COLS:
        df_syn[col] = np.clip(df_syn[col], 0.0, None)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("CTGAN gerou %d amostras sintéticas.", len(df_syn))
    return df_syn

# ════════════════════════════════════════════════════════════════════════════
# TREINAMENTO — TVAE  [M-8 blocos + early stopping]
# ════════════════════════════════════════════════════════════════════════════

def run_tvae(df_train_eff: pd.DataFrame,
             qt: QuantileTransformer,
             n_samples: int,
             run_dir: Path,
             epochs: int     = 5500,
             logger: logging.Logger = log,
             df_val: Optional[pd.DataFrame] = None,
             es_patience: int    = 10,
             es_min_delta: float = 1e-4,
             es_warmup: int      = 5,
             es_block: int       = 300,
             **kwargs) -> pd.DataFrame:
    """
        TVAE com early stopping baseado em MMD²_val.

        [M-8] NOTA SOBRE SNI:
        Assim como no CTGAN, o TVAE do SDV não expõe o loop interno de
        treinamento. A Scheduled Noise Injection (Seção 3.5) NÃO pode ser
        aplicada a este modelo.

        O TVAE utiliza regularização via:
          - L2 regularization (parâmetro l2scale)
          - Variational lower bound com KL annealing (interno)
          - Early stopping via MMD²_val (implementado abaixo)

        Para experimentos que exigem SNI, utilize WGAN-GP.
    """
    assert SDV_OK, "SDV não instalado."
    logger.info("=" * 62)
    logger.info("TVAE | épocas_máx=%d | bloco=%d | patience=%d",
                epochs, es_block, es_patience)

    if df_val is None:
        df_train_eff, df_val = split_train_val(df_train_eff, logger=logger)
        logger.warning("TVAE: df_val criado internamente.")

    df_num = drop_material(df_train_eff)
    meta = SingleTableMetadata()
    meta.detect_from_dataframe(df_num)

    compress_dims   = kwargs.get("compress_dims",   (64, 32))
    decompress_dims = kwargs.get("decompress_dims", (32, 64))
    embedding_dim   = int(kwargs.get("embedding_dim", 32))
    l2scale         = float(kwargs.get("l2scale", 1e-3))
    enable_gpu      = torch.cuda.is_available()

    logger.debug("Params TVAE: compress=%s decompress=%s emb=%d l2=%.1e gpu=%s",
                 compress_dims, decompress_dims, embedding_dim, l2scale, enable_gpu)

    es         = EarlyStopper(patience=es_patience,
                              min_delta=es_min_delta,
                              warmup=es_warmup)
    n_blocos   = max(1, epochs // es_block)
    ep_total   = 0
    last_synth = None
    t0         = time.time()

    for bloco in range(1, n_blocos + 1):
        ep_bloco = min(es_block, epochs - ep_total)
        if ep_bloco <= 0:
            break
        synth = TVAESynthesizer(
            meta, epochs=ep_bloco, batch_size=32,
            compress_dims=compress_dims,
            decompress_dims=decompress_dims,
            embedding_dim=embedding_dim,
            l2scale=l2scale,
            verbose=False, enable_gpu=enable_gpu,
        )
        synth.fit(df_num)
        ep_total  += ep_bloco
        last_synth = synth
        mmd2 = _eval_mmd_val(df_val, qt, min(len(df_val), 100),
                              logger, synth=synth)
        logger.info("TVAE  bloco %2d/%d | épocas=%d | MMD²_val=%.6f | %s",
                    bloco, n_blocos, ep_total, mmd2, es.summary())
        if es.step(mmd2, deepcopy(synth)):
            logger.info("TVAE early stopping no bloco %d", bloco)
            break

    best = es.best_state if es.best_state is not None else last_synth
    logger.info("TVAE | %.1f s | épocas=%d | melhor MMD²_val=%.6f (bloco %d)",
                time.time() - t0, ep_total, es.best_score, es.best_check)

    try:
        lv = best.get_loss_values()
        if lv is not None and len(lv) > 0:
            _plot_tvae_loss(lv, embedding_dim, run_dir, logger)
    except Exception as exc:
        logger.debug("Loss TVAE não disponível: %s", exc)

    mp = run_dir / "modelos" / "tvae.pkl"
    mp.parent.mkdir(parents=True, exist_ok=True)
    best.save(str(mp))
    logger.info("TVAE salvo: %s", mp)

    df_syn = best.sample(n_samples)[CONTINUOUS_COLS]
    for col in CONTINUOUS_COLS:
        df_syn[col] = np.clip(df_syn[col], 0.0, None)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("TVAE gerou %d amostras sintéticas.", len(df_syn))
    return df_syn

# ════════════════════════════════════════════════════════════════════════════
# TREINAMENTO — WGAN-GP  [M-8 SNI + early stopping]
# ════════════════════════════════════════════════════════════════════════════

def run_wgan_gp(df_train_eff: pd.DataFrame,
                qt: QuantileTransformer,
                n_samples: int,
                run_dir: Path,
                epochs: int        = 2000,
                latent_dim: int    = 64,
                hidden: int        = 256,
                lambda_gp: float   = 20.0,
                n_critic: int      = 5,
                lr: float          = 2e-4,
                batch_size: int    = 16,
                log_interval: int  = 200,
                sni_phi: float     = 0.80,
                sni_sigma: float   = 0.05,
                df_val: Optional[pd.DataFrame] = None,
                es_patience: int        = 15,
                es_min_delta: float     = 1e-4,
                es_warmup: int          = 5,
                es_check_interval: int  = 100,
                logger: logging.Logger  = log) -> pd.DataFrame:
    """
    WGAN-GP com Scheduled Noise Injection (SNI) [M-8] e early stopping
    baseado em MMD²_val [M-12].

    SNI (Seção 3.5)
    ---------------
    Fase 1 — Estabilização (0 ≤ t < φ·E):
        Treina com X_norm puro. O gerador captura a geometria fundamental
        do manifold radiológico.
    Fase 2 — Generalização (φ·E ≤ t ≤ E):
        Injeta η ~ N(0, σ_η) em cada batch de treino. A perturbação
        força a transição de mínimos agudos para regiões mais planas,
        reduzindo overfitting ao D_train pequeno.
    """
    logger.info("=" * 62)
    logger.info("WGAN-GP | épocas=%d | SNI φ=%.0f%% σ=%.4f | "
                "ES check=%d patience=%d",
                epochs, sni_phi * 100, sni_sigma,
                es_check_interval, es_patience)
    logger.debug("Params: latent=%d hidden=%d λ=%.1f n_critic=%d "
                 "lr=%.1e bs=%d",
                 latent_dim, hidden, lambda_gp, n_critic, lr, batch_size)

    if df_val is None:
        df_train_eff, df_val = split_train_val(df_train_eff, logger=logger)
        logger.warning("WGAN-GP: df_val criado internamente.")

    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Dispositivo: %s", device)

    X_norm   = transform(df_train_eff, qt)
    data_dim = X_norm.shape[1]
    logger.debug("X_norm | min=%.3f max=%.3f mean=%.3f std=%.3f",
                 X_norm.min(), X_norm.max(), X_norm.mean(), X_norm.std())

    bs = max(2, min(batch_size, len(df_train_eff)))
    if bs % 2 != 0:
        bs -= 1
    bs = max(bs, 2)

    loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_norm)),
        batch_size=bs, shuffle=True, drop_last=False,
        pin_memory=device.type == "cuda",
    )
    logger.debug("DataLoader: bs=%d n_batches=%d", bs, len(loader))

    G    = WGenerator(latent_dim, data_dim, hidden).to(device)
    C    = WCritic(data_dim, hidden).to(device)
    optG = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.9))
    optC = torch.optim.Adam(C.parameters(), lr=lr, betas=(0.5, 0.9))

    schedulerG = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optG, mode="min", factor=0.8, patience=400, min_lr=1e-7)
    schedulerC = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optC, mode="min", factor=0.8, patience=400, min_lr=1e-7)

    hist: Dict[str, List] = {
        "epoch":         [], "w_dist":       [], "gp":          [],
        "loss_G":        [], "loss_C":        [],
        "mmd_val":       [], "mmd_val_epoch": [],
        "sni_active":    [],
    }

    es = EarlyStopper(patience=es_patience,
                      min_delta=es_min_delta,
                      warmup=es_warmup)
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        eW, eGP, eG, eC = [], [], [], []

        for (xb,) in loader:
            xb_np = xb.numpy()

            # [M-8] SNI — aplica ruído na fase de generalização
            xb_np = apply_sni(xb_np, epoch, epochs,
                               phi=sni_phi, sigma_eta=sni_sigma,
                               logger=logger)
            xb = torch.FloatTensor(xb_np).to(device)
            n  = xb.size(0)

            # Treina Crítico
            for _ in range(n_critic):
                z    = torch.randn(n, latent_dim, device=device)
                fake = G(z).detach()
                gp   = gradient_penalty(C, xb, fake, device, lambda_gp)
                dr   = C(xb).mean()
                df_  = C(fake).mean()
                lC   = df_ - dr + gp
                optC.zero_grad(); lC.backward()
                torch.nn.utils.clip_grad_norm_(C.parameters(), max_norm=1.0)
                optC.step()
                eW.append((dr - df_).item())
                eGP.append(gp.item())
                eC.append(lC.item())

            # Treina Generator
            z    = torch.randn(n, latent_dim, device=device)
            fake = G(z)
            lG   = -C(fake).mean()
            optG.zero_grad(); lG.backward()
            torch.nn.utils.clip_grad_norm_(G.parameters(), max_norm=1.0)
            optG.step()
            eG.append(lG.item())

        mean_w  = float(np.mean(eW))
        mean_gp = float(np.mean(eGP))
        mean_lG = float(np.mean(eG))
        mean_lC = float(np.mean(eC))
        sni_on  = epoch >= int(sni_phi * epochs)

        hist["epoch"].append(epoch)
        hist["w_dist"].append(mean_w)
        hist["gp"].append(mean_gp)
        hist["loss_G"].append(mean_lG)
        hist["loss_C"].append(mean_lC)
        hist["sni_active"].append(int(sni_on))

        schedulerG.step(mean_lG)
        schedulerC.step(mean_lC)

        if epoch % log_interval == 0:
            gp_ok = "✓" if 8.0 < mean_gp < 12.0 else "⚠"
            logger.info("Epoch %4d/%d | W=%+.4f | GP=%.4f%s | "
                        "lG=%+.4f | SNI=%s | lr=%.1e",
                        epoch, epochs, mean_w, mean_gp, gp_ok,
                        mean_lG, "ON" if sni_on else "off",
                        optG.param_groups[0]["lr"])

        # Early stopping via MMD²_val
        if epoch % es_check_interval == 0:
            mmd2_val = _eval_mmd_val(
                df_val, qt, min(len(df_val), 100), logger,
                G=G, latent_dim=latent_dim, device=device,
            )
            hist["mmd_val"].append(mmd2_val)
            hist["mmd_val_epoch"].append(epoch)
            logger.info("Epoch %4d | MMD²_val=%.6f | %s",
                        epoch, mmd2_val, es.summary())
            if es.step(mmd2_val, deepcopy(G.state_dict())):
                logger.info("WGAN-GP early stopping na época %d", epoch)
                break

    elapsed = time.time() - t0
    logger.info("WGAN-GP | %.1f s | épocas=%d | melhor MMD²_val=%.6f (ck %d)",
                elapsed, len(hist["epoch"]), es.best_score, es.best_check)

    if es.best_state is not None:
        G.load_state_dict(es.best_state)
        logger.info("Melhor Generator restaurado (check %d).", es.best_check)

    # Salva modelo e QT
    mdir = run_dir / "modelos"
    mdir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict":    G.state_dict(),
        "latent_dim":    latent_dim, "hidden": hidden, "data_dim": data_dim,
        "cols":          CONTINUOUS_COLS,
        "best_mmd2_val": es.best_score, "best_check": es.best_check,
        "sni_phi":       sni_phi,       "sni_sigma":  sni_sigma,
    }, mdir / "wgan_gp_generator_best.pt")
    joblib.dump(qt, mdir / "wgan_gp_qt.pkl")
    logger.info("WGAN-GP salvo: %s", mdir)

    _plot_wgan_loss(hist, run_dir / "wgan_gp_loss.png", logger)

    G.eval()
    with torch.no_grad():
        #
        z = torch.randn(n_samples, latent_dim, device=device)
        fake_raw = G(z).cpu().numpy()  # ← ANTES do clipping

        # [M-3] Calcula BVR nos valores raw (pré-clipping)
        bvr_results = compute_bvr(fake_raw, logger)

        # Aplica clipping e inverse transform
        df_syn = inverse_and_clip(fake_raw, qt)

    # Armazena BVR nos metadados (opcional: salvar em arquivo)
    bvr_path = run_dir / "bvr_results.json"
    with open(bvr_path, "w") as f:
        json.dump(bvr_results, f, indent=2)
    logger.info("[M-3] BVR salvo: %s", bvr_path)


    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("WGAN-GP gerou %d amostras sintéticas.", len(df_syn))
    return df_syn

# ════════════════════════════════════════════════════════════════════════════
# AVALIAÇÃO COMPLETA  [M-3][M-4][M-6][M-7][M-10][M-11]
# ════════════════════════════════════════════════════════════════════════════

def evaluate(df_train_eff: pd.DataFrame,
             df_test: pd.DataFrame,
             df_syn: pd.DataFrame,
             model_name: str,
             fr: float = FR_DEFAULT,
             logger: logging.Logger = log,
             run_dir: Optional[Path] = None) -> dict:
    """
    Avaliação multidimensional — Seção 3.4 do artigo.

    Dimensões:
      A. Marginal fidelity   : KS, W1, Δμ%, Δσ%
      B. Multivariate        : MMD² [M-10], Frobenius, R²(Corr)
      C. Physical fidelity   : BVR [M-3], PCE/nPCE/GPCI/PCS [M-4–M-6],
                               Correlação I_γ×Ra_eq [M-7]
      D. ML-Efficacy (TSTR)  : GBM → I_γ; prioriza RMSE [M-11]

    df_test : holdout — nunca visto pelos geradores.
    df_train_eff : usado somente para normalização (nPCE) e TRTS.
    """
    logger.info("─" * 64)
    logger.info("AVALIAÇÃO — %-10s | test=%d | syn=%d",
                model_name, len(df_test), len(df_syn))

    cols = [c for c in CONTINUOUS_COLS
            if c in df_test.columns and c in df_syn.columns]
    res: dict = {"model": model_name}

    # ── A. Marginal fidelity ─────────────────────────────────────────────
    logger.info("[A] Marginal fidelity:")
    ks_r, w1_r, mu_r, sd_r = {}, {}, {}, {}
    for col in cols:
        r = drop_material(df_test)[col].dropna().values.astype(float)
        s = df_syn[col].dropna().values.astype(float)
        D, p  = ks_2samp(r, s)
        w1    = wasserstein_distance(r, s)
        dmu   = abs(r.mean() - s.mean()) / (abs(r.mean()) + 1e-9) * 100
        dsd   = abs(r.std()  - s.std())  / (abs(r.std())  + 1e-9) * 100
        ok    = "PASS" if p > 0.05 else "FAIL"
        logger.info("  %-8s KS=%.4f(p=%.3f)[%s] W1=%8.3f Δμ=%5.1f%% Δσ=%5.1f%%",
                    col, D, p, ok, w1, dmu, dsd)
        ks_r[col] = {"D": round(D,4), "p": round(p,4)}
        w1_r[col] = round(w1,4)
        mu_r[col] = round(dmu,2)
        sd_r[col] = round(dsd,2)

    ks_pass = sum(v["p"] > 0.05 for v in ks_r.values()) / len(ks_r) * 100
    res.update({
        "ks": ks_r, "w1": w1_r, "mean_err": mu_r, "std_err": sd_r,
        "ks_mean":     round(float(np.mean([v["D"] for v in ks_r.values()])), 4),
        "w1_mean":     round(float(np.mean(list(w1_r.values()))), 4),
        "ks_pass_pct": round(ks_pass, 1),
    })

    # ── B. Multivariate structure ────────────────────────────────────────
    logger.info("[B] Multivariate structure:")
    nm  = min(300, len(df_test), len(df_syn))
    X_r = drop_material(df_test)[cols].values[:nm].astype(float)
    X_s = df_syn[cols].values[:nm].astype(float)
    mmd_sanity_check(X_r, logger)
    mmd2 = mmd_rbf(X_r, X_s, logger)
    Cr   = drop_material(df_test)[cols].corr().values
    Cs   = df_syn[cols].corr().values
    frob = float(np.linalg.norm(Cr - Cs, "fro"))
    r2c  = float(np.corrcoef(Cr.flatten(), Cs.flatten())[0, 1] ** 2)
    logger.info("  MMD²=%.6f | Frob=%.4f | R²(Corr)=%.4f",
                mmd2, frob, r2c)
    res.update({"mmd": round(mmd2,6), "frob_corr": round(frob,4),
                "r2_corr": round(r2c,4)})

    # ── C. Physical fidelity ─────────────────────────────────────────────
    logger.info("[C] Physical fidelity:")

    # C.1 BVR [M-3]
    # NOTA: O BVR PRÉ-CLIPPING é calculado dentro de cada run_*()
    # e salvo em arquivos separados (bvr_results.json).
    # Aqui registramos apenas o status do clipping aplicado.
    bvr_approx = {col: float(np.mean(df_syn[col].values < 0))
                  for col in cols}
    res["bvr_pos_clipping"] = bvr_approx

    # Verifica se há arquivo BVR da run
    bvr_file = Path(run_dir) / "bvr_results.json" if 'run_dir' in locals() else None
    if bvr_file and bvr_file.exists():
        with open(bvr_file, "r") as f:
            bvr_pre = json.load(f)
        res["bvr_pre_clipping"] = bvr_pre
        bvr_flagged = [c for c, v in bvr_pre.items() if v > BVR_THRESHOLD]
        if bvr_flagged:
            logger.warning("[M-3] BVR pré-clipping > %.0f%% em: %s",
                           BVR_THRESHOLD * 100, bvr_flagged)
        else:
            logger.info("[M-3] BVR pré-clipping OK: todas abaixo de %.0f%%",
                        BVR_THRESHOLD * 100)
    else:
        logger.info("  BVR (pós-clipping): todos ≥0. BVR pré-clipping não disponível.")

    # C.2 PCE / nPCE / GPCI / PCS [M-4][M-5][M-6]
    pce_res = compute_pce(df_syn, df_train_eff, fr=fr, logger=logger)
    res.update(pce_res)

    # C.3 Ra/Th ratio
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

    # ── D. ML-Efficacy (TSTR)  [M-11] ───────────────────────────────────
    logger.info("[D] ML-Efficacy (TSTR, target=I_γ):")
    target = "IG"
    feats  = [c for c in cols if c != target]

    if target in df_syn.columns and target in drop_material(df_test).columns:
        gbm = GradientBoostingRegressor(
            n_estimators=200, max_depth=4,
            learning_rate=0.05, random_state=SEED,
        )
        # TSTR: treina em sintético → testa em df_test (holdout)
        gbm.fit(df_syn[feats], df_syn[target])
        yp        = gbm.predict(drop_material(df_test)[feats])
        r2_tstr   = float(r2_score(drop_material(df_test)[target], yp))
        rmse_tstr = float(mean_squared_error(drop_material(df_test)[target],
                                             yp) ** 0.5)
        # TRTS: treina em real → testa em sintético (baseline)
        gbm.fit(drop_material(df_train_eff)[feats],
                drop_material(df_train_eff)[target])
        r2_trts = float(r2_score(df_syn[target],
                                 gbm.predict(df_syn[feats])))

        # [M-11] Prioriza RMSE — R² pode ser alto mesmo com ruído físico
        logger.info("  TSTR R²=%.4f | RMSE=%.6f (PRIORITÁRIO) | TRTS R²=%.4f",
                    r2_tstr, rmse_tstr, r2_trts)
        logger.info("  Interpretação RMSE: %s",
                    "OK — baixo ruído físico" if rmse_tstr < 0.05
                    else "AVISO — possível ruído físico injection")
        res.update({"tstr_r2":   round(r2_tstr, 4),
                    "tstr_rmse": round(rmse_tstr, 6),
                    "trts_r2":   round(r2_trts, 4)})

    # Discriminator AUC
    X_d = np.vstack([drop_material(df_test)[cols].values.astype(float),
                     df_syn[cols].values.astype(float)])
    y_d = np.array([0] * len(df_test) + [1] * len(df_syn))
    cv  = min(5, len(df_test) // 3)
    if cv >= 2:
        auc = float(cross_val_score(
            RandomForestClassifier(100, random_state=SEED),
            X_d, y_d,
            cv=StratifiedKFold(cv, shuffle=True, random_state=SEED),
            scoring="roc_auc").mean())
        status = "indistinguível" if auc < 0.65 else "separável"
        logger.info("  Discriminator AUC=%.4f [%s]", auc, status)
        res["discriminator_auc"] = round(auc, 4)

    return res

# ════════════════════════════════════════════════════════════════════════════
# CONDITIONING PREMIUM  [M-9]
# ════════════════════════════════════════════════════════════════════════════

def compute_conditioning_premium(pcs_group_a: float,
                                 pcs_group_b: float,
                                 logger: logging.Logger = log) -> float:
    """
    [M-9] CP = (PCS_B − PCS_A) / PCS_A   (Seção 3.6)

    CP > 0 : condicionamento melhora a fidelidade física.
    CP < 0 : conditioning penalty — overhead de label prejudica o modelo.
    CP = 0 : nenhum ganho do condicionamento.
    """
    if abs(pcs_group_a) < 1e-9:
        logger.warning("[M-9] PCS_Group_A ≈ 0 — CP indefinido.")
        return float("nan")
    cp = (pcs_group_b - pcs_group_a) / pcs_group_a
    logger.info("[M-9] Conditioning Premium | PCS_A=%.4f | PCS_B=%.4f | CP=%.4f",
                pcs_group_a, pcs_group_b, cp)
    if cp > 0:
        logger.info("  → CP > 0: condicionamento melhora fidelidade física.")
    else:
        logger.warning("  → CP < 0: conditioning penalty — "
                       "labels insuficientes para C=%d classes com N=%d.",
                       7, 109)
    return round(cp, 4)

# ════════════════════════════════════════════════════════════════════════════
# VISUALIZAÇÕES
# ════════════════════════════════════════════════════════════════════════════

def _save_fig(fig, path: Path, logger=log) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Plot: %s", path)


def _plot_tvae_loss(loss_df, emb_dim, run_dir, logger) -> None:
    num_cols = loss_df.select_dtypes(include=[np.number]).columns
    if len(num_cols) == 0:
        return
    col    = num_cols[0]
    window = max(5, len(loss_df) // 20)
    smooth = loss_df[col].rolling(window=window, min_periods=1).mean()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(loss_df[col].values, color="#2176ae", lw=1.2)
    axes[0].set(title=f"TVAE Loss (emb={emb_dim})", xlabel="Época")
    axes[1].plot(loss_df[col].values, color="#aaa", lw=0.8, alpha=0.5,
                 label="original")
    axes[1].plot(smooth.values, color="#e05c5c", lw=2.0,
                 label=f"móvel(j={window})")
    axes[1].set(title="Tendência")
    axes[1].legend(fontsize=9)
    for ax in axes:
        ax.grid(lw=0.3, alpha=0.4); ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout()
    _save_fig(fig, run_dir / f"tvae_loss_emb{emb_dim}.png", logger)


def _plot_wgan_loss(hist: dict, path: Path, logger=log) -> None:
    """Plot de loss WGAN-GP com 4 painéis: W_dist, GP, Losses, MMD²_val + SNI."""
    if len(hist.get("epoch", [])) < 2:
        logger.warning("WGAN-GP: dados insuficientes para plot.")
        return

    has_mmd = len(hist.get("mmd_val", [])) > 0
    n_cols  = 4 if has_mmd else 3
    fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 4))
    ep = hist["epoch"]

    # Fundo colorido para marcar fase SNI
    phi_ep = int(0.80 * max(ep))
    for ax in axes:
        ax.axvspan(phi_ep, max(ep), alpha=0.08, color="#e07c2a",
                   label="SNI ativo")

    axes[0].plot(ep, hist["w_dist"], color="#2176ae", lw=1.3)
    axes[0].axhline(0, color="gray", lw=0.8, ls="--", alpha=0.6)
    axes[0].set(title="Wasserstein Distance", xlabel="Época")

    axes[1].plot(ep, hist["gp"], color="#e05c5c", lw=1.3)
    axes[1].set(title="Gradient Penalty", xlabel="Época")

    axes[2].plot(ep, hist["loss_G"], label="Generator", color="#3a9e6a", lw=1.3)
    axes[2].plot(ep, hist["loss_C"], label="Critic",    color="#e07c2a", lw=1.3)
    axes[2].set(title="Losses", xlabel="Época"); axes[2].legend(fontsize=9)

    if has_mmd:
        axes[3].plot(hist["mmd_val_epoch"], hist["mmd_val"],
                     color="#8b5cf6", lw=1.5, marker="o", ms=4)
        best_idx = int(np.argmin(hist["mmd_val"]))
        axes[3].axvline(hist["mmd_val_epoch"][best_idx],
                        color="crimson", lw=1.2, ls="--", alpha=0.8,
                        label=f"best ep.{hist['mmd_val_epoch'][best_idx]}")
        axes[3].set(title="MMD²_val (early stopping)", xlabel="Época")
        axes[3].legend(fontsize=8)

    for ax in axes:
        ax.grid(lw=0.3, alpha=0.4); ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("WGAN-GP — Curvas de Treino | Grupo A", fontsize=11)
    fig.tight_layout()
    _save_fig(fig, path, logger)


def _plot_physical_fidelity(pce_results: Dict[str, dict],
                             run_dir: Path, logger=log) -> None:
    """
    Radar plot de nPCE e barras de PCS por modelo.
    Visualiza a fidelidade física [M-4][M-6].
    """
    indices = PHYSICAL_INDICES
    models  = list(pce_results.keys())
    if not models:
        return

    # ── Barras nPCE por índice ───────────────────────────────────────────
    n_idx = len(indices)
    x     = np.arange(n_idx)
    w     = 0.8 / max(len(models), 1)
    fig, ax = plt.subplots(figsize=(12, 5))

    for i, (mname, res) in enumerate(pce_results.items()):
        vals = [res.get(f"nPCE_{k}", 0.0) for k in indices]
        offset = (i - len(models) / 2 + 0.5) * w
        ax.bar(x + offset, vals, w,
               label=mname, color=PAL_MODELS[i % len(PAL_MODELS)],
               alpha=0.82, edgecolor="white")

    ax.axhline(0.10, color="darkorange", lw=1.5, ls="--",
               label="nPCE=10% (AVISO)")
    ax.axhline(0.20, color="crimson",    lw=1.5, ls="--",
               label="nPCE=20% (ALTO)")
    ax.set_xticks(x)
    ax.set_xticklabels(indices, rotation=20, ha="right", fontsize=10)
    ax.set_ylabel("nPCE (normalizado)", fontsize=10)
    ax.set_title("Grupo A — Normalized Physical Consistency Error "
                 "por Índice e Modelo", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(axis="y", lw=0.3, alpha=0.4)
    ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout()
    _save_fig(fig, run_dir / "physical_fidelity_nPCE.png", logger)

    # ── Barras PCS e GPCI ────────────────────────────────────────────────
    pcs_vals  = [pce_results[m].get("PCS",  0) for m in models]
    gpci_vals = [pce_results[m].get("GPCI", 0) for m in models]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for i, (m, v) in enumerate(zip(models, pcs_vals)):
        axes[0].bar(i, v, color=PAL_MODELS[i % len(PAL_MODELS)], alpha=0.82)
    axes[0].set_xticks(range(len(models)))
    axes[0].set_xticklabels(models, rotation=20, ha="right")
    axes[0].set_ylim(0, 1.05); axes[0].set_ylabel("PCS")
    axes[0].set_title("Physical Consistency Score [0,1]"); axes[0].axhline(1.0, color="green", lw=1, ls="--")
    axes[0].grid(axis="y", lw=0.3, alpha=0.4); axes[0].spines[["top","right"]].set_visible(False)

    for i, (m, v) in enumerate(zip(models, gpci_vals)):
        axes[1].bar(i, v, color=PAL_MODELS[i % len(PAL_MODELS)], alpha=0.82)
    axes[1].set_xticks(range(len(models)))
    axes[1].set_xticklabels(models, rotation=20, ha="right")
    axes[1].set_ylabel("GPCI"); axes[1].set_title("Global Physical Consistency Index")
    axes[1].grid(axis="y", lw=0.3, alpha=0.4); axes[1].spines[["top","right"]].set_visible(False)

    fig.suptitle("Grupo A — GPCI e PCS por Modelo", fontsize=11)
    fig.tight_layout()
    _save_fig(fig, run_dir / "physical_fidelity_GPCI_PCS.png", logger)


def plot_all(df_test: pd.DataFrame,
             synth_dict: Dict[str, pd.DataFrame],
             run_dir: Path,
             all_results: Optional[List[dict]] = None,
             logger: logging.Logger = log) -> None:
    """Gera todas as visualizações comparativas."""
    logger.info("Gerando visualizações: %s", run_dir)

    df_test_num = drop_material(df_test)
    cols   = [c for c in CONTINUOUS_COLS if c in df_test_num.columns]
    todos  = {"Real": df_test_num, **synth_dict}
    nomes  = list(todos.keys())
    cores  = dict(zip(nomes, [PAL_REAL] + PAL_MODELS))

    # ── Violin plots ─────────────────────────────────────────────────────
    key_cols = [c for c in ["226Ra","232Th","40K","Raeq","IG","IA","IB"]
                if c in df_test_num.columns]
    fig, axes = plt.subplots(1, len(key_cols),
                             figsize=(2.8*len(key_cols), 5),
                             constrained_layout=True)
    if len(key_cols) == 1: axes = [axes]
    for ax, col in zip(axes, key_cols):
        data = [todos[n][col].dropna().values.astype(float)
                for n in nomes if col in todos[n].columns]
        parts = ax.violinplot(data, positions=range(len(nomes)),
                              showmedians=True, showextrema=True)
        for pc, nm in zip(parts["bodies"], nomes):
            pc.set_facecolor(cores[nm]); pc.set_alpha(0.70)
        ax.set_xticks(range(len(nomes)))
        ax.set_xticklabels(nomes, rotation=35, ha="right", fontsize=8)
        ax.set_title(COL_LABELS.get(col, col), fontsize=8)
        ax.grid(axis="y", lw=0.3, alpha=0.4)
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("Grupo A — Violin Plots: Real vs. Sintéticos", fontsize=11)
    _save_fig(fig, run_dir / "violins.png", logger)

    # ── Heatmaps de correlação ────────────────────────────────────────────
    n = len(synth_dict)
    if n > 0:
        fig, axes = plt.subplots(2, n, figsize=(4.8*n, 9),
                                 constrained_layout=True)
        if n == 1: axes = axes.reshape(2, 1)
        Cr = df_test_num[cols].corr().values
        for j, (nome, df_s) in enumerate(synth_dict.items()):
            c_s = [c for c in cols if c in df_s.columns]
            Cs  = df_s[c_s].corr().values
            sns.heatmap(pd.DataFrame(Cs, index=c_s, columns=c_s),
                        ax=axes[0,j], annot=True, fmt=".2f",
                        cmap="coolwarm", vmin=-1, vmax=1,
                        linewidths=0.4, annot_kws={"size":6},
                        square=True, cbar=False)
            axes[0,j].set_title(f"{nome}", fontsize=10)
            axes[0,j].tick_params(labelsize=6)
            sns.heatmap(pd.DataFrame(Cs-Cr, index=c_s, columns=c_s),
                        ax=axes[1,j], annot=True, fmt="+.2f",
                        cmap="RdBu_r", vmin=-0.5, vmax=0.5,
                        linewidths=0.4, annot_kws={"size":6},
                        square=True, cbar=(j==n-1))
            axes[1,j].set_title(f"Δ({nome}−Real)", fontsize=9)
            axes[1,j].tick_params(labelsize=6)
        fig.suptitle("Grupo A — Matrizes de Correlação e Diferença", fontsize=12)
        _save_fig(fig, run_dir / "corr_heatmaps.png", logger)

    # ── PCA ──────────────────────────────────────────────────────────────
    pca = PCA(n_components=2, random_state=SEED)
    Zr  = pca.fit_transform(df_test_num[cols].values.astype(float))
    ev  = pca.explained_variance_ratio_
    ml  = list(synth_dict.keys())
    fig, axes = plt.subplots(1, len(ml), figsize=(4.8*len(ml), 4.5),
                             constrained_layout=True)
    if len(ml) == 1: axes = [axes]
    for j, (nome, df_s) in enumerate(synth_dict.items()):
        cor = PAL_MODELS[j % len(PAL_MODELS)]
        c_s = [c for c in cols if c in df_s.columns]
        Zs  = pca.transform(df_s[c_s].values.astype(float))
        ax  = axes[j]
        ax.scatter(Zr[:,0], Zr[:,1], c=PAL_REAL, s=28, alpha=0.65,
                   label="Real", edgecolors="white", lw=0.3)
        ax.scatter(Zs[:,0], Zs[:,1], c=cor,       s=28, alpha=0.60,
                   label=nome, edgecolors="white", lw=0.3)
        ax.set(xlabel=f"PC1({ev[0]*100:.1f}%)",
               ylabel=f"PC2({ev[1]*100:.1f}%)",
               title=f"PCA — {nome}")
        ax.legend(fontsize=8)
        ax.grid(lw=0.3, alpha=0.4); ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("Grupo A — PCA: Espaço Latente 2D", fontsize=12)
    _save_fig(fig, run_dir / "pca.png", logger)

    # ── Scatter físico: Ra vs Th e IG vs Raeq ─────────────────────────────
    pares = [("226Ra","232Th"), ("IG","Raeq")]
    for cx, cy in pares:
        if cx not in df_test_num.columns or cy not in df_test_num.columns:
            continue
        fig, axes = plt.subplots(1, len(ml)+1,
                                  figsize=(4.5*(len(ml)+1), 4.2),
                                  constrained_layout=True)
        axes[0].scatter(df_test_num[cx], df_test_num[cy],
                        c=PAL_REAL, s=35, alpha=0.75,
                        edgecolors="white", lw=0.3)
        axes[0].set(xlabel=COL_LABELS.get(cx,cx),
                    ylabel=COL_LABELS.get(cy,cy), title="Real")
        axes[0].grid(lw=0.3, alpha=0.4)
        axes[0].spines[["top","right"]].set_visible(False)
        for k, (nome, df_s) in enumerate(synth_dict.items()):
            cor = PAL_MODELS[k % len(PAL_MODELS)]
            ax  = axes[k+1]
            if cx in df_s.columns and cy in df_s.columns:
                ax.scatter(df_test_num[cx], df_test_num[cy],
                           c=PAL_REAL, s=22, alpha=0.35,
                           edgecolors="white", lw=0.2, label="Real", zorder=1)
                ax.scatter(df_s[cx], df_s[cy],
                           c=cor, s=28, alpha=0.65,
                           edgecolors="white", lw=0.3, label=nome, zorder=2)
            ax.set(xlabel=COL_LABELS.get(cx,cx),
                   ylabel=COL_LABELS.get(cy,cy), title=nome)
            ax.legend(fontsize=8)
            ax.grid(lw=0.3, alpha=0.4)
            ax.spines[["top","right"]].set_visible(False)
        fig.suptitle(f"Grupo A — {cx} vs {cy}", fontsize=11)
        safe = f"scatter_{cx.replace('226','Ra').replace('232','Th')}_{cy}.png"
        _save_fig(fig, run_dir / safe, logger)

    # ── UNSCEAR box plots ─────────────────────────────────────────────────
    idx_cols = [c for c in ["Raeq","IG","IA","IB"]
                if c in df_test_num.columns]
    if idx_cols:
        fig, axes = plt.subplots(1, len(idx_cols),
                                 figsize=(4.5*len(idx_cols), 5),
                                 constrained_layout=True)
        if len(idx_cols) == 1: axes = [axes]
        for ax, col in zip(axes, idx_cols):
            dl, tl = [], []
            for nm in todos:
                if col in todos[nm].columns:
                    dl.append(todos[nm][col].dropna().values.astype(float))
                    tl.append(nm)
            bp = ax.boxplot(dl, patch_artist=True, widths=0.55,
                            medianprops={"color":"#222","lw":1.5})
            for patch, nm in zip(bp["boxes"], tl):
                patch.set_facecolor(cores.get(nm, PAL_REAL))
                patch.set_alpha(0.72)
            lim = UNSCEAR_LIMITS.get(col)
            if lim:
                ax.axhline(lim, color="crimson", lw=1.5, ls="--",
                           label=f"Limite={lim}")
                ax.legend(fontsize=8)
            ax.set_xticks(range(1, len(tl)+1))
            ax.set_xticklabels(tl, rotation=30, ha="right", fontsize=8)
            ax.set_title(COL_LABELS.get(col, col), fontsize=10)
            ax.grid(axis="y", lw=0.3, alpha=0.4)
            ax.spines[["top","right"]].set_visible(False)
        fig.suptitle("Grupo A — Índices Radiológicos vs. Limites UNSCEAR/CNEN",
                     fontsize=11)
        _save_fig(fig, run_dir / "indices_regulatorios.png", logger)

    # ── Physical fidelity plots ───────────────────────────────────────────
    if all_results:
        pce_dict = {r["model"]: r for r in all_results}
        _plot_physical_fidelity(pce_dict, run_dir, logger)

    logger.info("Visualizações concluídas.")

# ════════════════════════════════════════════════════════════════════════════
# SALVAR MÉTRICAS
# ════════════════════════════════════════════════════════════════════════════

def save_metrics_csv(all_results: List[dict],
                     path: Path,
                     logger: logging.Logger = log) -> None:
    """Salva tabela-resumo completa de métricas — todas as dimensões."""
    rows = []
    for r in all_results:
        row = {
            # Identificação
            "Modelo":           r.get("model"),
            "run_id":           r.get("run_id"),
            "seed":             r.get("seed"),
            # A. Marginal
            "KS_médio":         r.get("ks_mean"),
            "KS_pass_%":        r.get("ks_pass_pct"),
            "W1_médio":         r.get("w1_mean"),
            # B. Multivariado
            "MMD²":             r.get("mmd"),
            "Frob(ΔCorr)":      r.get("frob_corr"),
            "R²(Corr)":         r.get("r2_corr"),
            # C. Físico — PCE
            "PCE_Raeq":         r.get("PCE_Raeq"),
            "nPCE_Raeq":        r.get("nPCE_Raeq"),
            "PCE_Theq":         r.get("PCE_Theq"),
            "nPCE_Theq":        r.get("nPCE_Theq"),
            "PCE_Keq":          r.get("PCE_Keq"),
            "nPCE_Keq":         r.get("nPCE_Keq"),
            "PCE_IG":           r.get("PCE_IG"),
            "nPCE_IG":          r.get("nPCE_IG"),
            "PCE_IA":           r.get("PCE_IA"),
            "nPCE_IA":          r.get("nPCE_IA"),
            "PCE_IB":           r.get("PCE_IB"),
            "nPCE_IB":          r.get("nPCE_IB"),
            "GPCI":             r.get("GPCI"),
            "PCS":              r.get("PCS"),
            # C. Físico — geoquímico
            "Δ(Ra/Th)_%":       r.get("ratio_RaTh_delta_pct"),
            "ρ(IG,Raeq)_real":  r.get("rho_IG_Raeq_real"),
            "ρ(IG,Raeq)_sint":  r.get("rho_IG_Raeq_syn"),
            "Δρ(IG,Raeq)":      r.get("delta_rho_IG_Raeq"),
            # D. ML
            "TSTR_R²(IG)":      r.get("tstr_r2"),
            "TSTR_RMSE(IG)":    r.get("tstr_rmse"),
            "TRTS_R²(IG)":      r.get("trts_r2"),
            "Disc_AUC":         r.get("discriminator_auc"),
        }
        rows.append(row)

    df_m = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    df_m.to_csv(path, index=False)
    logger.info("Métricas salvas: %s", path)

    # Imprime tabela formatada no log
    logger.info("\n%s\n  RESUMO COMPLETO — GRUPO A\n%s\n%s\n%s",
                "=" * 100, "=" * 100,
                df_m.to_string(index=False),
                "=" * 100)


def save_reproducibility_summary(all_runs: Dict[str, List[dict]],
                                 output_dir: Path,
                                 logger: logging.Logger = log) -> None:
    """Salva estatísticas de reprodutibilidade (média ± DP) para múltiplas runs."""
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
        if not rlist: continue
        row = {"Modelo": mname, "n_runs": len(rlist)}
        for m in metrics:
            vals = [float(r[m]) for r in rlist
                    if m in r and r[m] is not None
                    and not np.isnan(float(r[m]))]
            row[f"{m}_mean"] = round(np.mean(vals), 6) if vals else np.nan
            row[f"{m}_std"]  = round(np.std(vals),  6) if vals else np.nan
        rows.append(row)

    df_rep = pd.DataFrame(rows)
    path   = output_dir / "reproducibility_summary.csv"
    df_rep.to_csv(path, index=False)
    logger.info("Reprodutibilidade salva: %s", path)

    logger.info("\n%s\n  REPRODUTIBILIDADE (média ± DP)\n%s", "="*80, "="*80)
    for _, row in df_rep.iterrows():
        logger.info(
            "%s (n=%d) | KS=%.4f±%.4f | MMD²=%.6f±%.6f | "
            "PCS=%.4f±%.4f | GPCI=%.4f±%.4f | "
            "TSTR_R²=%.4f±%.4f | TSTR_RMSE=%.6f±%.6f | "
            "AUC=%.4f±%.4f",
            row["Modelo"], int(row["n_runs"]),
            row.get("ks_mean_mean",np.nan),  row.get("ks_mean_std",np.nan),
            row.get("mmd_mean",np.nan),      row.get("mmd_std",np.nan),
            row.get("PCS_mean",np.nan),      row.get("PCS_std",np.nan),
            row.get("GPCI_mean",np.nan),     row.get("GPCI_std",np.nan),
            row.get("tstr_r2_mean",np.nan),  row.get("tstr_r2_std",np.nan),
            row.get("tstr_rmse_mean",np.nan),row.get("tstr_rmse_std",np.nan),
            row.get("discriminator_auc_mean",np.nan),
            row.get("discriminator_auc_std",np.nan),
        )


def save_all_runs_to_json(all_runs: Dict[str, List[dict]],
                          output_dir: Path,
                          logger: logging.Logger = log) -> None:
    """
    Salva o dicionário completo all_runs em um arquivo JSON.

    all_runs contém todas as métricas de todas as runs para cada modelo.
    É útil para:
      - Plotagem posterior sem re-executar
      - Análise estatística detalhada
      - Comparação entre diferentes configurações
    """
    # Converte para um formato serializável
    serializable_runs = {}
    for model_name, runs in all_runs.items():
        serializable_runs[model_name] = []
        for run in runs:
            # Copia o dicionário e converte valores numpy/torch para Python nativo
            clean_run = {}
            for k, v in run.items():
                if isinstance(v, (np.float32, np.float64)):
                    clean_run[k] = float(v)
                elif isinstance(v, (np.int32, np.int64)):
                    clean_run[k] = int(v)
                elif isinstance(v, dict):
                    # Para dicionários aninhados (como 'ks', 'w1')
                    clean_run[k] = {sub_k: float(sub_v["D"]) if isinstance(sub_v, dict) and "D" in sub_v
                    else (float(sub_v) if isinstance(sub_v, (np.float32, np.float64)) else sub_v)
                                    for sub_k, sub_v in v.items()}
                else:
                    clean_run[k] = v
            serializable_runs[model_name].append(clean_run)

    # Salva em JSON
    json_path = output_dir / "all_runs_summary.json"
    import json
    with open(json_path, "w") as f:
        json.dump(serializable_runs, f, indent=2, default=str)

    logger.info("all_runs salvo em: %s", json_path)

    # Opcional: Salvar também em formato pickle (mais rápido para carregar)
    try:
        import pickle
        pickle_path = output_dir / "all_runs_summary.pkl"
        with open(pickle_path, "wb") as f:
            pickle.dump(serializable_runs, f)
        logger.info("all_runs (pickle) salvo em: %s", pickle_path)
    except Exception as e:
        logger.warning("Não foi possível salvar pickle: %s", e)

# ════════════════════════════════════════════════════════════════════════════
# GRID SEARCH
# ════════════════════════════════════════════════════════════════════════════

def _quick_mmd(df_train, model_name, params, qt, run_dir, n_eval, logger):
    p = deepcopy(params); p["epochs"] = 200
    try:
        df_num = drop_material(df_train)
        if model_name == "CTGAN":
            df_s = run_ctgan(df_num, qt, n_eval, run_dir, logger=logger, **p)
        elif model_name == "TVAE":
            df_s = run_tvae(df_num, qt, n_eval, run_dir, logger=logger, **p)
        else:
            raise ValueError(f"Modelo {model_name} não suportado em grid search.")
        nm = min(200, len(df_num), len(df_s))
        return mmd_rbf(
            df_num[CONTINUOUS_COLS].values[:nm].astype(float),
            df_s[CONTINUOUS_COLS].values[:nm].astype(float),
            logger,
        )
    except Exception as exc:
        logger.warning("Grid search [%s] falhou: %s", model_name, exc)
        return None


def grid_search(df_train, qt, model_name, param_grid, run_dir,
                n_eval=150, logger=log):
    keys   = list(param_grid.keys())
    combos = list(itertools.product(*[param_grid[k] for k in keys]))
    logger.info("Grid search — %s | %d combinações", model_name, len(combos))
    results, best_mmd, best_params = [], float("inf"), None

    for idx, combo in enumerate(combos, 1):
        params = dict(zip(keys, combo))
        logger.info("[%d/%d] %s", idx, len(combos),
                    {k:v for k,v in params.items() if k!="epochs"})
        t0  = time.time()
        mmd = _quick_mmd(df_train, model_name, params, qt,
                          run_dir, n_eval, logger)
        dt  = time.time() - t0
        if mmd is not None:
            logger.info("  → MMD²=%.6f | %.1f s", mmd, dt)
            if mmd < best_mmd:
                best_mmd    = mmd
                best_params = {k:v for k,v in params.items() if k!="epochs"}
                logger.info("  → Novo melhor: %.6f", best_mmd)
        results.append({**params, "mmd": mmd,
                        "status": "OK" if mmd is not None else "ERRO",
                        "time_s": round(dt, 2)})
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df_res   = pd.DataFrame(results)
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
                        logger: logging.Logger = log) -> Tuple[Dict, pd.DataFrame]:
    """
    Grid search para WGAN-GP usando MMD² como métrica de avaliação.

    Parâmetros
    ----------
    df_train : DataFrame de treino (com Material, será dropado internamente)
    qt : QuantileTransformer já fitado
    param_grid : Dicionário com os grids de hiperparâmetros
    run_dir : Diretório para salvar resultados
    n_eval : Número de amostras para avaliação rápida
    logger : Logger para saída

    Retorna
    -------
    best_params : Dicionário com os melhores parâmetros
    df_results : DataFrame com todos os resultados do grid search
    """
    keys = list(param_grid.keys())
    combos = list(itertools.product(*[param_grid[k] for k in keys]))

    logger.info("=" * 60)
    logger.info("Grid Search WGAN-GP | %d combinações", len(combos))
    logger.info("Grid: %s", param_grid)
    logger.info("=" * 60)

    results = []
    best_mmd = float("inf")
    best_params = None

    # Número de amostras para validação rápida
    n_samples = min(n_eval, len(df_train))

    for idx, combo in enumerate(combos, 1):
        params = dict(zip(keys, combo))
        logger.info("[%d/%d] Testando: %s", idx, len(combos), params)

        t0 = time.time()

        try:
            # Treinamento rápido com 200 épocas (apenas para grid search)
            df_syn = run_wgan_gp(
                df_train, qt, n_samples, run_dir,
                epochs=200,  # ← Poucas épocas para grid search rápido
                logger=logger,
                df_val=None,  # Sem val set no grid search
                es_patience=5,  # Paciência reduzida
                **params
            )

            # Calcula MMD² entre real e sintético
            X_real = drop_material(df_train)[CONTINUOUS_COLS].values[:200]
            X_syn = df_syn[CONTINUOUS_COLS].values[:200]
            mmd2 = mmd_rbf(X_real, X_syn, logger)

            dt = time.time() - t0

            logger.info("  → MMD² = %.6f | Tempo = %.1f s", mmd2, dt)

            if mmd2 < best_mmd:
                best_mmd = mmd2
                best_params = params.copy()
                logger.info("  → NOVO MELHOR! MMD² = %.6f", best_mmd)

            results.append({**params, "mmd": mmd2, "time_s": round(dt, 2)})

        except Exception as exc:
            logger.error("  → Falhou: %s", exc)
            results.append({**params, "mmd": None, "error": str(exc)})

        # Limpa cache da GPU
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Converte resultados para DataFrame
    df_results = pd.DataFrame(results)

    # Salva CSV
    csv_path = run_dir / "grid_search_wgan_gp.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df_results.to_csv(csv_path, index=False)
    logger.info("Resultados salvos em: %s", csv_path)

    # Log do melhor resultado
    logger.info("=" * 60)
    logger.info("MELHORES PARÂMETROS WGAN-GP:")
    if best_params:
        for k, v in best_params.items():
            logger.info("  %s: %s", k, v)
        logger.info("  Melhor MMD²: %.6f", best_mmd)
    else:
        logger.warning("Nenhum parâmetro válido encontrado!")
    logger.info("=" * 60)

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
         es_patience: int = 10,
         es_min_delta: float = 1e-4,
         es_val_size: float = 0.15,
         es_block: int = 300,
         es_check_interval: int = 100,
         grid_search_dir: Optional[Path] = None) -> None:
    """
    n_repeats execuções independentes — Grupo A.

    Parâmetros
    ----------
    df_full : DataFrame completo com 109 amostras
    output_dir : Diretório de saída para resultados
    n_repeats : Número de execuções independentes
    fr : Fração de emanação de radônio para I_BRA
    sni_phi : Fração de épocas de estabilização para SNI (padrão: 0.80)
    sni_sigma : Desvio padrão do ruído para SNI (padrão: 0.05)
    es_patience : Paciência para early stopping
    es_min_delta : Melhoria mínima para early stopping
    es_val_size : Fração do val set interno
    es_block : Épocas por bloco para CTGAN/TVAE
    es_check_interval : Épocas entre checks para WGAN-GP
    grid_search_dir : Diretório com best_params_*.json (se None, usa defaults)

    Partição de dados por run (Seção 3.2)
    --------------------------------------
    df_full (N=109)
      └── split estratificado 70/30 por classe  [M-1]
            ├── df_train (≈76)
            │     └── split interno 85/15        [early stopping]
            │           ├── df_train_eff (≈65) → treina os 3 modelos
            │           └── df_val        (≈11) → MMD²_val (ES)
            └── df_test (≈33) → avaliação final NUNCA vista pelos geradores
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    log_g = build_logger("grupo_A.main",
                         log_file=output_dir / "grupo_A_global.log")

    log_g.info("=" * 72)
    log_g.info("GRUPO A — MODELOS NÃO-CONDICIONAIS")
    log_g.info("Artigo: Physics-Aware Evaluation of Generative Models "
               "for Synthetic Tabular Data")
    log_g.info("n_repeats=%d | fr=%.2f | SNI φ=%.0f%% σ=%.4f",
               n_repeats, fr, sni_phi * 100, sni_sigma)
    log_g.info("ES: patience=%d | min_delta=%.1e | val_size=%.0f%%",
               es_patience, es_min_delta, es_val_size * 100)
    log_g.info("Dataset: %d amostras × %d variáveis | C=7 classes",
               *df_full.shape)

    # ============================================================
    # CARREGAMENTO DOS MELHORES HIPERPARÂMETROS DO GRID SEARCH
    # ============================================================
    best_params: Dict[str, Dict] = {
        "CTGAN": {},
        "TVAE": {},
        "WGAN-GP": {}
    }

    if grid_search_dir is not None and grid_search_dir.exists():
        log_g.info("Carregando hiperparâmetros do grid search: %s", grid_search_dir)

        # Carrega CTGAN
        ctgan_file = grid_search_dir / "best_params_ctgan.json"
        if ctgan_file.exists():
            with open(ctgan_file, "r") as f:
                best_params["CTGAN"] = json.load(f)
            log_g.info("  CTGAN params carregados: %s", best_params["CTGAN"])
        else:
            log_g.warning("  Arquivo CTGAN não encontrado: %s", ctgan_file)

        # Carrega TVAE
        tvae_file = grid_search_dir / "best_params_tvae.json"
        if tvae_file.exists():
            with open(tvae_file, "r") as f:
                best_params["TVAE"] = json.load(f)
            log_g.info("  TVAE params carregados: %s", best_params["TVAE"])
        else:
            log_g.warning("  Arquivo TVAE não encontrado: %s", tvae_file)

        # Carrega WGAN-GP
        wgan_file = grid_search_dir / "best_params_wgan-gp.json"
        if wgan_file.exists():
            with open(wgan_file, "r") as f:
                best_params["WGAN-GP"] = json.load(f)
            log_g.info("  WGAN-GP params carregados: %s", best_params["WGAN-GP"])
        else:
            log_g.warning("  Arquivo WGAN-GP não encontrado: %s", wgan_file)
    else:
        log_g.info("Nenhum diretório de grid search fornecido. Usando parâmetros padrão.")

    log_g.info("=" * 72)
    log_hardware(log_g)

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

        # Split interno para early stopping
        df_train_eff, df_val = split_train_val(
            df_train, val_size=es_val_size,
            seed=run_seed, logger=run_log)

        run_log.info("Partições | eff=%d | val=%d | test=%d",
                     len(df_train_eff), len(df_val), len(df_test))

        # [M-2] QT fitado somente em df_train_eff
        qt = fit_preprocessor(df_train_eff, run_log)

        n_samples = len(df_test)
        synth_dict: Dict[str, pd.DataFrame] = {}

        # ============================================================
        # TREINAMENTO CTGAN
        # ============================================================
        if SDV_OK:
            try:
                ctgan_params = best_params.get("CTGAN", {}).copy()
                run_log.info("CTGAN usando params: %s", ctgan_params if ctgan_params else "padrão")
                synth_dict["CTGAN"] = run_ctgan(
                    df_train_eff, qt, n_samples, run_dir,
                    logger=run_log, df_val=df_val,
                    es_patience=es_patience,
                    es_min_delta=es_min_delta,
                    es_block=es_block,
                    **ctgan_params
                )
            except Exception as exc:
                run_log.error("CTGAN falhou: %s", exc)

        # ============================================================
        # TREINAMENTO TVAE
        # ============================================================
        if SDV_OK:
            try:
                tvae_params = best_params.get("TVAE", {}).copy()
                run_log.info("TVAE usando params: %s", tvae_params if tvae_params else "padrão")
                synth_dict["TVAE"] = run_tvae(
                    df_train_eff, qt, n_samples, run_dir,
                    logger=run_log, df_val=df_val,
                    es_patience=es_patience,
                    es_min_delta=es_min_delta,
                    es_block=es_block,
                    **tvae_params
                )
            except Exception as exc:
                run_log.error("TVAE falhou: %s", exc)

        # ============================================================
        # TREINAMENTO WGAN-GP
        # ============================================================
        try:
            wgan_params = best_params.get("WGAN-GP", {}).copy()
            run_log.info("WGAN-GP usando params: %s", wgan_params if wgan_params else "padrão")
            synth_dict["WGAN-GP"] = run_wgan_gp(
                df_train_eff, qt, n_samples, run_dir,
                logger=run_log, df_val=df_val,
                sni_phi=sni_phi,
                sni_sigma=sni_sigma,
                es_patience=es_patience,
                es_min_delta=es_min_delta,
                es_check_interval=es_check_interval,
                **wgan_params
            )
        except Exception as exc:
            run_log.error("WGAN-GP falhou: %s", exc)

        # ============================================================
        # AVALIAÇÃO
        # ============================================================
        run_results = []
        for mname, df_syn in synth_dict.items():
            try:
                res = evaluate(df_train_eff, df_test, df_syn,
                               mname, fr=fr, logger=run_log,
                               run_dir=run_dir)

                # Carrega BVR se existir
                bvr_pre = load_bvr_if_exists(run_dir, run_log)
                if bvr_pre:
                    res["bvr_pre_clipping"] = bvr_pre
                    bvr_flagged = [c for c, v in bvr_pre.items() if v > BVR_THRESHOLD]
                    if bvr_flagged:
                        run_log.warning("[M-3] BVR > %.0f%% em: %s",
                                        BVR_THRESHOLD * 100, bvr_flagged)

                res.update({"run_id": run_id + 1, "seed": run_seed})
                run_results.append(res)
                all_runs[mname].append(res)
            except Exception as exc:
                run_log.error("Avaliação %s falhou: %s", mname, exc)

        # ============================================================
        # SAÍDA E VISUALIZAÇÕES
        # ============================================================
        # Salva CSVs sintéticos
        for mname, df_syn in synth_dict.items():
            p = run_dir / f"sintetico_{mname.lower().replace('-', '_')}.csv"
            df_syn.to_csv(p, index=False)
            run_log.info("CSV sintético: %s", p)

        # Salva métricas e visualizações
        if run_results:
            save_metrics_csv(run_results, run_dir / "metricas.csv", run_log)
            plot_all(df_test, synth_dict, run_dir,
                     all_results=run_results, logger=run_log)

        run_log.info("Run %d/%d concluída.", run_id + 1, n_repeats)

    # ============================================================
    # REPRODUTIBILIDADE
    # ============================================================
    if n_repeats > 1:
        save_reproducibility_summary(all_runs, output_dir, log_g)

    # ============================================================
    # SALVAR PCS PARA CONDITIONING PREMIUM (M-9)
    # ============================================================
    pcs_summary = {}
    for model_name, runs in all_runs.items():
        if runs:
            pcs_values = [r.get("PCS", np.nan) for r in runs if r.get("PCS") is not None]
            if pcs_values:
                pcs_summary[model_name] = {
                    "mean": np.mean(pcs_values),
                    "std": np.std(pcs_values),
                    "n": len(pcs_values)
                }
                log_g.info("[M-9] PCS para %s: %.6f ± %.6f (n=%d)",
                           model_name,
                           pcs_summary[model_name]["mean"],
                           pcs_summary[model_name]["std"],
                           pcs_summary[model_name]["n"])

    # Melhor PCS do Grupo A (para comparar com Grupo B)
    if pcs_summary:
        best_model = max(pcs_summary.items(), key=lambda x: x[1]["mean"])
        best_pcs_a = best_model[1]["mean"]
        log_g.info("[M-9] Melhor PCS do Grupo A: %.6f (%s)",
                   best_pcs_a, best_model[0])
    else:
        best_pcs_a = np.nan
        log_g.warning("[M-9] Nenhum PCS válido encontrado no Grupo A.")

    # Salva para uso futuro
    pcs_path = output_dir / "pcs_group_a_summary.json"
    with open(pcs_path, "w") as f:
        json.dump(pcs_summary, f, indent=2)
    log_g.info("[M-9] PCS do Grupo A salvo em: %s", pcs_path)

    log_g.info("Grupo A concluído. Saídas: %s", output_dir.resolve())





# ════════════════════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════════════════════
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Grupo A — CTGAN, TVAE, WGAN-GP\n"
            "Artigo: Physics-Aware Evaluation of Generative Models for "
            "Synthetic Tabular Data: A Benchmark in Low-Sample Scientific Settings"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos:
  # Treinamento com hiperparâmetros padrão
  python train_group_A_V5.py --mode train --data dados.csv

  # Treinamento usando melhores parâmetros do grid search
  python train_group_A_V5.py --mode train --data dados.csv --grid_search ./FOLDER_GRID_SEARCH

  # Grid search completo
  python train_group_A_V5.py --mode grid_search_all --data dados.csv

  # Grid search apenas para CTGAN
  python train_group_A_V5.py --mode grid_search_ctgan --data dados.csv
        """)

    p.add_argument("--mode", default="train",
                   choices=["train", "grid_search_ctgan",
                            "grid_search_tvae", "grid_search_wgan",
                            "grid_search_all"])
    p.add_argument("--data", type=Path, default=None,
                   help="Caminho para o CSV de dados reais")
    p.add_argument("--output", type=Path, default=DEFAULT_OUT,
                   help=f"Diretório de saída (padrão: {DEFAULT_OUT})")
    p.add_argument("--repeats", type=int, default=1,
                   help="Execuções independentes (padrão: 1)")
    p.add_argument("--fr", type=float, default=FR_DEFAULT,
                   help=f"Fração de emanação Fr para I_BRA (padrão: {FR_DEFAULT})")
    p.add_argument("--samples_gs", type=int, default=150,
                   help="Amostras para grid search (padrão: 150)")

    # NOVO ARGUMENTO: caminho para os melhores parâmetros
    p.add_argument("--grid_search", type=Path, default=None,
                   help="Diretório com best_params_*.json (padrão: usa FOLDER_GRID_SEARCH)")

    sni = p.add_argument_group("Scheduled Noise Injection [M-8]")
    sni.add_argument("--sni_phi", type=float, default=0.80,
                     help="Fração de épocas de estabilização φ (padrão: 0.80)")
    sni.add_argument("--sni_sigma", type=float, default=0.05,
                     help="Desvio padrão do ruído σ_η (padrão: 0.05)")

    es = p.add_argument_group("Early Stopping")
    es.add_argument("--es_patience", type=int, default=10,
                    help="Verificações sem melhoria (padrão: 10)")
    es.add_argument("--es_min_delta", type=float, default=1e-4,
                    help="Melhoria mínima MMD²_val (padrão: 1e-4)")
    es.add_argument("--es_val_size", type=float, default=0.15,
                    help="Fração val set interno (padrão: 0.15)")
    es.add_argument("--es_block", type=int, default=300,
                    help="Épocas por bloco CTGAN/TVAE (padrão: 300)")
    es.add_argument("--es_check_interval", type=int, default=100,
                    help="Épocas entre checks WGAN-GP (padrão: 100)")

    return p

if __name__ == "__main__":
    args = _build_parser().parse_args()

    try:
        df_real = load_data(args.data)
    except (FileNotFoundError, ValueError) as exc:
        log.error("%s", exc)
        sys.exit(1)

    set_global_seed(SEED)

    # ============================================================
    # MODO TREINAMENTO
    # ============================================================
    if args.mode == "train":
        # Define o diretório de grid search (se fornecido via CLI)
        grid_search_path = None
        if hasattr(args, 'grid_search') and args.grid_search:
            grid_search_path = Path(args.grid_search)
        elif FOLDER_GRID_SEARCH is not None:
            grid_search_path = FOLDER_GRID_SEARCH

        # Verifica se o diretório existe
        if grid_search_path and not grid_search_path.exists():
            log.warning("Diretório de grid search não encontrado: %s. Usando parâmetros padrão.", grid_search_path)
            grid_search_path = None

        if grid_search_path:
            log.info("Carregando melhores hiperparâmetros de: %s", grid_search_path)
        else:
            log.info("Nenhum grid search fornecido. Usando parâmetros padrão.")

        main(df_real,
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
             grid_search_dir=grid_search_path)

    # ============================================================
    # MODO GRID SEARCH CTGAN
    # ============================================================
    elif args.mode == "grid_search_ctgan":
        if not SDV_OK:
            log.error("SDV não instalado. Execute: pip install sdv")
            sys.exit(1)

        gs_dir = args.output / "grid_search"
        gs_dir.mkdir(parents=True, exist_ok=True)

        log.info("=" * 60)
        log.info("GRID SEARCH - CTGAN")
        log.info("=" * 60)

        df_tr, _ = split_data_stratified(df_real, seed=SEED)
        df_eff, _ = split_train_val(df_tr, seed=SEED)
        qt_gs = fit_preprocessor(df_eff)

        # Definição do grid de hiperparâmetros
        param_grid = {
            "batch_size": [32, 64],
            "generator_dim": [(256, 256), (128, 128)],
            "discriminator_dim": [(256, 256), (128, 128)],
            "generator_lr": [1e-4, 2e-4],
            "discriminator_steps": [1, 2],
        }

        best_params, df_results = grid_search(
            df_eff, qt_gs, "CTGAN", param_grid,
            gs_dir, args.samples_gs
        )

        # Salva os melhores parâmetros em um arquivo JSON
        best_params_path = gs_dir / "best_params_ctgan.json"

        with open(best_params_path, "w") as f:
            json.dump(best_params, f, indent=2)

        log.info("=" * 60)
        log.info("CTGAN - Melhores parâmetros encontrados:")
        for k, v in best_params.items():
            log.info("  %s: %s", k, v)
        log.info("Salvo em: %s", best_params_path)
        log.info("=" * 60)

    # ============================================================
    # MODO GRID SEARCH TVAE
    # ============================================================
    elif args.mode == "grid_search_tvae":
        if not SDV_OK:
            log.error("SDV não instalado. Execute: pip install sdv")
            sys.exit(1)

        gs_dir = args.output / "grid_search"
        gs_dir.mkdir(parents=True, exist_ok=True)

        log.info("=" * 60)
        log.info("GRID SEARCH - TVAE")
        log.info("=" * 60)

        df_tr, _ = split_data_stratified(df_real, seed=SEED)
        df_eff, _ = split_train_val(df_tr, seed=SEED)
        qt_gs = fit_preprocessor(df_eff)

        # Definição do grid de hiperparâmetros
        param_grid = {
            "compress_dims": [(64, 32), (128, 64)],
            "decompress_dims": [(32, 64), (64, 128)],
            "embedding_dim": [32, 64, 128],
            "l2scale": [1e-4, 1e-3],
        }

        best_params, df_results = grid_search(
            df_eff, qt_gs, "TVAE", param_grid,
            gs_dir, args.samples_gs
        )

        # Salva os melhores parâmetros em um arquivo JSON
        best_params_path = gs_dir / "best_params_tvae.json"

        with open(best_params_path, "w") as f:
            json.dump(best_params, f, indent=2)

        log.info("=" * 60)
        log.info("TVAE - Melhores parâmetros encontrados:")
        for k, v in best_params.items():
            log.info("  %s: %s", k, v)
        log.info("Salvo em: %s", best_params_path)
        log.info("=" * 60)

    #
    # ============================================================
    # MODO GRID SEARCH WGAN-GP
    # ============================================================
    elif args.mode == "grid_search_wgan":
        gs_dir = args.output / "grid_search"
        gs_dir.mkdir(parents=True, exist_ok=True)

        log.info("=" * 60)
        log.info("GRID SEARCH - WGAN-GP")
        log.info("=" * 60)

        df_tr, _ = split_data_stratified(df_real, seed=SEED)
        df_eff, _ = split_train_val(df_tr, seed=SEED)
        qt_gs = fit_preprocessor(df_eff)

        # Definição do grid de hiperparâmetros para WGAN-GP
        param_grid = {
            "latent_dim": [32, 64, 128],
            "hidden": [128, 256, 512],
            "lr": [1e-4, 2e-4, 5e-4],
            "n_critic": [3, 5, 7],
            "lambda_gp": [10.0, 20.0, 30.0],
        }

        # ← CHAMA A FUNÇÃO IMPLEMENTADA
        best_params, df_results = grid_search_wgan_gp(
            df_eff, qt_gs, param_grid, gs_dir, args.samples_gs, log
        )

        # Salva os melhores parâmetros em um arquivo JSON
        best_params_path = gs_dir / "best_params_wgan-gp.json"
        import json

        with open(best_params_path, "w") as f:
            json.dump(best_params, f, indent=2)

        log.info("Melhores parâmetros WGAN-GP salvos em: %s", best_params_path)

    # ============================================================
    # MODO GRID SEARCH COMPLETO (Todos os modelos)
    # ============================================================
    elif args.mode == "grid_search_all":
        gs_dir = args.output / "grid_search"
        gs_dir.mkdir(parents=True, exist_ok=True)

        log.info("=" * 60)
        log.info("GRID SEARCH COMPLETO - CTGAN, TVAE e WGAN-GP")
        log.info("=" * 60)

        df_tr, _ = split_data_stratified(df_real, seed=SEED)
        df_eff, _ = split_train_val(df_tr, seed=SEED)
        qt_gs = fit_preprocessor(df_eff)

        # Dicionário para armazenar todos os melhores parâmetros
        all_best_params = {}

        # ===== CTGAN =====
        if SDV_OK:
            log.info("\n>>> CTGAN Grid Search")
            param_grid_ctgan = {
                "batch_size": [32, 64],
                "generator_dim": [(256, 256), (128, 128)],
                "discriminator_dim": [(256, 256), (128, 128)],
                "generator_lr": [1e-4, 2e-4],
                "discriminator_steps": [1, 2],
            }
            best_ctgan, _ = grid_search(
                df_eff, qt_gs, "CTGAN", param_grid_ctgan,
                gs_dir, args.samples_gs
            )
            all_best_params["CTGAN"] = best_ctgan

            # Salva JSON individual
            with open(gs_dir / "best_params_ctgan.json", "w") as f:
                json.dump(best_ctgan, f, indent=2)
        else:
            log.warning("SDV não instalado. Pulando CTGAN e TVAE.")

        # ===== TVAE =====
        if SDV_OK:
            log.info("\n>>> TVAE Grid Search")
            param_grid_tvae = {
                "compress_dims": [(64, 32), (128, 64)],
                "decompress_dims": [(32, 64), (64, 128)],
                "embedding_dim": [32, 64, 128],
                "l2scale": [1e-4, 1e-3],
            }
            best_tvae, _ = grid_search(
                df_eff, qt_gs, "TVAE", param_grid_tvae,
                gs_dir, args.samples_gs
            )
            all_best_params["TVAE"] = best_tvae

            with open(gs_dir / "best_params_tvae.json", "w") as f:
                json.dump(best_tvae, f, indent=2)

        # ===== WGAN-GP =====
        log.info("\n>>> WGAN-GP Grid Search")
        param_grid_wgan = {
            "latent_dim": [32, 64, 128],
            "hidden": [128, 256, 512],
            "lr": [1e-4, 2e-4, 5e-4],
            "n_critic": [3, 5, 7],
            "lambda_gp": [10.0, 20.0, 30.0],
        }

        # TODO: Implementar grid_search_wgan_gp
        best_wgan = {}  # Placeholder - substituir pela função real
        all_best_params["WGAN-GP"] = best_wgan

        with open(gs_dir / "best_params_wgan-gp.json", "w") as f:
            json.dump(best_wgan, f, indent=2)

        # ===== RESUMO FINAL =====
        log.info("\n" + "=" * 60)
        log.info("RESUMO DOS MELHORES PARÂMETROS")
        log.info("=" * 60)
        for model, params in all_best_params.items():
            log.info("\n%s:", model)
            if params:
                for k, v in params.items():
                    log.info("  %s: %s", k, v)
            else:
                log.info("  Nenhum parâmetro encontrado")

        # Salva resumo completo
        with open(gs_dir / "best_params_all.json", "w") as f:
            json.dump(all_best_params, f, indent=2)

        log.info("\nTodos os resultados salvos em: %s", gs_dir)
        log.info("=" * 60)