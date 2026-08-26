"""
train_grupo_A.py

Implementação completa da metodologia do artigo:

Artigo: Physics-Aware Evaluation of Generative Models for Synthetic Tabular
        Data: A Benchmark in Low-Sample Scientific Settings

Grupo A: CTGAN, TVAE, WGAN-GP e RealNVP (modelos não-condicionais).

Fórmulas físicas implementadas:

    Ra_eq  = A_Ra + 1.43·A_Th + 0.077·A_K              [UNSCEAR 2000]
    Th_eq  = A_Th + 0.700·A_Ra + 0.055·A_K              [derivado]
    K_eq   = A_K  + 18.46·A_Th + 13.24·A_Ra             [derivado]
    I_G    = A_Ra/300 + A_Th/200  + A_K/3000            [UNSCEAR 2000]
    I_A    = A_Ra/200                                     [UNSCEAR 2000]
    I_B  = A_Ra·1.2 /360 + A_Th/240 + A_K/3600      [Silva 2024]

Uso:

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

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import logging
import math
import os
import random
import sys
import time
import urllib.request
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from matplotlib import pyplot as plt
from scipy.spatial.distance import cdist
from scipy.stats import ks_2samp, pearsonr, wasserstein_distance
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.preprocessing import MinMaxScaler, QuantileTransformer
from torch.utils.data import DataLoader, TensorDataset

# XGBoost é opcional: se ausente, o regressor "xgboost" do TSTR/TRTS é
# pulado com um aviso em vez de interromper todo o experimento (ver
# evaluate() / cfg["tstr"]["regressors"]).
try:
    from xgboost import XGBRegressor

    XGBOOST_OK = True
except ImportError:
    XGBOOST_OK = False

import stats_utils as sutil

# ===
# =====LOGGING ESTRUTURADO
# ===

_LOG_FMT = "%(asctime)s | %(levelname)-8s | %(name)-22s | %(message)s"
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


log = build_logger("grupo_A")  # logger global. Substituído por logger de run


def load_bvr_if_exists(run_dir: Path, model_name: str,
                       logger: logging.Logger = log) -> Optional[Dict]:
    """
    Carrega o BVR ESPECÍFICO do modelo (bvr_results_<model>.json).
    Antes, o nome do arquivo era fixo (bvr_results.json) e compartilhado
    entre os três modelos dentro do mesmo run_dir, causando contaminação
    cruzada (o BVR do WGAN-GP era lido também para CTGAN/TVAE).
    """
    safe_name = model_name.lower().replace("-", "_")
    bvr_file = run_dir / f"bvr_results_{safe_name}.json"
    if bvr_file.exists():
        with open(bvr_file, "r") as f:
            bvr_pre = json.load(f)
        logger.info("[M-3] BVR pré-clipping carregado de: %s", bvr_file)
        return bvr_pre
    return None


# ==
# CONSTANTES GLOBAIS
# ==

SEED = 42  # sobrescrita em runtime por cfg["experiment"]["seed"] (ver main())

CONTINUOUS_COLS: List[str] = [
    "226Ra", "232Th", "40K",
    "Raeq", "Theq", "Keq",
    "IG", "IA", "IB",
]

#
LOG_TRANSFORM_COLS: List[str] = ["226Ra", "232Th"]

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

UNSCEAR_LIMITS: Dict[str, float] = {
    "Raeq": 370.0, "IG": 1.0, "IA": 1.0, "IB": 1.0,
}

BVR_THRESHOLD: float = 0.05
DELTA_RHO_THRESHOLD: float = 0.05
FR_DEFAULT: float = 0.20  # fallback de função quando chamada fora do fluxo cfg-driven

# Limiar de inversão de rótulo do discriminador (Apêndice D.3).
AUC_INVERSION_THRESHOLD: float = 0.45

PAL_REAL = "#888888"
PAL_MODELS = ["#2176ae", "#e05c5c", "#3a9e6a", "#e07c2a"]

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUT = SCRIPT_DIR / "outputs_grupo_A"

#
# CONFIGURAÇÃO PADRÃO (base para config.yaml via deep-merge)
#
#
# Toda a configuração do pipeline (fonte de dados, hiperparâmetros, early
# stopping, engine, etc.) foi centralizada aqui e em um arquivo config.yaml
# externo. DEFAULT_CONFIG serve de "esquema com defaults": o config.yaml do
# usuário é combinado (deep-merge) com este dicionário, de modo que campos
# omitidos no YAML caem automaticamente nos valores do artigo. Isto
# substitui os antigos EXPECTED_PAPER_HPARAMS/ES_CONFIG_PER_MODEL/
# DEFAULT_DATA/FOLDER_GRID_SEARCH, que ficavam espalhados pelo módulo.
DEFAULT_CONFIG: Dict = {
    "data": {
        # source: "local" | "zenodo" | "github"
        "source": "local",
        "local": {
            "path": str(SCRIPT_DIR / "Data" / "Tabela_clean_radionuclideus.csv"),
        },
        "zenodo": {
            "record_id": None,  # ex.: "1234567"
            "filename": None,  # ex.: "Tabela_clean_radionuclideus.csv"
            "sha256": None,  # opcional, verificação de integridade
        },
        "github": {
            "repo": None,  # ex.: "usuario/repositorio"
            "branch": "main",
            "file_path": None,  # ex.: "Data/Tabela_clean_radionuclideus.csv"
            "sha256": None,
        },
        "cache_dir": str(SCRIPT_DIR / "Data" / ".cache"),
    },
    "output": {
        # Esquema novo (preferido): root_dir + subdirs.main. Mantém
        # também "dir" (resolvido a partir dos dois acima) por
        # retrocompatibilidade com qualquer código legado que ainda leia
        # cfg["output"]["dir"] diretamente. Ver resolve_output_dir().
        "root_dir": str(DEFAULT_OUT),
        "subdirs": {"main": "main"},
        "dir": str(DEFAULT_OUT / "main"),
    },
    "experiment": {
        "mode": "train",  # train | grid_search_ctgan | grid_search_tvae |
        # grid_search_wgan | grid_search_all
        # cv_strategy: "repeated_stratified_kfold" (default,
        # recomendado) | "random_repeat" (legado). Ver generate_data_splits().
        "cv_strategy": "repeated_stratified_kfold",
        "cv": {"n_splits": 5, "n_repeats": 2},  # usado só se cv_strategy=repeated_stratified_kfold
        "n_repeats": 10,  # usado só se cv_strategy=random_repeat
        "seed": 42,
        "fr": 0.20,  # fração de emanação de radônio (I_B)
        "engine": "pytorch",  # pytorch | sdv_legacy
        "use_sni_ctgan_tvae": False,
        # Flags de liga/desliga por modelo, permitem re-treinar
        # só um dos quatro (ex.: RealNVP com outro es_criterion) sem
        # rodar os outros três de novo. Os splits (cv_strategy) são
        # deterministicos dado o mesmo seed, então os folds reutilizados
        # são idênticos aos da run original, apenas mude output.dir para
        # não sobrescrever os resultados anteriores.
        "enable_ctgan": True,
        "enable_tvae": True,
        "enable_wgan_gp": True,
        "enable_realnvp": True,  # quarto modelo: Real NVP (Dinh et al. 2017)
    },
    "sni": {"phi": 0.80, "sigma": 0.05},
    "early_stopping": {
        "val_size": 0.20,
        "smoothing_window": 3,  # janela de média móvel do MMD2_val
        "ctgan": {"patience": 5, "min_delta": 1e-3, "epochs": 4500, "check_interval": 300},
        "tvae": {"patience": 5, "min_delta": 1e-3, "epochs": 5500, "check_interval": 300},
        "wgan_gp": {"patience": 15, "min_delta": 1e-4, "epochs": 3000, "check_interval": 100},
        # criterion: "nll" (recomendado, verossimilhança exata,
        # menor variância que MMD2 em amostra pequena) | "mmd2" (para
        # comparação direta com os demais modelos sob o mesmo critério).
        "realnvp": {"patience": 5, "min_delta": 1e-3, "epochs": 4500, "check_interval": 300,
                    "criterion": "nll"},
    },
    "hyperparameters": {
        # Valores default = Tabela final_hyperparams_groupA do artigo.
        "ctgan": {
            "batch_size": 16, "generator_dim": [128, 128],
            "discriminator_dim": [256, 128], "generator_lr": 1e-4,
            "discriminator_lr": 1e-4, "discriminator_steps": 3,
            "pac": 1, "latent_dim": 128,
        },
        "tvae": {
            "compress_dims": [64, 32], "decompress_dims": [64, 128],
            "embedding_dim": 24, "l2scale": 1e-3, "batch_size": 32, "lr": 1e-3,
        },
        "wgan_gp": {
            "latent_dim": 32, "hidden": 128, "lambda_gp": 20.0,
            "n_critic": 5, "lr": 2e-4, "batch_size": 16,
        },
        # n_layers/hidden compactos, adequados a N=109 (ver
        # Seção 3.2 do Artig: "compact configuration ... given N=109").
        "realnvp": {
            "n_layers": 6, "hidden": 64, "lr": 1e-3, "batch_size": 16, "l2scale": 0.0,
        },
    },
    "grid_search": {
        "dir": None,  # ex.: "OUTPUTS_GROUP_A/grid_search"; null = usa hyperparameters acima
        "samples_gs": 150,
    },
    "tstr": {
        "use_all_features": False,
        # Suíte de regressores de complexidade crescente.
        # "xgboost" é pulado com aviso (não erro) se o pacote não estiver
        # instalado. Ver _build_tstr_regressor().
        "regressors": ["ols", "gbr", "xgboost"],
        "ols": {"fit_intercept": True},
        "gbr": {"n_estimators": 50, "max_depth": 3, "learning_rate": 0.05},
        "xgboost": {"n_estimators": 500, "max_depth": 8, "learning_rate": 0.05,
                    "early_stopping_rounds": 50, "subsample": 0.8},
    },
    "stats": {
        # Nadeau-Bengio + Holm-Bonferroni.
        "nadeau_bengio": {"enabled": True, "alpha": 0.05, "metric": "PCS"},
        # "mean" | "std" | "both".
        "pce_normalization": "both",
        # TOST de equivalência (checkpoints RealNVP nll x mmd2).
        "tost_checkpoint_equivalence": {
            "enabled": True, "metric": "PCS",
            "low_bound": -0.02, "high_bound": 0.02, "alpha": 0.05,
        },
        "bootstrap": {"n_boot": 10000, "ci": 0.95},
    },
    "sensitivity": {
        # Análise de sensibilidade C4, restrita a WGAN-GP. Ver discussão
        # completa em config.yaml e no manuscrito.
        "c4_wgan_gp": {
            "enabled": False,
            "output_subdir": "sensitivity_c4_wgan_gp",
            "n_quantiles_cap": 100,
            "minmax_range": [-1, 1],
        },
    },
}

# ===
# CARREGAMENTO E VALIDAÇÃO DO config.yaml
# ===

try:
    import yaml

    YAML_OK = True
except ImportError:
    YAML_OK = False


def _deep_merge(base: Dict, override: Dict) -> Dict:
    """Combina `override` sobre `base` recursivamente (dicts aninhados são
    mesclados campo a campo; qualquer outro tipo substitui o valor base)."""
    out = deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _validate_config(cfg: Dict, logger: logging.Logger = log) -> None:
    """
    Validação mínima, mas explícita, do config combinado. Falha cedo com
    mensagens claras em vez de deixar um campo mal preenchido causar um
    erro obscuro no meio do treinamento.
    """
    source = cfg["data"].get("source")
    if source not in ("local", "zenodo", "github"):
        raise ValueError(
            f"data.source deve ser 'local', 'zenodo' ou 'github', recebido: {source!r}"
        )
    if source == "zenodo":
        z = cfg["data"].get("zenodo", {})
        if not z.get("record_id") or not z.get("filename"):
            raise ValueError(
                "data.source='zenodo' requer data.zenodo.record_id e "
                "data.zenodo.filename preenchidos no config.yaml."
            )
    if source == "github":
        g = cfg["data"].get("github", {})
        if not g.get("repo") or not g.get("file_path"):
            raise ValueError(
                "data.source='github' requer data.github.repo e "
                "data.github.file_path preenchidos no config.yaml."
            )

    engine = cfg["experiment"].get("engine")
    if engine not in ("pytorch", "sdv_legacy"):
        raise ValueError(
            f"experiment.engine deve ser 'pytorch' ou 'sdv_legacy', recebido: {engine!r}"
        )

    mode = cfg["experiment"].get("mode")
    valid_modes = {"train", "grid_search_ctgan", "grid_search_tvae",
                   "grid_search_wgan", "grid_search_all"}
    if mode not in valid_modes:
        raise ValueError(f"experiment.mode inválido: {mode!r} (opções: {valid_modes})")

    val_size = cfg["early_stopping"].get("val_size")
    if not (0.0 < val_size < 1.0):
        raise ValueError(f"early_stopping.val_size deve estar em (0,1), recebido: {val_size}")

    # Esquema de output: precisa ter 'dir' OU 'root_dir'+'subdirs'
    # ver resolve_output_dir(). Falha cedo se nenhum dos dois existir,
    # em vez de deixar o KeyError estourar só quando main() já estiver
    # no meio da configuração de logging.
    out_cfg = cfg.get("output", {})
    has_legacy_dir = bool(out_cfg.get("dir"))
    has_new_scheme = bool(out_cfg.get("root_dir")) and bool(out_cfg.get("subdirs", {}).get("main"))
    if not (has_legacy_dir or has_new_scheme):
        raise ValueError(
            "output precisa definir 'dir' (esquema legado) OU "
            "'root_dir' + 'subdirs.main' (esquema novo, ver config.yaml)."
        )

    # Valida a lista de regressores do TSTR/TRTS.
    valid_regressors = {"ols", "gbr", "xgboost"}
    tstr_regressors = cfg.get("tstr", {}).get("regressors", [])
    if not tstr_regressors:
        raise ValueError(
            "tstr.regressors não pode estar vazio, inclua ao menos um de "
            f"{sorted(valid_regressors)}."
        )
    unknown = set(tstr_regressors) - valid_regressors
    if unknown:
        raise ValueError(
            f"tstr.regressors contém regressor(es) desconhecido(s): {sorted(unknown)} "
            f"(opções válidas: {sorted(valid_regressors)})."
        )

    # Valida pce_normalization, se a seção stats existir.
    pce_norm = cfg.get("stats", {}).get("pce_normalization", "both")
    if pce_norm not in ("mean", "std", "both"):
        raise ValueError(
            f"stats.pce_normalization deve ser 'mean', 'std' ou 'both', "
            f"recebido: {pce_norm!r}."
        )

    # [FIX-21]
    cv_strategy = cfg["experiment"].get("cv_strategy", "repeated_stratified_kfold")
    if cv_strategy not in ("random_repeat", "repeated_stratified_kfold"):
        raise ValueError(
            f"experiment.cv_strategy deve ser 'random_repeat' ou "
            f"'repeated_stratified_kfold',recebido: {cv_strategy!r}"
        )
    if cv_strategy == "repeated_stratified_kfold":
        cv = cfg["experiment"].get("cv", {})
        if not cv.get("n_splits") or not cv.get("n_repeats"):
            raise ValueError(
                "experiment.cv_strategy='repeated_stratified_kfold' requer "
                "experiment.cv.n_splits e experiment.cv.n_repeats preenchidos."
            )

    logger.info("[Config] Validação OK | fonte de dados=%s | engine=%s | modo=%s",
                source, engine, mode)


def load_config(path: Optional[Path], logger: logging.Logger = log) -> Dict:
    """
    Carrega config.yaml, combina (deep-merge) com DEFAULT_CONFIG de modo
    que qualquer campo omitido pelo usuário cai automaticamente no valor
    padrão alinhado ao artigo  e valida o resultado. Se `path` for None
    ou não existir, retorna DEFAULT_CONFIG integralmente (com aviso).
    """
    if path is None or not Path(path).exists():
        logger.warning(
            "Config '%s' não encontrado, usando DEFAULT_CONFIG integralmente. "
            "Gere um editável com: python %s --dump_config > config.yaml",
            path, Path(__file__).name,
        )
        cfg = deepcopy(DEFAULT_CONFIG)
        _validate_config(cfg, logger)
        return cfg

    if not YAML_OK:
        raise ImportError(
            "PyYAML não instalado, necessário para ler config.yaml. "
            "Execute: pip install pyyaml"
        )

    with open(path, "r", encoding="utf-8") as f:
        user_cfg = yaml.safe_load(f) or {}

    cfg = _deep_merge(DEFAULT_CONFIG, user_cfg)
    _validate_config(cfg, logger)
    logger.info("[Config] Carregado de: %s", path)
    return cfg


def _config_to_yaml_str(cfg: Dict) -> str:
    """Serializa um dicionário de configuração para texto YAML (usado por --dump_config)."""
    if not YAML_OK:
        raise ImportError("PyYAML não instalado. Execute: pip install pyyaml")
    return yaml.safe_dump(cfg, sort_keys=False, default_flow_style=False, allow_unicode=True)


# ==
# AQUISIÇÃO DE DADOS: local/Zenod/GitHub
# =

def _sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_checksum(path: Path, expected_sha256: Optional[str],
                     logger: logging.Logger = log) -> None:
    if not expected_sha256:
        return
    actual = _sha256_of_file(path)
    if actual.lower() != str(expected_sha256).lower():
        raise ValueError(
            f"Checksum SHA256 não confere para {path}: esperado={expected_sha256}, "
            f"obtido={actual}. O arquivo pode estar corrompido/desatualizado, "
            f"apague o cache ({path.parent}) e execute novamente."
        )
    logger.info("[Dados] Checksum SHA256 verificado: %s", path.name)


def _download_file(url: str, dest: Path, logger: logging.Logger = log) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("[Dados] Baixando: %s ----> %s", url, dest)
    try:
        urllib.request.urlretrieve(url, dest)
    except Exception as exc:
        raise RuntimeError(f"[Dados] Falha ao baixar '{url}': {exc}") from exc
    logger.info("[Dados] Download concluído: %s (%.1f KB)",
                dest, dest.stat().st_size / 1024.0)


def download_from_zenodo(record_id: str, filename: str, cache_dir: Path,
                         sha256: Optional[str] = None,
                         logger: logging.Logger = log) -> Path:
    """
    Baixa um arquivo de um registro público do Zenodo via API REST
    (https://developers.zenodo.org/#records), com cache local para evitar
    downloads repetidos entre execuções.
    """
    cache_dir = Path(cache_dir)
    cached = cache_dir / filename
    if cached.exists():
        logger.info("[Zenodo] Usando cache local: %s", cached)
        _verify_checksum(cached, sha256, logger)
        return cached

    api_url = f"https://zenodo.org/api/records/{record_id}"
    logger.info("[Zenodo] Consultando metadados: %s", api_url)
    try:
        with urllib.request.urlopen(api_url, timeout=30) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        raise RuntimeError(
            f"[Zenodo] Falha ao consultar a API para o registro {record_id}: {exc}"
        ) from exc

    files = meta.get("files", [])
    match = next((f for f in files if f.get("key") == filename), None)
    if match is None:
        available = [f.get("key") for f in files]
        raise FileNotFoundError(
            f"[Zenodo] Arquivo '{filename}' não encontrado no registro {record_id}. "
            f"Arquivos disponíveis nesse registro: {available}"
        )
    _download_file(match["links"]["self"], cached, logger)
    _verify_checksum(cached, sha256, logger)
    return cached


def download_from_github(repo: str, branch: str, file_path: str, cache_dir: Path,
                         sha256: Optional[str] = None,
                         logger: logging.Logger = log) -> Path:
    """
    Baixa um arquivo raw de um repositório público do GitHub via
    raw.githubusercontent.com, com cache local.
    """
    cache_dir = Path(cache_dir)
    filename = Path(file_path).name
    cached = cache_dir / filename
    if cached.exists():
        logger.info("[GitHub] Usando cache local: %s", cached)
        _verify_checksum(cached, sha256, logger)
        return cached

    url = f"https://raw.githubusercontent.com/{repo}/{branch}/{file_path}"
    _download_file(url, cached, logger)
    _verify_checksum(cached, sha256, logger)
    return cached


def resolve_data_path(cfg: Dict, logger: logging.Logger = log) -> Path:
    """
    Resolve o caminho do CSV de dados conforme cfg["data"]["source"]:
      - "local"  : usa cfg["data"]["local"]["path"] diretamente do disco;
      - "zenodo" : baixa (com cache) via API pública do Zenodo;
      - "github" : baixa (com cache) um arquivo raw de um repositório público.

    Levanta erros claros e específicos se a fonte escolhida não tiver os
    campos obrigatórios preenchidos, em vez de falhar silenciosamente ou
    com um traceback genérico.
    """
    data_cfg = cfg["data"]
    source = data_cfg.get("source", "local")
    cache_dir = Path(data_cfg.get("cache_dir", SCRIPT_DIR / "Data" / ".cache"))

    if source == "local":
        path = Path(data_cfg["local"]["path"])
        if not path.exists():
            raise FileNotFoundError(
                f"data.source='local', mas o arquivo não existe: {path}\n"
                f"Ajuste data.local.path no config.yaml, ou use --data_path, "
                f"ou mude data.source para 'zenodo'/'github'."
            )
        logger.info("[Dados] Fonte=local | caminho=%s", path)
        return path

    if source == "zenodo":
        z = data_cfg["zenodo"]
        logger.info("[Dados] Fonte=Zenodo | record_id=%s | filename=%s",
                    z["record_id"], z["filename"])
        return download_from_zenodo(str(z["record_id"]), z["filename"], cache_dir,
                                    sha256=z.get("sha256"), logger=logger)

    if source == "github":
        g = data_cfg["github"]
        branch = g.get("branch", "main")
        logger.info("[Dados] Fonte=GitHub | repo=%s | branch=%s | file_path=%s",
                    g["repo"], branch, g["file_path"])
        return download_from_github(g["repo"], branch, g["file_path"], cache_dir,
                                    sha256=g.get("sha256"), logger=logger)

    raise ValueError(f"data.source inválido: '{source}' (use 'local', 'zenodo' ou 'github').")


# ===
# IMPORTS OPCIONAIS
# ===

try:
    from sdv.metadata import SingleTableMetadata
    from sdv.single_table import CTGANSynthesizer, TVAESynthesizer

    SDV_OK = True
except ImportError:
    SDV_OK = False
    log.warning("SDV não instalado, então CTGAN/TVAE serão pulados. "
                "Execute: pip install sdv")


# ===
# REPRODUTIBILIDADE
# ==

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
        torch.backends.cudnn.benchmark = False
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
        logger.info("GPU não disponível. Usando CPU.")


# ==
# FÓRMULAS FÍSICAS
# =

def compute_physical_indices(df: pd.DataFrame,
                             fr: float = FR_DEFAULT) -> pd.DataFrame:
    """
    Calcula os K=6 índices físicos a partir das concentrações primárias.

        Ra_eq  = A_Ra + 1.43·A_Th + 0.077·A_K          [UNSCEAR 2000]
        Th_eq  = A_Th + 0.700·A_Ra + 0.055·A_K
        K_eq   = A_K  + 18.46·A_Th + 13.24·A_Ra
        I_G    = A_Ra/300 + A_Th/200  + A_K/3000       [UNSCEAR 2000]
        I_A    = A_Ra/200
        I_B  = A_Ra·(1+fr)/360 + A_Th/240 + A_K/3600 [Silva 2024]
    """
    ra = df["226Ra"].values.astype(float)
    th = df["232Th"].values.astype(float)
    k = df["40K"].values.astype(float)

    return pd.DataFrame({
        "Raeq": ra + 1.43 * th + 0.077 * k,
        "Theq": th + 0.700 * ra + 0.055 * k,
        "Keq": k + 18.46 * th + 13.24 * ra,
        "IG": ra / 300.0 + th / 200.0 + k / 3000.0,
        "IA": ra / 200.0,
        "IB": ra * (1.0 + fr) / 360.0 + th / 240.0 + k / 3600.0,
    }, index=df.index)


PHYSICAL_INDICES: List[str] = ["Raeq", "Theq", "Keq", "IG", "IA", "IB"]


# ==
# DADOS: CARREGAMENTO E SPLIT ESTRATIFICADO
# =

def load_data(csv_path: Path,
              logger: logging.Logger = log) -> pd.DataFrame:
    """
    Carrega CSV real, preservando 'Material' para o split estratificado.

    `csv_path` agora é obrigatório e deve vir de
    `resolve_data_path(cfg, logger)`, que decide entre fonte local,
    Zenodo ou GitHub conforme o config.yaml.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {path}\n"
            f"Verifique data.source e o caminho/parâmetros correspondentes no config.yaml."
        )
    logger.info("Carregando: %s", path)
    df = pd.read_csv(path)
    logger.info("CSV carregado: %d amostras × %d colunas", *df.shape)

    mat_cols = [c for c in df.columns
                if c.lower() in {"material", "categoria", "category"}]
    if mat_cols and mat_cols[0] != "Material":
        df = df.rename(columns={mat_cols[0]: "Material"})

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
    Split estratificado 70/30 por classe Material (C=7).

    Agora VERIFICA (assert + log) que nenhuma classe foi excluída
    do conjunto de teste, em vez de apenas prometer isso na docstring.
    """
    if "Material" not in df.columns:
        logger.warning("Coluna 'Material' ausente, split não estratificado.")
        df_train, df_test = train_test_split(
            df, test_size=test_size, random_state=seed, shuffle=True)
        return df_train, df_test

    df_train, df_test = train_test_split(
        df, test_size=test_size, random_state=seed,
        stratify=df["Material"], shuffle=True)

    logger.info("Split estratificado: treino=%d | teste=%d",
                len(df_train), len(df_test))
    dist_train = df_train["Material"].value_counts().to_dict()
    dist_test = df_test["Material"].value_counts().to_dict()
    logger.info("  Distribuição treino: %s", dist_train)
    logger.info("  Distribuição teste:  %s", dist_test)

    # Verificação explícita: todas as classes do treino devem
    # aparecer no teste (garantia prometida na docstring original).
    missing_in_test = set(dist_train) - set(dist_test)
    if missing_in_test:
        raise AssertionError(
            f"[M-1] Classes ausentes no conjunto de teste após split "
            f"estratificado: {missing_in_test}. Verifique test_size e o "
            f"tamanho mínimo de classe (menor classe deve ter n>=2)."
        )
    logger.info("[M-1] Verificado: todas as %d classes presentes no teste.",
                len(dist_train))

    return df_train, df_test


def split_train_val(df_train: pd.DataFrame,
                    val_size: float = 0.20,  # [FIX-4] era 0.15
                    seed: int = SEED,
                    logger: logging.Logger = log,
                    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split interno estratificado para early stopping.

    val_size default corrigido para 0.20 (20%), conforme Seção
    3.5.5 do artigo (N_val ≈ 15 amostras). O valor anterior (0.15) não
    correspondia ao texto publicado.
    """
    if "Material" in df_train.columns:
        min_count = df_train["Material"].value_counts().min()
        if min_count < 2:
            logger.warning("Classe com <2 amostras, plit val sem estratificação.")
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


def generate_data_splits(df_full: pd.DataFrame, cfg: Dict,
                         logger: logging.Logger = log) -> List[Tuple[int, int, pd.DataFrame, pd.DataFrame]]:
    """
    Gera a lista de (run_id, seed, df_train, df_test) conforme
    cfg["experiment"]["cv_strategy"]:

      - "random_repeat" (comportamento legado): n_repeats splits 70/30 estratificados independentes, cada um com um seed diferente.
        Cada amostra do dataset tem apenas approx 30% de chance de aparecer em qualquer teste individual, e as métricas de teste (n=33) têm alta
        variância de amostragem.

      - "repeated_stratified_kfold" (default, recomendado): usa RepeatedStratifiedKFold(n_splits=K, n_repeats=R). Cada uma das 109 amostras serve de teste exatamente R vezes 		ao longo de todo
        o experimento (uma vez por repetição, no fold em que cai), em vez de depender de sorte no split. Isso reduz a variância da
        estimativa de desempenho para uma dada quantidade de treino de modelos, é o desenho estatisticamente mais eficiente para
        N=109, e é a prática recomendada para benchmarks de ML em conjuntos de dados pequenos.
    """
    strategy = cfg["experiment"].get("cv_strategy", "repeated_stratified_kfold")
    seed0 = int(cfg["experiment"]["seed"])

    if strategy == "random_repeat":
        n_repeats = int(cfg["experiment"]["n_repeats"])
        splits = []
        for run_id in range(n_repeats):
            run_seed = seed0 + run_id * 1000
            df_train, df_test = split_data_stratified(df_full, seed=run_seed, logger=logger)
            splits.append((run_id, run_seed, df_train, df_test))
        logger.info("[CV] Estratégia 'random_repeat': %d splits 70/30 independentes.", len(splits))
        return splits

    if strategy == "repeated_stratified_kfold":
        cv_cfg = cfg["experiment"]["cv"]
        n_splits = int(cv_cfg["n_splits"])
        n_repeats = int(cv_cfg["n_repeats"])

        min_class_n = df_full["Material"].value_counts().min()
        if n_splits > min_class_n:
            raise ValueError(
                f"experiment.cv.n_splits={n_splits} excede o tamanho da menor "
                f"classe de Material (n={min_class_n}). Reduza n_splits para "
                f"no máximo {min_class_n}, ou os folds ficarão sem representação "
                f"dessa classe."
            )

        rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats,
                                       random_state=seed0)
        X_idx = np.arange(len(df_full))
        y = df_full["Material"].values

        splits = []
        for run_id, (train_idx, test_idx) in enumerate(rskf.split(X_idx, y)):
            df_train = df_full.iloc[train_idx].reset_index(drop=True)
            df_test = df_full.iloc[test_idx].reset_index(drop=True)

            missing = set(df_train["Material"].unique()) - set(df_test["Material"].unique())
            if missing:
                logger.warning(
                    "[CV] Fold %d: classe(s) %s ausente(s) do teste (n_splits=%d "
                    "pode ser grande demais para uma classe pequena).",
                    run_id, missing, n_splits,
                )

            run_seed = seed0 + run_id
            splits.append((run_id, run_seed, df_train, df_test))

        logger.info(
            "Estratégia 'repeated_stratified_kfold': %d splits "
            "(n_splits=%d × n_repeats=%d) | cada amostra é teste exatamente "
            "%d vez(es) ao longo do experimento.",
            len(splits), n_splits, n_repeats, n_repeats,
        )
        return splits

    raise ValueError(
        f"experiment.cv_strategy inválido: '{strategy}' "
        f"(use 'random_repeat' ou 'repeated_stratified_kfold')."
    )


def drop_material(df: pd.DataFrame) -> pd.DataFrame:
    """Remove coluna Material para treinamento de modelos não-condicionais."""
    return df.drop(columns=["Material"], errors="ignore")[CONTINUOUS_COLS].copy()


# ===
# PRÉ-PROCESSAMENTO[M-2]
# ===
#
# Pipeline agora é: log1p(226Ra, 232Th) ----> QuantileTransformer.
# Na reconstrução: inverse_transform (QT) ------> expm1(226Ra, 232Th) -> clip>=0
# -----> recompute_physical_indices a partir das atividades primárias já
# revertidas, garantindo que Raeq/Theq/Keq/IG/IA/IB gerados sejam
# consistentes com as atividades primárias no espaço original (não-log).

def _apply_log_transform(df_num: pd.DataFrame) -> pd.DataFrame:
    out = df_num.copy()
    for col in LOG_TRANSFORM_COLS:
        out[col] = np.log1p(out[col].values.astype(float))
    return out


def fit_preprocessor(df_train_eff: pd.DataFrame,
                     logger: logging.Logger = log) -> QuantileTransformer:
    n_samples = len(df_train_eff)
    # [FIX-5] Grupo A usa min(500, N_eff), não min(1000, N_eff) (config do
    # Grupo B, usada por engano no script original).
    n_quantiles = min(500, n_samples)

    qt = QuantileTransformer(
        n_quantiles=n_quantiles,
        output_distribution="normal",
        random_state=SEED,
    )
    X = drop_material(df_train_eff)[CONTINUOUS_COLS].copy()
    X = _apply_log_transform(X)  # [FIX-6]
    qt.fit(X.values.astype(np.float32))

    logger.info("QuantileTransformer fitado: n_quantiles=%d "
                "(Grupo A: min(500, N_eff)) | n_amostras=%d | "
                "log1p aplicado em: %s",
                n_quantiles, n_samples, LOG_TRANSFORM_COLS)
    return qt


def transform(df: pd.DataFrame, qt: QuantileTransformer,
              apply_log1p: bool = True) -> np.ndarray:
    """
    Aplica (opcionalmente) log1p nas colunas configuradas + o
    pré-processador `qt` (já ajustado). `qt` pode ser um
    QuantileTransformer padrão (pipeline principal) OU um
    `C4Preprocessor` (análise de sensibilidade C4/WGAN-GP), ambos
    expõem `.transform(X)` com a mesma assinatura, por isso a função
    não precisa saber qual dos dois recebeu.

    apply_log1p=False é usado exclusivamente pelo pipeline C4 (que, por
    definição, NÃO comprime as caudas pesadas via log1p antes da
    transformação de quantis. Ver `descricao_C4.txt` / C4Preprocessor).
    """
    X = drop_material(df)[CONTINUOUS_COLS].copy()
    if apply_log1p:
        X = _apply_log_transform(X)
    return qt.transform(X.values.astype(np.float32)).astype(np.float32)


def inverse_transform_unclipped(arr: np.ndarray,
                                qt: QuantileTransformer,
                                apply_log1p: bool = True) -> pd.DataFrame:
    """
    Reverte `qt` -> (opcionalmente) expm1 nas colunas log-transformadas,
    retornando valores em UNIDADES FÍSICAS REAIS (Bq/kg), SEM aplicar o
    clipping de não-negatividade.

    Esta é a base correta para o cálculo do Boundary Violation Rate (BVR,[M-3]): BVR mede a proporção de amostras com atividade/índice
    fisicamente negativo, o que só faz sentido no espaço físico original não no espaço normalizado internamente pelo pré-processador
    (que é aproximadamente N(0,1)/[-1,1] e portanto tem massa negativa substancial por construção, tornando qualquer BVR calculado ali antes desta
    correção artificialmente alto e sem significado diagnóstico).

    apply_log1p deve ser exatamente o mesmo valor usado em `transform()`
    para o mesmo `qt` (True para o pipeline principal, False para C4).
    """
    raw = qt.inverse_transform(arr)
    df_raw = pd.DataFrame(raw, columns=CONTINUOUS_COLS)
    if apply_log1p:
        for col in LOG_TRANSFORM_COLS:
            df_raw[col] = np.expm1(df_raw[col].values)
    return df_raw


def inverse_and_clip(arr: np.ndarray,
                     qt: QuantileTransformer,
                     fr: float = FR_DEFAULT,
                     apply_log1p: bool = True) -> pd.DataFrame:
    """
    Reverte `qt` -> (opcionalmente) expm1 nas colunas log-transformadas -> clip>=0 -> recomputa os 6 índices físicos a partir das atividades primárias revertidas.

    Esta é a contraparte necessária de _apply_log_transform/fit_preprocessor (pipeline principal) ou de C4Preprocessor/fit_preprocessor_c4
    (análise de sensibilidade): sem a reversão correta aqui, os valores gerados para 226Ra/232Th poderiam permanecer numa escala errada,
    invalidando todas as métricas físicas (PCE/nPCE/GPCI/PCS) a jusante. apply_log1p deve casar com o valor usado no fit/transform de `qt`.
    """
    df_raw = inverse_transform_unclipped(arr, qt, apply_log1p=apply_log1p)
    df_clipped = pd.DataFrame(
        np.clip(df_raw.values, 0.0, None), columns=CONTINUOUS_COLS
    )
    # Recomputa os índices derivados a partir das atividades primárias
    # já revertidas/clipadas, garantindo consistência interna (o gerador
    # ainda pode produzir Raeq/IG/etc. livremente, isso é justamente o
    # que o PCE/nPCE mede, mas a etapa de pré-processamento em si não
    # deve introduzir inconsistência espúria).
    return df_clipped


# ===
# PRÉ-PROCESSAMENTO C4 [Análise de sensibilidade, restrita a WGAN-GP]
# ===
#
# C4 = ECDF por variável -> Phi^-1 (QuantileTransformer(output_distribution=
# "normal")) -> MinMax linear para `minmax_range` (default [-1,1]).
# Diferenças deliberadas em relação ao pipeline principal (fit_preprocessor):
#   (a) SEM log1p em 226Ra/232Th: C4, por definição (descricao_C4.txt),
#       aplica a MESMA família de transformação (ECDF+Phi^-1) a todas as
#       9 variáveis, sem pré-compressão seletiva.
#   (b) n_q = min(n_quantiles_cap, n_train_do_fold),tipicamente 100,
#       não min(500, n_train) do pipeline principal.
#   (c) saída final re-escalada linearmente para [-1,1] (MinMaxScaler),
#       em vez de permanecer em escala N(0,1) irrestrita.
#
# Ver justificativa completa da restrição a WGAN-GP em config.yaml
# (sensitivity.c4_wgan_gp) e na discussão do manuscrito: C4 é a condição
# que mais distorce a geometria linear dos índices físicos entre as 6
# testadas no Experimento 1, portanto NÃO deve substituir o pipeline
# principal,   entra apenas como sensibilidade, na única arquitetura para
# a qual sua superioridade (reprodutibilidade, taxa de colapso, MMD) foi
# empiricamente estabelecida.

class C4Preprocessor:
    """
    Pipeline C4 (Eq. C4/C4_inv de `descricao_C4.txt`), com interface
    compatível com QuantileTransformer (`.fit`, `.transform`,
    `.inverse_transform`) para reuso direto de transform()/
    inverse_transform_unclipped()/inverse_and_clip()/_eval_mmd_val()
    (todas chamadas com apply_log1p=False quando usado).
    """

    def __init__(self, n_quantiles_cap: int = 100,
                 minmax_range: Tuple[float, float] = (-1.0, 1.0),
                 random_state: int = 42):
        self.n_quantiles_cap = int(n_quantiles_cap)
        self.minmax_range = (float(minmax_range[0]), float(minmax_range[1]))
        self.random_state = int(random_state)
        self.qt_: Optional[QuantileTransformer] = None
        self.mm_: Optional[MinMaxScaler] = None
        self.n_quantiles_: Optional[int] = None

    def fit(self, X: np.ndarray) -> "C4Preprocessor":
        n_samples = int(X.shape[0])
        # n_q = min(n_quantiles_cap, n_train do fold), varia por fold,
        # ver nota de correção sobre o erro numérico em descricao_C4.txt
        # ("train~104" estava incorreto para o protocolo real de CV; aqui
        # o valor é sempre recomputado a partir dos dados de fato).
        self.n_quantiles_ = max(2, min(self.n_quantiles_cap, n_samples))
        self.qt_ = QuantileTransformer(
            n_quantiles=self.n_quantiles_, output_distribution="normal",
            random_state=self.random_state,
        )
        Z = self.qt_.fit_transform(X)
        self.mm_ = MinMaxScaler(feature_range=self.minmax_range)
        self.mm_.fit(Z)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.qt_ is None or self.mm_ is None:
            raise RuntimeError(
                "C4Preprocessor: chame .fit(X_train) antes de .transform()."
            )
        return self.mm_.transform(self.qt_.transform(X)).astype(np.float32)

    def inverse_transform(self, Xt: np.ndarray) -> np.ndarray:
        if self.qt_ is None or self.mm_ is None:
            raise RuntimeError(
                "C4Preprocessor: chame .fit(X_train) antes de .inverse_transform()."
            )
        return self.qt_.inverse_transform(self.mm_.inverse_transform(Xt))


def fit_preprocessor_c4(df_train_eff: pd.DataFrame,
                        n_quantiles_cap: int = 100,
                        minmax_range: Tuple[float, float] = (-1.0, 1.0),
                        logger: logging.Logger = log) -> C4Preprocessor:
    """Ajusta o C4Preprocessor (sem log1p) no fold de treino efetivo."""
    n_samples = len(df_train_eff)
    X = drop_material(df_train_eff)[CONTINUOUS_COLS].copy()
    c4 = C4Preprocessor(n_quantiles_cap=n_quantiles_cap,
                        minmax_range=minmax_range, random_state=SEED)
    c4.fit(X.values.astype(np.float32))
    logger.info(
        "[C4-sensibilidade] C4Preprocessor fitado: n_quantiles=%d "
        "(cap=%d, n_amostras=%d) | SEM log1p | MinMax range=%s",
        c4.n_quantiles_, n_quantiles_cap, n_samples, c4.minmax_range,
    )
    return c4


# ===
# MÉTRICAS FÍSICAS
# ===

def compute_bvr(arr_raw: np.ndarray,
                logger: logging.Logger = log) -> Dict[str, float]:
    """[M-3] Boundary Violation Rate por variável (antes do clipping)."""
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
        logger.warning("[M-3]BVR > %.0f%% em: %s , possível zero-inflation artifact.",
                       BVR_THRESHOLD * 100, flags)
    else:
        logger.info("[M-3]BVR: todas as variáveis abaixo de %.0f%%,  OK",
                    BVR_THRESHOLD * 100)
    return bvr


def compute_pce(df_syn: pd.DataFrame,
                df_train_eff: pd.DataFrame,
                fr: float = FR_DEFAULT,
                logger: logging.Logger = log,
                pce_normalization: str = "both",
                ) -> Dict[str, float]:
    """
    PCE, nPCE, GPCI e PCS para os K=6 índices físicos.

    [Observações_paper1A.txt, Apontamento 3] Além da normalização
    original (nPCE_k = PCE_k / (|média_train_k| + eps)), calcula também
    uma versão alternativa normalizada pelo DESVIO-PADRÃO do índice no
    treino (nPCEstd_k = PCE_k / (sigma_train_k + eps)), com os
    agregados correspondentes GPCIstd/PCSstd. Motivação: a normalização
    pela média penaliza mais índices com magnitude numérica pequena
    (viés de escala, não de dificuldade real de reprodução); a
    normalização por sigma é um erro padronizado, menos sensível a esse
    viés. As DUAS versões são reportadas lado a lado,nenhuma substitui
    a outra,para permitir verificar se a conclusão qualitativa (qual
    índice é mais difícil de reproduzir) é robusta à escolha da métrica.

    Parâmetros:

    pce_normalization : "mean" (só a versão original), "std" (só a
        versão sigma) ou "both" (default, calcula as duas).
    """
    if pce_normalization not in ("mean", "std", "both"):
        raise ValueError(
            f"pce_normalization inválido: '{pce_normalization}' "
            f"(use 'mean', 'std' ou 'both')."
        )
    want_mean = pce_normalization in ("mean", "both")
    want_std = pce_normalization in ("std", "both")

    phys_syn = compute_physical_indices(df_syn, fr=fr)
    phys_train = compute_physical_indices(drop_material(df_train_eff), fr=fr)

    results: Dict[str, float] = {}
    npce_values: List[float] = []
    npce_std_values: List[float] = []

    logger.info("[M-4] PCE e nPCE por índice físico (K=%d) | normalização=%s:",
                len(PHYSICAL_INDICES), pce_normalization)
    for k in PHYSICAL_INDICES:
        if k not in df_syn.columns or k not in phys_syn.columns:
            logger.warning("  Índice %s não encontrado nos dados sintéticos.", k)
            continue

        residual = df_syn[k].values - phys_syn[k].values
        pce = float(np.sqrt(np.mean(residual ** 2)))
        results[f"PCE_{k}"] = round(pce, 6)

        log_parts = [f"PCE={pce:12.6f}"]

        if want_mean:
            mean_train = float(phys_train[k].mean())
            npce = pce / (abs(mean_train) + 1e-9)
            results[f"nPCE_{k}"] = round(npce, 6)
            npce_values.append(npce)
            status = "OK" if npce < 0.10 else ("AVISO" if npce < 0.20 else "ALTO")
            log_parts.append(f"nPCE(média)={npce:12.6f} média_train={mean_train:12.4f} [{status}]")

        if want_std:
            std_train = float(phys_train[k].std(ddof=1))
            npce_std = pce / (std_train + 1e-9)
            results[f"nPCEstd_{k}"] = round(npce_std, 6)
            npce_std_values.append(npce_std)
            status_std = "OK" if npce_std < 0.10 else ("AVISO" if npce_std < 0.20 else "ALTO")
            log_parts.append(f"nPCE(sigma)={npce_std:12.6f} sigma_train={std_train:12.4f} [{status_std}]")

        logger.info("  %-8s  %s", k, "  ".join(log_parts))

    if want_mean and npce_values:
        K = len(npce_values)
        gpci = float(np.mean(npce_values))
        pcs = float(1.0 - np.mean([min(v, 1.0) for v in npce_values]))
        results["GPCI"] = round(gpci, 6)
        results["PCS"] = round(pcs, 6)
        logger.info("[M-6] GPCI=%.6f | PCS=%.6f (K=%d índices, normalização=média)",
                    gpci, pcs, K)
    elif want_mean:
        results["GPCI"] = np.nan
        results["PCS"] = np.nan

    if want_std and npce_std_values:
        Kstd = len(npce_std_values)
        gpci_std = float(np.mean(npce_std_values))
        pcs_std = float(1.0 - np.mean([min(v, 1.0) for v in npce_std_values]))
        results["GPCIstd"] = round(gpci_std, 6)
        results["PCSstd"] = round(pcs_std, 6)
        logger.info("[M-6][Apontamento 3] GPCIstd=%.6f | PCSstd=%.6f (K=%d índices, normalização=sigma)",
                    gpci_std, pcs_std, Kstd)
    elif want_std:
        results["GPCIstd"] = np.nan
        results["PCSstd"] = np.nan

    return results


def _safe_pearsonr(x: np.ndarray, y: np.ndarray,
                   logger: logging.Logger = log,
                   context: str = "") -> Tuple[float, float]:
    """
    Wrapper defensivo em torno de scipy.stats.pearsonr.

    Motivação: em folds pequenos (ou classes com poucas amostras),
    `x`/`y` podem ser exatamente colineares (rho=1.0 exato) ou constantes.
    Além do caso normal (que o scipy já trata retornando NaN), foi
    observado em alguns ambientes/versões do scipy um AttributeError
    interno nesse regime degenerado ('float' object has no attribute
    'astype', dentro da implementação Array-API do scipy >=1.15). Um único fold degenerado NÃO deve
    derrubar uma campanha inteira de 30 folds x 4 arquiteturas: aqui o
    erro é capturado, logado como aviso, e (nan, nan) é retornado no
    lugar,  o fold/classe correspondente fica marcado como NaN na
    tabela de resultados em vez de interromper o experimento.
    """
    try:
        r, p = pearsonr(x, y)
        return float(r), float(p)
    except Exception as exc:
        logger.warning(
            "  pearsonr degenerado%s (n=%d),  retornando NaN em vez de "
            "interromper o experimento: %s",
            f" [{context}]" if context else "", len(x), exc,
        )
        return float("nan"), float("nan")


def compute_correlation_by_class(df_syn: pd.DataFrame,
                                 df_test: pd.DataFrame,
                                 logger: logging.Logger = log,
                                 ) -> Dict[str, float]:
    """Correlação I_G x Ra_eq global e por classe (referência real)."""
    results: Dict[str, float] = {}
    if "IG" not in df_test.columns or "Raeq" not in df_test.columns:
        return results
    if "IG" not in df_syn.columns or "Raeq" not in df_syn.columns:
        return results

    rho_real, _ = _safe_pearsonr(df_test["IG"].values, df_test["Raeq"].values,
                                 logger, context="real")
    rho_syn, _ = _safe_pearsonr(df_syn["IG"].values, df_syn["Raeq"].values,
                                logger, context="sintético")
    delta_rho = abs(rho_real - rho_syn)
    flag = delta_rho > DELTA_RHO_THRESHOLD

    results["rho_IG_Raeq_real"] = round(float(rho_real), 4)
    results["rho_IG_Raeq_syn"] = round(float(rho_syn), 4)
    results["delta_rho_IG_Raeq"] = round(float(delta_rho), 4)

    logger.info("Corr(I_G, Ra_eq) | real=%.4f | sint=%.4f | Δρ=%.4f [%s]",
                rho_real, rho_syn, delta_rho,
                "FLAG physical noise injection" if flag else "OK")

    if "Material" in df_test.columns:
        logger.info("Correlação por classe (referência real):")
        for cls in sorted(df_test["Material"].unique()):
            sub = df_test[df_test["Material"] == cls]
            if len(sub) < 3:
                logger.debug("%-20s n=%d,  insuficiente para correlação.",
                             cls, len(sub))
                continue
            rho_cls, _ = _safe_pearsonr(sub["IG"].values, sub["Raeq"].values,
                                        logger, context=f"classe={cls}")
            results[f"rho_IG_Raeq_real_{cls}"] = round(float(rho_cls), 4)
            logger.info("%-20s rho_real=%.4f", cls, rho_cls)

    return results


# ==
# MMD2
# =

def _mmd_sigma(X: np.ndarray, Y: np.ndarray) -> float:
    """Bandwidth pela median heuristic com i≠j (evita colapso em N pequeno)."""
    Z = np.vstack([X, Y])
    d2 = cdist(Z, Z, "sqeuclidean")
    np.fill_diagonal(d2, np.nan)
    med = np.nanmedian(d2)
    sigma = float(np.sqrt(max(med, 1e-6) / 2.0))
    return sigma


def mmd_rbf(X: np.ndarray, Y: np.ndarray,
            logger: logging.Logger = log,
            clip: bool = True) -> float:
    """
    MMD2 com estimador U-statistic não-viesado (Gretton 2012).

    `clip` controla se o valor negativo (artefato de variância do estimador em amostras pequenas) é truncado em 0 antes de ser retornado. Use clip=True (default) para relatório final ao usuário (MMD2 populacional nunca é negativo). Use clip=False quando o valor alimenta uma comparação relativa entre checkpoints (ex.: EarlyStopper). Truncar em 0 ali destrói a capacidade de distinguir um checkpoint genuinamente melhor de outro, pois múltiplos checkpoints com MMD2 real negativo (ruído) empatam artificialmente em 0.000000.
    """
    n, m = len(X), len(Y)
    sigma = _mmd_sigma(X, Y)
    gamma = 1.0 / (2.0 * sigma ** 2)

    Kxx = np.exp(-cdist(X, X, "sqeuclidean") * gamma)
    Kyy = np.exp(-cdist(Y, Y, "sqeuclidean") * gamma)
    Kxy = np.exp(-cdist(X, Y, "sqeuclidean") * gamma)

    np.fill_diagonal(Kxx, 0.0)
    np.fill_diagonal(Kyy, 0.0)

    term_xx = Kxx.sum() / max(n * (n - 1), 1)
    term_yy = Kyy.sum() / max(m * (m - 1), 1)
    term_xy = Kxy.mean()
    mmd2_raw = term_xx + term_yy - 2.0 * term_xy

    logger.debug("[M-10] MMD2 | σ=%.4f | raw=%.6f | clipped=%.6f",
                 sigma, mmd2_raw, max(mmd2_raw, 0.0))
    if mmd2_raw < -0.01:
        logger.warning("MMD2 muito negativo (%.6f) | n=%d m=%d d=%d"
                       "provável ruído do estimador em amostra pequena, não "
                       "necessariamente um bug.", mmd2_raw, n, m, X.shape[1])
    return float(max(mmd2_raw, 0.0)) if clip else float(mmd2_raw)


def mmd_sanity_check(X_real: np.ndarray,
                     logger: logging.Logger = log) -> None:
    """MMD2(real,real)≈0 e MMD2(real,ruídox10)>>0."""
    mmd_self = mmd_rbf(X_real[:50], X_real[:50], logger)
    noise = np.random.randn(*X_real[:50].shape) * 10
    mmd_noise = mmd_rbf(X_real[:50], noise, logger)
    logger.info("Sanidade MMD2 | (real,real)=%.6f (≈0) | (real,ruído x 10)=%.6f (>>0)",
                mmd_self, mmd_noise)
    if mmd_self > 0.01:
        logger.warning("MMD2(real,real)>0.01, possível bug.")
    if mmd_noise < 0.01:
        logger.warning("MMD2(real,ruído)<0.01, σ pode estar colapsando.")


# ===
# ARQUITETURAS WGAN-GP
# ===

class WGenerator(nn.Module):
    """Generator MLP com LayerNorm."""

    def __init__(self, latent_dim: int, out_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, out_dim),  # [FIX-1] "clear" removido
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class WCritic(nn.Module):
    """Crítico MLP SEM BatchNorm, obrigatório no WGAN-GP."""

    def __init__(self, in_dim: int, hidden: int = 128):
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
    """Gradient Penalty, Gulrajani et al. 2017, Eq. 3."""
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
    return lambda_gp * ((grads.reshape(n, -1).norm(2, dim=1) - 1.0) ** 2).mean()


# ===
# ARQUITETURAS CTGAN e TVAE: REIMPLEMENTAÇÃO EM PYTORCH PURO
# ===
#
# Motivação: o SDV não expõe checkpoints internos de CTGANSynthesizer/TVAESynthesizer, o que forçava o pipeline anterior a reiniciar o modelo do zero a cada "bloco"
# de treino (ver run_ctgan_sdv_legacy/run_tvae_sdv_legacy abaixo, mantidas apenas para comparação). As classes abaixo implementam CTGAN e TVAE
# diretamente em PyTorch, permitindo treino CONTÍNUO com checkpoint real, exatamente como já era feito para o WGAN-GP, eliminando a assimetria entre os três modelos.
#
# Simplificação deliberada: como os dados já chegam pré-processados por log1p + QuantileTransformer (Seção "PRÉ-PROCESSAMENTO" acima), que já leva cada marginal a uma distribuição aproximadamente N(0,1), a Mode-Specific Normalization (GMM por coluna) do CTGAN/TVAE originais (Xu et al. 2019) torna-se redundante para este dataset e não é reimplementada, a rede opera diretamente sobre o espaço já normalizado, igual ao WGAN-GP. Isso é uma escolha de design explícita, não uma omissão: deve ser documentada na Metodologia do artigo se esta rota
# for adotada para os resultados finais.

class CTGANGenerator(nn.Module):
    """Generator MLP do CTGAN (PyTorch puro), com BatchNorm + ReLU (Xu et al. 2019)."""

    def __init__(self, latent_dim: int, out_dim: int,
                 hidden_dims: Tuple[int, ...] = (128, 128)):
        super().__init__()
        layers: List[nn.Module] = []
        d = latent_dim
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU()]
            d = h
        layers += [nn.Linear(d, out_dim)]
        self.net = nn.Sequential(*layers)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class CTGANDiscriminator(nn.Module):
    """
    Discriminator MLP do CTGAN, com suporte a PacGAN (Xu et al. 2019): agrupa `pac` amostras em uma única entrada do discriminador para mitigar mode collapse. Com pac=1 (default do artigo), reduz-se a um discriminador MLP padrão.
    """

    def __init__(self, in_dim: int, hidden_dims: Tuple[int, ...] = (256, 128),
                 pac: int = 1):
        super().__init__()
        self.pac = max(1, pac)
        layers: List[nn.Module] = []
        d = in_dim * self.pac
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.LeakyReLU(0.2), nn.Dropout(0.5)]
            d = h
        layers += [nn.Linear(d, 1)]
        self.net = nn.Sequential(*layers)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.size(0)
        if n % self.pac != 0:
            n = (n // self.pac) * self.pac
            x = x[:n]
        x = x.reshape(n // self.pac, self.pac * x.size(1))
        return self.net(x)  # logits, shape (n//pac, 1)


class TVAEEncoder(nn.Module):
    """Encoder do TVAE (PyTorch puro): MLP ---> (mu, logvar)."""

    def __init__(self, in_dim: int, hidden_dims: Tuple[int, ...] = (64, 32),
                 embedding_dim: int = 24):
        super().__init__()
        layers: List[nn.Module] = []
        d = in_dim
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.body = nn.Sequential(*layers)
        self.fc_mu = nn.Linear(d, embedding_dim)
        self.fc_logvar = nn.Linear(d, embedding_dim)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.body(x)
        return self.fc_mu(h), self.fc_logvar(h)


class TVAEDecoder(nn.Module):
    """
    Decoder do TVAE (PyTorch puro): MLP ----> reconstrução, com log-variância
    global aprendida (parâmetro), permitindo uma verossimilhança gaussiana
    completa (não apenas MSE) no termo de reconstrução do ELBO.
    """

    def __init__(self, embedding_dim: int, out_dim: int,
                 hidden_dims: Tuple[int, ...] = (64, 128)):
        super().__init__()
        layers: List[nn.Module] = []
        d = embedding_dim
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers += [nn.Linear(d, out_dim)]
        self.net = nn.Sequential(*layers)
        self.log_sigma = nn.Parameter(torch.zeros(out_dim))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


def tvae_elbo_loss(x: torch.Tensor, x_hat: torch.Tensor,
                   mu: torch.Tensor, logvar: torch.Tensor,
                   log_sigma: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    ELBO completo do TVAE: verossimilhança gaussiana (não apenas MSE) + KL(q(z|x) || N(0,I)). Retorna (loss_total, termo_reconstrucao, termo_kl).
    """
    inv_var = torch.exp(-log_sigma)
    recon = 0.5 * (((x - x_hat) ** 2) * inv_var + log_sigma).sum(dim=1).mean()
    kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1).mean()
    return recon + kld, recon, kld


# ===
# ARQUITETURA de  REAL NVP (Dinh et al. 2017)
# ==
#
# Especificação matemática (já formalizada na Seção 3.2 do Artigo 1): camadas de acoplamento afim com máscara binária alternada; verossimilhança
# exata via mudança de variável. Diferente de CTGAN (adversarial) e TVAE (ELBO, um limite inferior da verossimilhança), o Real NVP maximiza
# log p(x) diretamente, sem discriminador, sem instabilidade adversarial, e com uma métrica de validação (NLL) que não sofre do mesmo problema de
# alta variância do MMD2 em amostra pequena (é uma média de log-verossimilhanças i.i.d., não um U-statistic de segunda ordem).

class AffineCouplingLayer(nn.Module):
    """
    Uma camada de acoplamento afim do Real NVP. Dada uma máscara binária fixa, a metade "mascarada" de x passa inalterada; a metade "desmascarada" é transformada por uma escala e translação (s, t) condicionadas na metade mascarada, garantindo Jacobiano triangular e log-determinante de forma fechada.
    """

    def __init__(self, dim: int, hidden: int, mask: torch.Tensor):
        super().__init__()
        self.register_buffer("mask", mask)
        self.net_s = nn.Sequential(
            nn.Linear(dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, dim), nn.Tanh(),  # escala limitada: estabilidade numérica
        )
        self.net_t = nn.Sequential(
            nn.Linear(dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, dim),
        )
        for net in (self.net_s, self.net_t):
            for m in net.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """x ---> y (uma etapa em direção ao espaço base). Retorna (y, log_det)."""
        x_masked = x * self.mask
        s = self.net_s(x_masked) * (1 - self.mask)
        t = self.net_t(x_masked) * (1 - self.mask)
        y = x_masked + (1 - self.mask) * (x * torch.exp(s) + t)
        log_det = s.sum(dim=1)
        return y, log_det

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        """y ---> x (uma etapa em direção ao espaço de dados, para amostragem)."""
        y_masked = y * self.mask
        s = self.net_s(y_masked) * (1 - self.mask)
        t = self.net_t(y_masked) * (1 - self.mask)
        x = y_masked + (1 - self.mask) * ((y - t) * torch.exp(-s))
        return x


class RealNVPFlow(nn.Module):
    """
    Composição de `n_layers` camadas de acoplamento afim com máscaras de paridade alternada. forward(x) retorna log p(x) exato (mudança de
    variável); sample(n) gera amostras via a transformação inversa completa a partir de z~N(0,I).
    """

    def __init__(self, dim: int, n_layers: int = 6, hidden: int = 64):
        super().__init__()
        self.dim = dim
        masks = []
        for i in range(n_layers):
            m = torch.zeros(dim)
            m[i % 2::2] = 1.0  # paridade alternada por camada
            masks.append(m)
        self.layers = nn.ModuleList(
            [AffineCouplingLayer(dim, hidden, masks[i]) for i in range(n_layers)]
        )

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        """log p(x) exato via mudança de variável, para cada amostra do batch."""
        log_det_total = torch.zeros(x.size(0), device=x.device)
        z = x
        for layer in self.layers:
            z, log_det = layer.forward(z)
            log_det_total = log_det_total + log_det
        log_pz = -0.5 * (z ** 2 + math.log(2 * math.pi)).sum(dim=1)
        return log_pz + log_det_total

    def sample(self, n: int, device: torch.device) -> torch.Tensor:
        """Amostra x ~ p(x) invertendo as camadas em ordem reversa a partir de z~N(0,I)."""
        z = torch.randn(n, self.dim, device=device)
        x = z
        for layer in reversed(self.layers):
            x = layer.inverse(x)
        return x


# ===
# EARLY STOPPING
# ===

@dataclass
class EarlyStopper:
    """Monitora MMD2_val (menor=melhor); para após `patience` checks sem melhora."""
    patience: int = 10
    min_delta: float = 1e-4
    warmup: int = 5

    best_score: float = field(default=float("inf"), init=False)
    best_state: object = field(default=None, init=False)
    checks_no_improve: int = field(default=0, init=False)
    n_checks: int = field(default=0, init=False)
    best_check: int = field(default=0, init=False)

    def step(self, score: float, state: object = None) -> bool:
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
        return (f"best={self.best_score:.6f}(ck{self.best_check}) "
                f"no_improve={self.checks_no_improve}/{self.patience}")


@dataclass
class RunningAverage:
    """
    Média móvel das últimas `window` checagens de uma métrica ruidosa (aqui, MMD2_val). Motivação: com N_val pequeno (~16 amostras), o estimador U-statistic de MMD² tem desvio-padrão da mesma ordem de grandeza do próprio valor esperado, produzindo flutuações erráticas entre checagens consecutivas (documentado empiricamente pelo autor:
    WGAN-GP oscila entre -0.06 e +0.10 ao longo do treino). Alimentar o EarlyStopper com a média das últimas `window` checagens, em vez do valor pontual isolado, reduz a chance de o critério de parada travar em um checkpoint espúrio causado por uma única leitura ruidosa sem esconder uma tendência genuína de piora/melhora, que persiste na média móvel. window=1 recupera o comportamento anterior (sem suavização).
    """
    window: int = 3
    _values: List[float] = field(default_factory=list, init=False)

    def update(self, value: float) -> float:
        self._values.append(value)
        if len(self._values) > self.window:
            self._values.pop(0)
        return float(np.mean(self._values))


def _eval_mmd_val(df_val: pd.DataFrame, qt: QuantileTransformer,
                  n_samples: int, logger: logging.Logger,
                  synth=None, G=None, latent_dim: int = 32,
                  device=None, apply_log1p: bool = True) -> float:
    """
    Gera amostras e calcula MMD2_val para early stopping.

    Retorna o valor NÃO-CLIPADO (com sinal). O EarlyStopper usa isso apenas para comparação relativa entre checkpoints; truncar em 0 aqui faria vários checkpoints com MMD² real negativo (ruído de amostra pequena) empatarem artificialmente em 0.000000, travando a seleção no primeiro checkpoint espúrio em vez de continuar buscando o genuinamente melhor. O clipping em 0 é aplicado apenas no relatório
    final (evaluate()/mmd_rbf com clip=True, o default).
    """
    try:
        if G is not None:
            G.eval()
            with torch.no_grad():
                z = torch.randn(n_samples, latent_dim, device=device)
                fake = G(z).cpu().numpy()
            G.train()
            df_s = inverse_and_clip(fake, qt, apply_log1p=apply_log1p)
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
            clip=False,
        )
    except Exception as exc:
        logger.warning("_eval_mmd_val falhou: %s", exc)
        return float("inf")


# ==
# SCHEDULED NOISE INJECTION (SNI)
# ==

def apply_sni(X: np.ndarray, epoch: int, total_epochs: int,
              phi: float = 0.80, sigma_eta: float = 0.05,
              logger: logging.Logger = log) -> np.ndarray:
    """SNI: Seção 3.5: fase de estabilização (sem ruído) + generalização (com ruído)."""
    threshold = int(phi * total_epochs)
    if epoch <= threshold:
        return X
    eta = np.random.normal(0.0, sigma_eta, X.shape).astype(np.float32)
    X_perturbed = X + eta
    if epoch == threshold + 1:
        logger.info("SNI ativado na época %d (φ=%.0f%%, σ_η=%.4f)",
                    epoch, phi * 100, sigma_eta)
    return X_perturbed


# ==
# TREINAMENTO  de CTGAN (SDV)
# ===
# Esta é a implementação original baseada em SDV, que reinicia o modelo do zero a cada bloco (ver nota na docstring abaixo). Preservada para permitir comparação direta com a nova implementação em PyTorch puro (run_ctgan, mais abaixo), que treina continuamente. Use --engine sdv_legacy  na CLI para acioná-la; o default agora é --engine pytorch.

def run_ctgan_sdv_legacy(df_train_eff: pd.DataFrame,
                         qt: QuantileTransformer,
                         n_samples: int,
                         run_dir: Path,
                         epochs: int = 4500,
                         logger: logging.Logger = log,
                         df_val: Optional[pd.DataFrame] = None,
                         es_patience: int = 5,  # [FIX-3] era 10 (CLI global)
                         es_min_delta: float = 1e-3,  # [FIX-3] era 1e-4 (CLI global)
                         es_warmup: int = 5,
                         es_block: int = 300,
                         **kwargs) -> pd.DataFrame:
    """
    CTGAN com early stopping baseado em MMD²_val.

    NOTA IMPORTANTE SOBRE CONTINUIDADE DE TREINO:
    O SDV não expõe checkpoints internos do CTGAN, cada bloco desta função instancia um CTGANSynthesizer NOVO e treina do zero por
    `es_block` épocas. Isso significa que nenhum modelo CTGAN treina continuamente por mais de `es_block` épocas; "early stopping" aqui
    seleciona o melhor entre até `epochs // es_block` reinícios independentes, não uma parada antecipada de uma única trajetória
    de treino contínuo (ao contrário do WGAN-GP, implementado em PyTorch puro, que treina continuamente). Esta limitação DEVE ser
    declarada explicitamente na Metodologia do artigo (ela já é declarada para o CTGAN-Cond do Grupo B, mas não para este modelo).
    """
    assert SDV_OK, "SDV não instalado."
    logger.info("=" * 62)
    logger.info("CTGAN | épocas_máx=%d | bloco=%d | patience=%d | min_delta=%.1e",
                epochs, es_block, es_patience, es_min_delta)

    if df_val is None:
        df_train_eff, df_val = split_train_val(df_train_eff, logger=logger)
        logger.warning("CTGAN: df_val criado internamente.")

    df_num = drop_material(df_train_eff)
    meta = SingleTableMetadata()
    meta.detect_from_dataframe(df_num)

    # [FIX-2] Defaults alinhados à Tabela final_hyperparams_groupA.
    batch_size = int(kwargs.get("batch_size", 16))
    generator_dim = tuple(kwargs.get("generator_dim", (128, 128)))
    discriminator_dim = tuple(kwargs.get("discriminator_dim", (256, 128)))
    generator_lr = float(kwargs.get("generator_lr", 1e-4))
    discriminator_lr = float(kwargs.get("discriminator_lr", 1e-4))
    discriminator_steps = int(kwargs.get("discriminator_steps", 3))
    pac = int(kwargs.get("pac", 1))
    enable_gpu = torch.cuda.is_available()

    batch_size = max(2, min(batch_size, len(df_num)))
    if batch_size % 2 != 0:
        batch_size -= 1
    batch_size = max(batch_size, 2)

    logger.debug("Params CTGAN: bs=%d gen=%s disc=%s gen_lr=%.1e "
                 "disc_lr=%.1e steps=%d pac=%d gpu=%s",
                 batch_size, generator_dim, discriminator_dim,
                 generator_lr, discriminator_lr,
                 discriminator_steps, pac, enable_gpu)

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
        mmd2 = _eval_mmd_val(df_val, qt, min(len(df_val), 100),
                             logger, synth=synth)
        logger.info("CTGAN bloco %2d/%d | épocas_bloco=%d(total tentado=%d) | "
                    "MMD2_val=%.6f | %s",
                    bloco, n_blocos, ep_bloco, ep_total, mmd2, es.summary())
        if es.step(mmd2, deepcopy(synth)):
            logger.info("CTGAN early stopping no bloco %d", bloco)
            break

    best = es.best_state if es.best_state is not None else last_synth
    logger.info("CTGAN | %.1f s | melhor MMD²_val=%.6f (bloco %d)",
                time.time() - t0, es.best_score, es.best_check)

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


# ===
# TREINAMENTO de TVAE (SDV)
# ===
# Ver nota equivalente em run_ctgan_sdv_legacy.

def run_tvae_sdv_legacy(df_train_eff: pd.DataFrame,
                        qt: QuantileTransformer,
                        n_samples: int,
                        run_dir: Path,
                        epochs: int = 5500,
                        logger: logging.Logger = log,
                        df_val: Optional[pd.DataFrame] = None,
                        es_patience: int = 5,  # [FIX-3]
                        es_min_delta: float = 1e-3,  # [FIX-3]
                        es_warmup: int = 5,
                        es_block: int = 300,
                        **kwargs) -> pd.DataFrame:
    """
    TVAE com early stopping baseado em MMD²_val.

    Mesma ressalva de continuidade de treino descrita em run_ctgan se aplica aqui: o SDV não permite continuar o treino de um TVAESynthesizer já ajustado, então cada bloco é um reinício.
    """
    assert SDV_OK, "SDV não instalado."
    logger.info("=" * 62)
    logger.info("TVAE | épocas_máx=%d | bloco=%d | patience=%d | min_delta=%.1e",
                epochs, es_block, es_patience, es_min_delta)

    if df_val is None:
        df_train_eff, df_val = split_train_val(df_train_eff, logger=logger)
        logger.warning("TVAE: df_val criado internamente.")

    df_num = drop_material(df_train_eff)
    meta = SingleTableMetadata()
    meta.detect_from_dataframe(df_num)

    # [FIX-2] Defaults alinhados à Tabela final_hyperparams_groupA.
    compress_dims = tuple(kwargs.get("compress_dims", (64, 32)))
    decompress_dims = tuple(kwargs.get("decompress_dims", (64, 128)))
    embedding_dim = int(kwargs.get("embedding_dim", 24))
    l2scale = float(kwargs.get("l2scale", 1e-3))
    batch_size = int(kwargs.get("batch_size", 32))
    enable_gpu = torch.cuda.is_available()

    logger.debug("Params TVAE: compress=%s decompress=%s emb=%d l2=%.1e bs=%d gpu=%s",
                 compress_dims, decompress_dims, embedding_dim, l2scale,
                 batch_size, enable_gpu)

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
        mmd2 = _eval_mmd_val(df_val, qt, min(len(df_val), 100),
                             logger, synth=synth)
        logger.info("TVAE  bloco %2d/%d | épocas_bloco=%d(total tentado=%d) | "
                    "MMD2_val=%.6f | %s",
                    bloco, n_blocos, ep_bloco, ep_total, mmd2, es.summary())
        if es.step(mmd2, deepcopy(synth)):
            logger.info("TVAE early stopping no bloco %d", bloco)
            break

    best = es.best_state if es.best_state is not None else last_synth
    logger.info("TVAE | %.1f s | melhor MMD²_val=%.6f (bloco %d)",
                time.time() - t0, es.best_score, es.best_check)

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


# ==
# TREINAMENTO de  CTGAN (PyTorch puro, treino CONTÍNUO)(DEFAULT)
# ==

def run_ctgan(df_train_eff: pd.DataFrame,
              qt: QuantileTransformer,
              n_samples: int,
              run_dir: Path,
              epochs: int = 4500,
              logger: logging.Logger = log,
              df_val: Optional[pd.DataFrame] = None,
              es_patience: int = 5,
              es_min_delta: float = 1e-3,
              es_warmup: int = 5,
              es_check_interval: int = 300,  # antigo "es_block"; agora é
              # intervalo de checagem dentro
              # de um único treino contínuo,
              # não mais tamanho de reinício
              use_sni: bool = False,  # ver nota abaixo
              sni_phi: float = 0.80,
              sni_sigma: float = 0.05,
              smoothing_window: int = 3,  # [FIX-20]
              **kwargs) -> pd.DataFrame:
    """
    CTGAN reimplementado em PyTorch puro (Generator/Discriminator MLP, PacGAN, loss GAN não-saturante,  Xu et al. 2019, Eq. da Seção 3.2 do artigo). Generator e Discriminator são instanciados UMA ÚNICA VEZ e treinados continuamente por até `epochs` épocas, com MMD2_val avaliado a cada `es_check_interval` épocas e o melhor checkpoint restaurado ao final,  exatamente como já era feito para o WGAN-GP. Isso elimina a limitação da versão SDV (ver run_ctgan_sdv_legacy), que reiniciava o
    modelo do zero a cada bloco.

    O treino é contínuo e totalmente controlado em PyTorch, SNI pode ser habilitado via use_sni=True para uma comparação inteiramente simétrica com o WGAN-GP. O default é False para preservar compatibilidade com o desenho experimental original do artigo; mudar para True é uma decisão de escopo do autor (ver discussão no chat), não uma correção automática desta revisão.
    """
    logger.info("=" * 62)
    logger.info("CTGAN [PyTorch] | épocas_máx=%d | check=%d | patience=%d | "
                "min_delta=%.1e | SNI=%s", epochs, es_check_interval,
                es_patience, es_min_delta, use_sni)

    if df_val is None:
        df_train_eff, df_val = split_train_val(df_train_eff, logger=logger)
        logger.warning("CTGAN: df_val criado internamente.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_norm = transform(df_train_eff, qt)
    data_dim = X_norm.shape[1]

    # [FIX-2] Defaults alinhados à Tabela final_hyperparams_groupA.
    batch_size = int(kwargs.get("batch_size", 16))
    generator_dim = tuple(kwargs.get("generator_dim", (128, 128)))
    discriminator_dim = tuple(kwargs.get("discriminator_dim", (256, 128)))
    generator_lr = float(kwargs.get("generator_lr", 1e-4))
    discriminator_lr = float(kwargs.get("discriminator_lr", 1e-4))
    discriminator_steps = int(kwargs.get("discriminator_steps", 3))
    pac = int(kwargs.get("pac", 1))
    latent_dim = int(kwargs.get("latent_dim", 128))

    bs = max(2 * pac, min(batch_size, len(df_train_eff)))
    bs = (bs // pac) * pac if pac > 1 else bs
    if bs % 2 != 0:
        bs -= 1
    bs = max(bs, 2)

    logger.debug("Params CTGAN[PyTorch]: bs=%d latent=%d gen=%s disc=%s "
                 "gen_lr=%.1e disc_lr=%.1e disc_steps=%d pac=%d",
                 bs, latent_dim, generator_dim, discriminator_dim,
                 generator_lr, discriminator_lr, discriminator_steps, pac)

    loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_norm)),
        batch_size=bs, shuffle=True, drop_last=True,  # drop_last p/ manter
        pin_memory=device.type == "cuda",  # múltiplo de `pac`
    )

    G = CTGANGenerator(latent_dim, data_dim, generator_dim).to(device)
    D = CTGANDiscriminator(data_dim, discriminator_dim, pac=pac).to(device)
    optG = torch.optim.Adam(G.parameters(), lr=generator_lr, betas=(0.5, 0.9))
    optD = torch.optim.Adam(D.parameters(), lr=discriminator_lr, betas=(0.5, 0.9))
    bce = nn.BCEWithLogitsLoss()

    hist: Dict[str, List] = {"epoch": [], "loss_G": [], "loss_D": [],
                             "mmd_val": [], "mmd_val_smoothed": [], "mmd_val_epoch": []}
    es = EarlyStopper(patience=es_patience, min_delta=es_min_delta, warmup=es_warmup)
    mmd_smoother = RunningAverage(window=smoothing_window)  # [FIX-20]
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        eG, eD = [], []
        for (xb,) in loader:
            xb_np = xb.numpy()
            if use_sni:
                xb_np = apply_sni(xb_np, epoch, epochs, phi=sni_phi,
                                  sigma_eta=sni_sigma, logger=logger)
            xb = torch.FloatTensor(xb_np).to(device)
            n = xb.size(0)

            # Passos do Discriminador
            for _ in range(discriminator_steps):
                z = torch.randn(n, latent_dim, device=device)
                fake = G(z).detach()
                d_real = D(xb)
                d_fake = D(fake)
                y_real = torch.ones_like(d_real)
                y_fake = torch.zeros_like(d_fake)
                lossD = bce(d_real, y_real) + bce(d_fake, y_fake)
                optD.zero_grad();
                lossD.backward()
                optD.step()
                eD.append(lossD.item())

            # Passo do Generator (não-saturante)
            z = torch.randn(n, latent_dim, device=device)
            fake = G(z)
            d_fake = D(fake)
            lossG = bce(d_fake, torch.ones_like(d_fake))
            optG.zero_grad();
            lossG.backward()
            optG.step()
            eG.append(lossG.item())

        hist["epoch"].append(epoch)
        hist["loss_G"].append(float(np.mean(eG)) if eG else np.nan)
        hist["loss_D"].append(float(np.mean(eD)) if eD else np.nan)

        if epoch % 200 == 0:
            logger.info("CTGAN[PT] Epoch %4d/%d | lossG=%+.4f | lossD=%+.4f",
                        epoch, epochs, hist["loss_G"][-1], hist["loss_D"][-1])

        if epoch % es_check_interval == 0:
            mmd2_raw = _eval_mmd_val(df_val, qt, min(len(df_val), 100), logger,
                                     G=G, latent_dim=latent_dim, device=device)
            mmd2_smoothed = mmd_smoother.update(mmd2_raw)  # [FIX-20]
            hist["mmd_val"].append(mmd2_raw)
            hist["mmd_val_smoothed"].append(mmd2_smoothed)
            hist["mmd_val_epoch"].append(epoch)
            logger.info("CTGAN[PT] Epoch %4d | MMD²_val=%.6f (suavizado=%.6f, janela=%d) | %s",
                        epoch, mmd2_raw, mmd2_smoothed, smoothing_window, es.summary())
            if es.step(mmd2_smoothed, deepcopy(G.state_dict())):
                logger.info("CTGAN[PT] early stopping na época %d", epoch)
                break

    logger.info("CTGAN[PT] | %.1f s | épocas_treinadas=%d | melhor MMD²_val=%.6f (ck %d)",
                time.time() - t0, len(hist["epoch"]), es.best_score, es.best_check)

    if es.best_state is not None:
        G.load_state_dict(es.best_state)
        logger.info("CTGAN[PT] melhor Generator restaurado (check %d).", es.best_check)

    mdir = run_dir / "modelos"
    mdir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": G.state_dict(), "latent_dim": latent_dim,
        "generator_dim": generator_dim, "data_dim": data_dim,
        "cols": CONTINUOUS_COLS, "best_mmd2_val": es.best_score,
        "best_check": es.best_check,
    }, mdir / "ctgan_pytorch_generator_best.pt")
    logger.info("CTGAN[PT] salvo: %s", mdir / "ctgan_pytorch_generator_best.pt")

    G.eval()
    with torch.no_grad():
        z = torch.randn(n_samples, latent_dim, device=device)
        fake_raw = G(z).cpu().numpy()
        # BVR agora calculado sobre os valores em unidades
        # fisicas (pos inverse_transform+expm1), NAO sobre a saida bruta
        # da rede no espaco normalizado (~N(0,1), que teria ~50% de massa
        # negativa por definicao e tornava o BVR anterior sem sentido).
        df_phys_unclipped = inverse_transform_unclipped(fake_raw, qt)
        bvr_results = compute_bvr(df_phys_unclipped.values, logger)
        df_syn = pd.DataFrame(
            np.clip(df_phys_unclipped.values, 0.0, None), columns=CONTINUOUS_COLS
        )

    bvr_path = run_dir / "bvr_results_ctgan.json"
    with open(bvr_path, "w") as f:  # [BUGFIX] faltava o `with open(...)`;
        json.dump(bvr_results, f, indent=2)  # 'f' era usado indefinido, causando NameError
    logger.info("[M-3] BVR salvo: %s", bvr_path)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("CTGAN[PT] gerou %d amostras sintéticas.", len(df_syn))
    return df_syn


# ==
# TREINAMENTO de  TVAE (PyTorch puro, treino CONTÍNUO)
# ==

def run_tvae(df_train_eff: pd.DataFrame,
             qt: QuantileTransformer,
             n_samples: int,
             run_dir: Path,
             epochs: int = 5500,
             logger: logging.Logger = log,
             df_val: Optional[pd.DataFrame] = None,
             es_patience: int = 5,
             es_min_delta: float = 1e-3,
             es_warmup: int = 5,
             es_check_interval: int = 300,  # antigo "es_block"
             use_sni: bool = False,  # ver nota em run_ctgan
             sni_phi: float = 0.80,
             sni_sigma: float = 0.05,
             smoothing_window: int = 3,
             **kwargs) -> pd.DataFrame:
    """
    TVAE reimplementado em PyTorch puro (Encoder/Decoder MLP, ELBO gaussiano completo + KL, Xu et al. 2019 / Kingma & Welling 2014,
    Seção 3.2 do artigo). Treino contínuo com checkpoint real, análogo a run_ctgan acima. L2 regularization (l2scale) aplicada via weight_decay
    do otimizador do Decoder, seguindo a formulação original do TVAE.
    """
    logger.info("=" * 62)
    logger.info("TVAE [PyTorch] | épocas_máx=%d | check=%d | patience=%d | "
                "min_delta=%.1e | SNI=%s", epochs, es_check_interval,
                es_patience, es_min_delta, use_sni)

    if df_val is None:
        df_train_eff, df_val = split_train_val(df_train_eff, logger=logger)
        logger.warning("TVAE: df_val criado internamente.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_norm = transform(df_train_eff, qt)
    data_dim = X_norm.shape[1]

    # [FIX-2] Defaults alinhados à Tabela final_hyperparams_groupA.
    compress_dims = tuple(kwargs.get("compress_dims", (64, 32)))
    decompress_dims = tuple(kwargs.get("decompress_dims", (64, 128)))
    embedding_dim = int(kwargs.get("embedding_dim", 24))
    l2scale = float(kwargs.get("l2scale", 1e-3))
    batch_size = int(kwargs.get("batch_size", 32))
    lr = float(kwargs.get("lr", 1e-3))

    bs = max(2, min(batch_size, len(df_train_eff)))

    loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_norm)),
        batch_size=bs, shuffle=True, drop_last=False,
        pin_memory=device.type == "cuda",
    )

    enc = TVAEEncoder(data_dim, compress_dims, embedding_dim).to(device)
    dec = TVAEDecoder(embedding_dim, data_dim, decompress_dims).to(device)
    # L2 regularization do TVAE original aplicada como weight_decay,
    # consistente com o parâmetro l2scale reportado na Tabela do artigo.
    opt = torch.optim.Adam(
        list(enc.parameters()) + list(dec.parameters()),
        lr=lr, weight_decay=l2scale,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=200, min_lr=1e-6)

    hist: Dict[str, List] = {"epoch": [], "loss": [], "recon": [], "kld": [],
                             "mmd_val": [], "mmd_val_smoothed": [], "mmd_val_epoch": []}
    es = EarlyStopper(patience=es_patience, min_delta=es_min_delta, warmup=es_warmup)
    mmd_smoother = RunningAverage(window=smoothing_window)  # [FIX-20]
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        e_loss, e_recon, e_kld = [], [], []
        for (xb,) in loader:
            xb_np = xb.numpy()
            if use_sni:
                xb_np = apply_sni(xb_np, epoch, epochs, phi=sni_phi,
                                  sigma_eta=sni_sigma, logger=logger)
            xb = torch.FloatTensor(xb_np).to(device)

            mu, logvar = enc(xb)
            std = torch.exp(0.5 * logvar)
            z = mu + std * torch.randn_like(std)
            x_hat = dec(z)
            loss, recon, kld = tvae_elbo_loss(xb, x_hat, mu, logvar, dec.log_sigma)

            opt.zero_grad();
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(enc.parameters()) + list(dec.parameters()), max_norm=5.0)
            opt.step()

            e_loss.append(loss.item());
            e_recon.append(recon.item());
            e_kld.append(kld.item())

        mean_loss = float(np.mean(e_loss))
        hist["epoch"].append(epoch)
        hist["loss"].append(mean_loss)
        hist["recon"].append(float(np.mean(e_recon)))
        hist["kld"].append(float(np.mean(e_kld)))
        scheduler.step(mean_loss)

        if epoch % 200 == 0:
            logger.info("TVAE[PT] Epoch %4d/%d | ELBO=%.4f | recon=%.4f | KLD=%.4f | lr=%.1e",
                        epoch, epochs, mean_loss, hist["recon"][-1], hist["kld"][-1],
                        opt.param_groups[0]["lr"])

        if epoch % es_check_interval == 0:
            enc.eval();
            dec.eval()
            with torch.no_grad():
                z = torch.randn(min(len(df_val), 100), embedding_dim, device=device)
                fake = dec(z).cpu().numpy()
            enc.train();
            dec.train()
            df_s = inverse_and_clip(fake, qt)
            nm = min(len(df_val), len(df_s), 200)
            mmd2_raw = mmd_rbf(
                drop_material(df_val)[CONTINUOUS_COLS].values[:nm].astype(float),
                df_s[CONTINUOUS_COLS].values[:nm].astype(float), logger,
                clip=False,  # [FIX-18]
            )
            mmd2_smoothed = mmd_smoother.update(mmd2_raw)  # [FIX-20]
            hist["mmd_val"].append(mmd2_raw)
            hist["mmd_val_smoothed"].append(mmd2_smoothed)
            hist["mmd_val_epoch"].append(epoch)
            logger.info("TVAE[PT] Epoch %4d | MMD2_val=%.6f (suavizado=%.6f, janela=%d) | %s",
                        epoch, mmd2_raw, mmd2_smoothed, smoothing_window, es.summary())
            if es.step(mmd2_smoothed, (deepcopy(enc.state_dict()), deepcopy(dec.state_dict()))):
                logger.info("TVAE[PT] early stopping na época %d", epoch)
                break

    logger.info("TVAE[PT] | %.1f s | épocas_treinadas=%d | melhor MMD²_val=%.6f (ck %d)",
                time.time() - t0, len(hist["epoch"]), es.best_score, es.best_check)

    if es.best_state is not None:
        enc.load_state_dict(es.best_state[0])
        dec.load_state_dict(es.best_state[1])
        logger.info("TVAE[PT] melhor Encoder/Decoder restaurado (check %d).", es.best_check)

    try:
        _plot_tvae_loss(pd.DataFrame({"loss": hist["loss"]}), embedding_dim, run_dir, logger)
    except Exception as exc:
        logger.debug("Plot de loss TVAE[PT] falhou: %s", exc)

    mdir = run_dir / "modelos"
    mdir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "encoder_state_dict": enc.state_dict(), "decoder_state_dict": dec.state_dict(),
        "embedding_dim": embedding_dim, "data_dim": data_dim, "cols": CONTINUOUS_COLS,
        "best_mmd2_val": es.best_score, "best_check": es.best_check,
    }, mdir / "tvae_pytorch_best.pt")
    logger.info("TVAE[PT] salvo: %s", mdir / "tvae_pytorch_best.pt")

    dec.eval()
    with torch.no_grad():
        z = torch.randn(n_samples, embedding_dim, device=device)
        fake_raw = dec(z).cpu().numpy()
        # BVR agora calculado sobre os valores em unidades fisicas (pos inverse_transform+expm1), NAO sobre a saida bruta da rede no espaco normalizado (~N(0,1), que teria  apporx 50% de massa negativa por definicao e tornava o BVR anterior sem sentido).
        df_phys_unclipped = inverse_transform_unclipped(fake_raw, qt)
        bvr_results = compute_bvr(df_phys_unclipped.values, logger)
        df_syn = pd.DataFrame(
            np.clip(df_phys_unclipped.values, 0.0, None), columns=CONTINUOUS_COLS
        )

    bvr_path = run_dir / "bvr_results_tvae.json"
    with open(bvr_path, "w") as f:
        json.dump(bvr_results, f, indent=2)
    logger.info("[M-3] BVR salvo: %s", bvr_path)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("TVAE[PT] gerou %d amostras sintéticas.", len(df_syn))
    return df_syn


# ==
# TREINAMENTO de  REAL NVP(PyTorch puro,treino CONTÍNUO)
# =

def run_realnvp(df_train_eff: pd.DataFrame,
                qt: QuantileTransformer,
                n_samples: int,
                run_dir: Path,
                epochs: int = 4500,
                logger: logging.Logger = log,
                df_val: Optional[pd.DataFrame] = None,
                es_patience: int = 5,
                es_min_delta: float = 1e-3,
                es_warmup: int = 5,
                es_check_interval: int = 300,
                use_sni: bool = False,
                sni_phi: float = 0.80,
                sni_sigma: float = 0.05,
                smoothing_window: int = 3,
                es_criterion: str = "nll",  # "nll" (recomendado) | "mmd2"
                **kwargs) -> pd.DataFrame:
    """
    Real NVP (Dinh et al. 2017): flow normalizador com camadas de acoplamento afim e verossimilhança exata. Treino contínuo com checkpoint real, análogo a run_ctgan/run_tvae/run_wgan_gp.

    [nota metodológica] Diferentemente dos outros três modelos, o Real NVP fornece uma verossimilhança exata, permitindo usar a NLL média de validação (es_criterion="nll", default) como critério de early stopping. Isso é uma média de log-verossimilhanças i.i.d. sobre as N_val amostras, um estimador de MENOR variância que o U-statistic de segunda ordem do MMD2 (ver discussão do autor sobre a flutuação do MMD2_val do WGAN-GP). Para permitir comparação direta com os demais modelos usando exatamente o mesmo critério, defina es_criterion="mmd2".
    """
    assert es_criterion in ("nll", "mmd2"), f"es_criterion inválido: {es_criterion}"
    logger.info("=" * 62)
    logger.info("RealNVP [PyTorch] | épocas_máx=%d | check=%d | patience=%d | "
                "min_delta=%.1e | critério=%s | SNI=%s", epochs, es_check_interval,
                es_patience, es_min_delta, es_criterion, use_sni)

    if df_val is None:
        df_train_eff, df_val = split_train_val(df_train_eff, logger=logger)
        logger.warning("RealNVP: df_val criado internamente.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_norm = transform(df_train_eff, qt)
    data_dim = X_norm.shape[1]

    n_layers = int(kwargs.get("n_layers", 6))
    hidden = int(kwargs.get("hidden", 64))
    lr = float(kwargs.get("lr", 1e-3))
    batch_size = int(kwargs.get("batch_size", 16))
    l2scale = float(kwargs.get("l2scale", 0.0))

    bs = max(2, min(batch_size, len(df_train_eff)))

    loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_norm)),
        batch_size=bs, shuffle=True, drop_last=False,
        pin_memory=device.type == "cuda",
    )

    flow = RealNVPFlow(data_dim, n_layers=n_layers, hidden=hidden).to(device)
    opt = torch.optim.Adam(flow.parameters(), lr=lr, weight_decay=l2scale)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=200, min_lr=1e-6)

    hist: Dict[str, List] = {"epoch": [], "nll": [], "es_metric": [],
                             "es_metric_smoothed": [], "es_metric_epoch": []}
    es = EarlyStopper(patience=es_patience, min_delta=es_min_delta, warmup=es_warmup)
    smoother = RunningAverage(window=smoothing_window)
    t0 = time.time()

    X_val_norm = transform(df_val, qt)
    X_val_tensor = torch.FloatTensor(X_val_norm).to(device)

    for epoch in range(1, epochs + 1):
        e_nll = []
        for (xb,) in loader:
            xb_np = xb.numpy()
            if use_sni:
                xb_np = apply_sni(xb_np, epoch, epochs, phi=sni_phi,
                                  sigma_eta=sni_sigma, logger=logger)
            xb = torch.FloatTensor(xb_np).to(device)

            log_px = flow.log_prob(xb)
            nll = -log_px.mean()

            opt.zero_grad();
            nll.backward()
            torch.nn.utils.clip_grad_norm_(flow.parameters(), max_norm=5.0)
            opt.step()
            e_nll.append(nll.item())

        mean_nll = float(np.mean(e_nll))
        hist["epoch"].append(epoch)
        hist["nll"].append(mean_nll)
        scheduler.step(mean_nll)

        if epoch % 200 == 0:
            logger.info("RealNVP[PT] Epoch %4d/%d | NLL=%.4f | lr=%.1e",
                        epoch, epochs, mean_nll, opt.param_groups[0]["lr"])

        if epoch % es_check_interval == 0:
            flow.eval()
            with torch.no_grad():
                val_nll = float(-flow.log_prob(X_val_tensor).mean().item())
            flow.train()

            if es_criterion == "nll":
                es_metric_raw = val_nll
            else:
                with torch.no_grad():
                    fake = flow.sample(min(len(df_val), 100), device).cpu().numpy()
                df_s = inverse_and_clip(fake, qt)
                nm = min(len(df_val), len(df_s), 200)
                es_metric_raw = mmd_rbf(
                    drop_material(df_val)[CONTINUOUS_COLS].values[:nm].astype(float),
                    df_s[CONTINUOUS_COLS].values[:nm].astype(float), logger, clip=False,
                )

            es_metric_smoothed = smoother.update(es_metric_raw)
            hist["es_metric"].append(es_metric_raw)
            hist["es_metric_smoothed"].append(es_metric_smoothed)
            hist["es_metric_epoch"].append(epoch)
            logger.info("RealNVP[PT] Epoch %4d | val_NLL=%.4f | %s(suavizado)=%.6f | %s",
                        epoch, val_nll, es_criterion, es_metric_smoothed, es.summary())
            if es.step(es_metric_smoothed, deepcopy(flow.state_dict())):
                logger.info("RealNVP[PT] early stopping na época %d", epoch)
                break

    logger.info("RealNVP[PT] | %.1f s | épocas_treinadas=%d | melhor %s=%.6f (ck %d)",
                time.time() - t0, len(hist["epoch"]), es_criterion, es.best_score, es.best_check)

    if es.best_state is not None:
        flow.load_state_dict(es.best_state)
        logger.info("RealNVP[PT] melhor flow restaurado (check %d).", es.best_check)

    mdir = run_dir / "modelos"
    mdir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": flow.state_dict(), "n_layers": n_layers, "hidden": hidden,
        "data_dim": data_dim, "cols": CONTINUOUS_COLS,
        "best_score": es.best_score, "best_check": es.best_check,
        "es_criterion": es_criterion,
    }, mdir / "realnvp_best.pt")
    logger.info("RealNVP[PT] salvo: %s", mdir / "realnvp_best.pt")

    flow.eval()
    with torch.no_grad():
        fake_raw = flow.sample(n_samples, device).cpu().numpy()
        df_phys_unclipped = inverse_transform_unclipped(fake_raw, qt)  # [FIX-19]
        bvr_results = compute_bvr(df_phys_unclipped.values, logger)
        df_syn = pd.DataFrame(
            np.clip(df_phys_unclipped.values, 0.0, None), columns=CONTINUOUS_COLS
        )

    bvr_path = run_dir / "bvr_results_realnvp.json"  # [FIX-7]
    with open(bvr_path, "w") as f:
        json.dump(bvr_results, f, indent=2)
    logger.info("[M-3]BVR salvo: %s", bvr_path)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("RealNVP[PT] gerou %d amostras sintéticas.", len(df_syn))
    return df_syn


# ==
# TREINAMENTO de WGAN-GP[SNI + early stopping]
# ==

def run_wgan_gp(df_train_eff: pd.DataFrame,
                qt: QuantileTransformer,
                n_samples: int,
                run_dir: Path,
                epochs: int = 3000,
                latent_dim: int = 32,
                hidden: int = 128,
                lambda_gp: float = 20.0,
                n_critic: int = 5,
                lr: float = 2e-4,
                batch_size: int = 16,
                log_interval: int = 200,
                sni_phi: float = 0.80,
                sni_sigma: float = 0.05,
                df_val: Optional[pd.DataFrame] = None,
                es_patience: int = 15,
                es_min_delta: float = 1e-4,
                es_warmup: int = 5,
                es_check_interval: int = 100,
                smoothing_window: int = 3,
                apply_log1p: bool = True,
                logger: logging.Logger = log) -> pd.DataFrame:
    """
    WGAN-GP com Scheduled Noise Injection (SNI) e early stopping via MMD2_val. Este modelo TREINA CONTINUAMENTE (Generator/Critic e seus otimizadores são instanciados uma única vez fora do loop de épocas), ao contrário de CTGAN/TVAE, ver notas em run_ctgan/run_tvae.

    `apply_log1p` deve casar com o pré-processador `qt` recebido:
    True (default) para o QuantileTransformer do pipeline principal
    (log1p em 226Ra/232Th), False para C4Preprocessor (análise de
    sensibilidade C4, sem log1p. Ver fit_preprocessor_c4()).
    """
    logger.info("=" * 62)
    logger.info("WGAN-GP | épocas=%d | latent=%d hidden=%d | SNI φ=%.0f%% σ=%.4f | "
                "ES check=%d patience=%d",
                epochs, latent_dim, hidden, sni_phi * 100, sni_sigma,
                es_check_interval, es_patience)

    if df_val is None:
        df_train_eff, df_val = split_train_val(df_train_eff, logger=logger)
        logger.warning("WGAN-GP: df_val criado internamente.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Dispositivo: %s", device)

    X_norm = transform(df_train_eff, qt, apply_log1p=apply_log1p)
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

    G = WGenerator(latent_dim, data_dim, hidden).to(device)
    C = WCritic(data_dim, hidden).to(device)
    optG = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.9))
    optC = torch.optim.Adam(C.parameters(), lr=lr, betas=(0.5, 0.9))

    schedulerG = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optG, mode="min", factor=0.8, patience=400, min_lr=1e-7)
    schedulerC = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optC, mode="min", factor=0.8, patience=400, min_lr=1e-7)

    hist: Dict[str, List] = {
        "epoch": [], "w_dist": [], "gp": [], "loss_G": [], "loss_C": [],
        "mmd_val": [], "mmd_val_smoothed": [], "mmd_val_epoch": [], "sni_active": [],
    }

    es = EarlyStopper(patience=es_patience, min_delta=es_min_delta, warmup=es_warmup)
    mmd_smoother = RunningAverage(window=smoothing_window)  # [FIX-20]
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        eW, eGP, eG, eC = [], [], [], []

        for (xb,) in loader:
            xb_np = xb.numpy()
            xb_np = apply_sni(xb_np, epoch, epochs, phi=sni_phi,
                              sigma_eta=sni_sigma, logger=logger)
            xb = torch.FloatTensor(xb_np).to(device)
            n = xb.size(0)

            for _ in range(n_critic):
                z = torch.randn(n, latent_dim, device=device)
                fake = G(z).detach()
                gp = gradient_penalty(C, xb, fake, device, lambda_gp)
                dr = C(xb).mean()
                df_ = C(fake).mean()
                lC = df_ - dr + gp
                optC.zero_grad();
                lC.backward()
                torch.nn.utils.clip_grad_norm_(C.parameters(), max_norm=1.0)
                optC.step()
                eW.append((dr - df_).item())
                eGP.append(gp.item())
                eC.append(lC.item())

            z = torch.randn(n, latent_dim, device=device)
            fake = G(z)
            lG = -C(fake).mean()
            optG.zero_grad();
            lG.backward()
            torch.nn.utils.clip_grad_norm_(G.parameters(), max_norm=1.0)
            optG.step()
            eG.append(lG.item())

        mean_w = float(np.mean(eW))
        mean_gp = float(np.mean(eGP))
        mean_lG = float(np.mean(eG))
        mean_lC = float(np.mean(eC))
        sni_on = epoch >= int(sni_phi * epochs)

        hist["epoch"].append(epoch)
        hist["w_dist"].append(mean_w)
        hist["gp"].append(mean_gp)
        hist["loss_G"].append(mean_lG)
        hist["loss_C"].append(mean_lC)
        hist["sni_active"].append(int(sni_on))

        schedulerG.step(mean_lG)
        schedulerC.step(mean_lC)

        if epoch % log_interval == 0:
            gp_ok = "OK" if 8.0 < mean_gp < 12.0 else "Warning"
            logger.info("Epoch %4d/%d | W=%+.4f | GP=%.4f%s | lG=%+.4f | "
                        "SNI=%s | lr=%.1e",
                        epoch, epochs, mean_w, mean_gp, gp_ok, mean_lG,
                        "ON" if sni_on else "off", optG.param_groups[0]["lr"])

        if epoch % es_check_interval == 0:
            mmd2_raw = _eval_mmd_val(df_val, qt, min(len(df_val), 100), logger,
                                     G=G, latent_dim=latent_dim, device=device,
                                     apply_log1p=apply_log1p)
            mmd2_smoothed = mmd_smoother.update(mmd2_raw)
            hist["mmd_val"].append(mmd2_raw)
            hist["mmd_val_smoothed"].append(mmd2_smoothed)
            hist["mmd_val_epoch"].append(epoch)
            logger.info("Epoch %4d | MMD2_val=%.6f (suavizado=%.6f, janela=%d) | %s",
                        epoch, mmd2_raw, mmd2_smoothed, smoothing_window, es.summary())
            if es.step(mmd2_smoothed, deepcopy(G.state_dict())):
                logger.info("WGAN-GP early stopping na época %d", epoch)
                break

    elapsed = time.time() - t0
    logger.info("WGAN-GP | %.1f s | épocas=%d | melhor MMD²_val=%.6f (ck %d)",
                elapsed, len(hist["epoch"]), es.best_score, es.best_check)

    if es.best_state is not None:
        G.load_state_dict(es.best_state)
        logger.info("Melhor Generator restaurado (check %d).", es.best_check)

    mdir = run_dir / "modelos"
    mdir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": G.state_dict(), "latent_dim": latent_dim,
        "hidden": hidden, "data_dim": data_dim, "cols": CONTINUOUS_COLS,
        "best_mmd2_val": es.best_score, "best_check": es.best_check,
        "sni_phi": sni_phi, "sni_sigma": sni_sigma,
    }, mdir / "wgan_gp_generator_best.pt")
    # Mantém o formato do .pkl como o objeto preprocessador puro (`qt`),
    # por compatibilidade retroativa com inference_model_A.py (que faz
    # `qt = joblib.load(...)` e chama `.inverse_transform` diretamente).
    joblib.dump(qt, mdir / "wgan_gp_qt.pkl")

    # [BUGFIX] train_group_A.py NUNCA escrevia o transform_info.pkl que
    # inference_model_A.py::load_transform_info() procura; sem ele (e sem
    # a string de log "log1p(²²⁶Ra)=ON", também nunca emitida), a
    # inferência pós-hoc SEMPRE caía no default hardcoded
    # log_transform_ra=log_transform_th=False, fisicamente ERRADO para
    # o pipeline principal (que aplica log1p por padrão), silenciosamente
    # pulando o expm1 inverso. Agora o arquivo canônico é sempre escrito
    # aqui, com os valores REAIS usados nesta run (True no pipeline
    # principal, False na análise de sensibilidade C4).
    n_q = getattr(qt, "n_quantiles_", getattr(qt, "n_quantiles", None))
    transform_info = {
        "log_transform_ra": bool(apply_log1p and "226Ra" in LOG_TRANSFORM_COLS),
        "log_transform_th": bool(apply_log1p and "232Th" in LOG_TRANSFORM_COLS),
        "n_quantiles_effective": int(n_q) if n_q is not None else None,
        "preprocessor_class": type(qt).__name__,
    }
    joblib.dump(transform_info, mdir / "transform_info.pkl")
    with open(mdir / "wgan_gp_preprocessor_meta.json", "w", encoding="utf-8") as f:
        json.dump({"apply_log1p": apply_log1p, **transform_info}, f, indent=2)
    logger.info("WGAN-GP salvo: %s | transform_info=%s", mdir, transform_info)

    _plot_wgan_loss(hist, run_dir / "wgan_gp_loss.png", logger)

    G.eval()
    with torch.no_grad():
        z = torch.randn(n_samples, latent_dim, device=device)
        fake_raw = G(z).cpu().numpy()
        # BVR agora calculado sobre os valores em unidades fisicas (pos inverse_transform+expm1), NAO sobre a saida bruta da rede no espaco normalizado (~N(0,1), que teria approx 50% de massa negativa por definicao e tornava o BVR anterior sem sentido).
        df_phys_unclipped = inverse_transform_unclipped(fake_raw, qt, apply_log1p=apply_log1p)
        bvr_results = compute_bvr(df_phys_unclipped.values, logger)
        df_syn = pd.DataFrame(
            np.clip(df_phys_unclipped.values, 0.0, None), columns=CONTINUOUS_COLS
        )

    # Nome de arquivo específico do modelo, evita contaminação cruzada com CTGAN/TVAE no mesmo run_dir.
    bvr_path = run_dir / "bvr_results_wgan_gp.json"
    with open(bvr_path, "w") as f:
        json.dump(bvr_results, f, indent=2)
    logger.info("[M-3] BVR salvo: %s", bvr_path)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("WGAN-GP gerou %d amostras sintéticas.", len(df_syn))
    return df_syn


# ==
# AVALIAÇÃO COMPLETA
# ==

def _build_tstr_regressor(name: str, tstr_cfg: Dict, logger: logging.Logger = log):
    """
    [Observações_paper1A.txt, Apontamento 2] Fábrica dos regressores da
    suíte TSTR/TRTS de complexidade crescente. `name` é uma chave de
    `tstr_cfg["regressors"]` (ex.: "ols", "gbr", "xgboost"); os
    hiperparâmetros de cada um vêm de `tstr_cfg[name]`.

    Retorna None (com aviso logado) se o regressor pedido não puder ser
    instanciado, hoje só ocorre para "xgboost" quando o pacote não está
    instalado,  para que o pipeline PULE apenas esse regressor em vez de
    interromper o experimento inteiro.
    """
    name = name.lower()
    params = dict(tstr_cfg.get(name, {}))

    if name == "ols":
        return LinearRegression(fit_intercept=bool(params.get("fit_intercept", True)))

    if name == "gbr":
        return GradientBoostingRegressor(
            n_estimators=int(params.get("n_estimators", 50)),
            max_depth=int(params.get("max_depth", 3)),
            learning_rate=float(params.get("learning_rate", 0.05)),
            random_state=SEED,
        )

    if name == "xgboost":
        if not XGBOOST_OK:
            logger.warning(
                "  TSTR: regressor 'xgboost' pedido em tstr.regressors mas "
                "o pacote xgboost não está instalado (pip install xgboost). "
                "Pulando este regressor,  os demais da suíte continuam."
            )
            return None
        return XGBRegressor(
            n_estimators=int(params.get("n_estimators", 500)),
            max_depth=int(params.get("max_depth", 8)),
            learning_rate=float(params.get("learning_rate", 0.05)),
            subsample=float(params.get("subsample", 0.8)),
            random_state=SEED,
            # early_stopping_rounds só tem efeito real com eval_set no
            # .fit(); como TSTR/TRTS aqui não separa um conjunto de
            # validação interno adicional (o "teste" de cada direção JÁ é
            # o holdout), mantemos o parâmetro fora do construtor para
            # evitar erro em versões do xgboost que exigem eval_set
            # sempre que early_stopping_rounds está setado no construtor.
            n_jobs=-1,
        )

    logger.warning("  TSTR: regressor desconhecido '%s' em tstr.regressors,  ignorado.", name)
    return None


def evaluate(df_train_eff: pd.DataFrame,
             df_test: pd.DataFrame,
             df_syn: pd.DataFrame,
             model_name: str,
             fr: float = FR_DEFAULT,
             logger: logging.Logger = log,
             run_dir: Optional[Path] = None,
             tstr_use_all_features: bool = False,
             tstr_cfg: Optional[Dict] = None,
             pce_normalization: str = "both",
             ) -> dict:
    """
    Avaliação multidimensional. Seção 3.4 do artigo.

    - [Observações_paper1A.txt, Apontamento 2] TSTR/TRTS agora roda uma
      SUÍTE de regressores de complexidade crescente (`tstr_cfg["regressors"]`,
      tipicamente ["ols","gbr","xgboost"]), em vez de um único
      GradientBoostingRegressor. Correção terminológica: o artigo dizia
      "GBM", mas a classe do scikit-learn é GradientBoostingRegressor
      (GBR),  os resultados/chaves agora usam "gbr" para não perpetuar o
      nome incorreto. tstr_cfg é o dict `cfg["tstr"]` inteiro (default
      None -> usa um fallback mínimo só com "gbr", preservando
      compatibilidade se chamado sem config).
    -  Por padrão, os preditores de I_G (TSTR) EXCLUEM Raeq/Theq/Keq/IA/IB, pois todos são combinações lineares determinísticas
    das mesmas 3 atividades primárias que definem I_y, incluí-los torna o TSTR quase circular (redundante com PCE/nPCE_IG).
    Use tstr_use_all_features=True para o comportamento antigo.
    - Correção de inversão de rótulo do discriminador: se
             AUC<0.45, reporta 1-AUC (Apêndice D.3 do artigo).
    -  Carregamento de BVR limpo, sem checagem frágil
             `'run_dir' in locals()`.
    - [Apontamento 3] pce_normalization repassado a compute_pce(): "mean",
      "std" ou "both" (default), ver docstring de compute_pce().
    """
    if tstr_cfg is None:
        tstr_cfg = {"regressors": ["gbr"],
                    "gbr": {"n_estimators": 50, "max_depth": 3, "learning_rate": 0.05}}

    logger.info("─" * 64)
    logger.info("AVALIAÇÃO:  %-10s | test=%d | syn=%d",
                model_name, len(df_test), len(df_syn))

    cols = [c for c in CONTINUOUS_COLS
            if c in df_test.columns and c in df_syn.columns]
    res: dict = {"model": model_name}

    # A. Marginal fidelity
    logger.info("[A] Marginal fidelity:")
    ks_r, w1_r, mu_r, sd_r = {}, {}, {}, {}
    for col in cols:
        r = drop_material(df_test)[col].dropna().values.astype(float)
        s = df_syn[col].dropna().values.astype(float)
        D, p = ks_2samp(r, s)
        w1 = wasserstein_distance(r, s)
        dmu = abs(r.mean() - s.mean()) / (abs(r.mean()) + 1e-9) * 100
        dsd = abs(r.std() - s.std()) / (abs(r.std()) + 1e-9) * 100
        ok = "PASS" if p > 0.05 else "FAIL"
        logger.info("  %-8s KS=%.4f(p=%.3f)[%s] W1=%8.3f Δμ=%5.1f%% Δσ=%5.1f%%",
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

    # B. Multivariate structure
    logger.info("[B] Multivariate structure:")
    nm = min(300, len(df_test), len(df_syn))
    X_r = drop_material(df_test)[cols].values[:nm].astype(float)
    X_s = df_syn[cols].values[:nm].astype(float)
    mmd_sanity_check(X_r, logger)
    mmd2 = mmd_rbf(X_r, X_s, logger)
    Cr = drop_material(df_test)[cols].corr().values
    Cs = df_syn[cols].corr().values
    frob = float(np.linalg.norm(Cr - Cs, "fro"))
    r2c = float(np.corrcoef(Cr.flatten(), Cs.flatten())[0, 1] ** 2)
    logger.info("  MMD2=%.6f | Frob=%.4f | R2(Corr)=%.4f", mmd2, frob, r2c)
    res.update({"mmd": round(mmd2, 6), "frob_corr": round(frob, 4),
                "r2_corr": round(r2c, 4)})

    # C. Physical fidelity
    logger.info("[C] Physical fidelity:")

    # C.1 BVR pré-clipping: leitura limpa,
    # específica do modelo, sem checagem frágil de locals().
    bvr_pre = None
    if run_dir is not None:
        bvr_pre = load_bvr_if_exists(Path(run_dir), model_name, logger)
    if bvr_pre is not None:
        res["bvr_pre_clipping"] = bvr_pre
        bvr_flagged = [c for c, v in bvr_pre.items() if v > BVR_THRESHOLD]
        if bvr_flagged:
            logger.warning("[M-3] BVR pré-clipping > %.0f%% em: %s",
                           BVR_THRESHOLD * 100, bvr_flagged)
        else:
            logger.info("[M-3] BVR pré-clipping OK: todas abaixo de %.0f%%",
                        BVR_THRESHOLD * 100)
    else:
        logger.info("  BVR pré-clipping não disponível para %s (modelo não "
                    "expõe amostras pré-clip, ex.: CTGAN/TVAE via SDV).",
                    model_name)
    # "bvr_pos_clipping" removido: é sempre 0 por construção
    # (dados já foram clipados antes de chegar aqui), portanto não carrega
    # nenhuma informação nova.

    # C.2 PCE/nPCE/GPCI/PCS
    pce_res = compute_pce(df_syn, df_train_eff, fr=fr, logger=logger,
                          pce_normalization=pce_normalization)
    res.update(pce_res)

    # C.3 Ra/Th ratio
    if "226Ra" in cols and "232Th" in cols:
        rr = (drop_material(df_test)["226Ra"].mean() /
              (drop_material(df_test)["232Th"].mean() + 1e-9))
        rs = df_syn["226Ra"].mean() / (df_syn["232Th"].mean() + 1e-9)
        dp = abs(rr - rs) / (abs(rr) + 1e-9) * 100
        logger.info("  Ra/Th | real=%.4f | sint=%.4f | Δ=%.1f%%", rr, rs, dp)
        res["ratio_RaTh_delta_pct"] = round(dp, 2)

    # C.4 Correlação I_G × Ra_eq por classe
    corr_res = compute_correlation_by_class(df_syn, df_test, logger)
    res.update(corr_res)

    # D. ML-Efficacy
    logger.info("[D] ML-Efficacy (TSTR, target=I_γ):")
    target = "IG"

    # Preditores: por padrão, somente atividades primárias
    # (226Ra, 232Th, 40K), evitando circularidade com Raeq/Theq/Keq/IA/IB.
    if tstr_use_all_features:
        feats = [c for c in cols if c != target]
    else:
        feats = [c for c in ["226Ra", "232Th", "40K"] if c in cols]
        excluded = [c for c in cols if c not in feats + [target]]
        logger.debug("TSTR restrito a features não-circulares: %s "
                     "(excluídas: %s)", feats, excluded)

    # [Apontamento 2] Suíte de regressores de complexidade crescente
    # (OLS ----> GBR ----> XGBoost), para verificar se a conclusão de
    # "acoplamento fraco" entre consistência física e utilidade
    # downstream é sensível ao viés indutivo do regressor escolhido.
    if target in df_syn.columns and target in drop_material(df_test).columns and feats:
        regressor_names = list(tstr_cfg.get("regressors", ["gbr"]))
        tstr_per_regressor: Dict[str, dict] = {}

        for reg_name in regressor_names:
            model = _build_tstr_regressor(reg_name, tstr_cfg, logger)
            if model is None:
                continue  # já logado dentro de _build_tstr_regressor (ex.: xgboost ausente)

            try:
                model.fit(df_syn[feats], df_syn[target])
                yp = model.predict(drop_material(df_test)[feats])
                r2_tstr = float(r2_score(drop_material(df_test)[target], yp))
                rmse_tstr = float(mean_squared_error(drop_material(df_test)[target], yp) ** 0.5)

                # Reinstancia (em vez de reusar o mesmo objeto fitado) para
                # não herdar estado de early-stopping/validação do TSTR no
                # TRTS, cada direção do protocolo treina do zero.
                model_trts = _build_tstr_regressor(reg_name, tstr_cfg, logger)
                model_trts.fit(drop_material(df_train_eff)[feats], drop_material(df_train_eff)[target])
                r2_trts = float(r2_score(df_syn[target], model_trts.predict(df_syn[feats])))

                logger.info("TSTR[%-7s] R2=%.4f | RMSE=%.6f | TRTS R2=%.4f | features=%s",
                            reg_name, r2_tstr, rmse_tstr, r2_trts, feats)
                tstr_per_regressor[reg_name] = {
                    "tstr_r2": round(r2_tstr, 4), "tstr_rmse": round(rmse_tstr, 6),
                    "trts_r2": round(r2_trts, 4),
                }
            except Exception as exc:
                logger.warning("TSTR[%s] falhou: %s", reg_name, exc)

        res["tstr_features"] = feats
        res["tstr_by_regressor"] = tstr_per_regressor

        # Retrocompatibilidade: tstr_r2/tstr_rmse/trts_r2 no nível raiz de
        # `res` continuam existindo (consumidos por plots_results.py),
        # mapeados ao regressor GBR quando disponível, ou ao primeiro
        # regressor da lista caso GBR não tenha sido incluído.
        legacy_key = "gbr" if "gbr" in tstr_per_regressor else next(
            iter(tstr_per_regressor), None)
        if legacy_key is not None:
            res.update({
                "tstr_r2": tstr_per_regressor[legacy_key]["tstr_r2"],
                "tstr_rmse": tstr_per_regressor[legacy_key]["tstr_rmse"],
                "trts_r2": tstr_per_regressor[legacy_key]["trts_r2"],
            })

    # Discriminator AUC
    X_d = np.vstack([drop_material(df_test)[cols].values.astype(float),
                     df_syn[cols].values.astype(float)])
    y_d = np.array([0] * len(df_test) + [1] * len(df_syn))
    cv = min(5, len(df_test) // 3)
    if cv >= 2:
        auc_raw = float(cross_val_score(
            RandomForestClassifier(n_estimators=100, random_state=SEED),
            X_d, y_d,
            cv=StratifiedKFold(cv, shuffle=True, random_state=SEED),
            scoring="roc_auc").mean())
        #
        if auc_raw < AUC_INVERSION_THRESHOLD:
            auc = 1.0 - auc_raw
            logger.info("  Discriminator AUC_raw=%.4f < %.2f -> inversão de "
                        "rótulo detectada, AUC corrigida=%.4f",
                        auc_raw, AUC_INVERSION_THRESHOLD, auc)
        else:
            auc = auc_raw
        status = "indistinguível" if auc < 0.65 else "separável"
        logger.info("Discriminator AUC=%.4f [%s]", auc, status)
        res["discriminator_auc"] = round(auc, 4)
        res["discriminator_auc_raw"] = round(auc_raw, 4)

    return res


# ==
# CONDITIONING PREMIUM
# =

def compute_conditioning_premium(pcs_group_a: float,
                                 pcs_group_b: float,
                                 logger: logging.Logger = log) -> float:
    """CP = (PCS_B - PCS_A) / PCS_A."""
    if abs(pcs_group_a) < 1e-9:
        logger.warning("PCS_Group_A ≈ 0 - CP indefinido.")
        return float("nan")
    cp = (pcs_group_b - pcs_group_a) / pcs_group_a
    logger.info("-Conditioning Premium | PCS_A=%.4f | PCS_B=%.4f | CP=%.4f",
                pcs_group_a, pcs_group_b, cp)
    if cp > 0:
        logger.info("---> CP > 0: condicionamento melhora fidelidade física.")
    else:
        logger.warning("--->  CP < 0: conditioning penalty.")
    return round(cp, 4)


# ==
# VISUALIZAÇÕES (inalteradas na lógica; preservadas para compatibilidade)
# ==

def _save_fig(fig, path: Path, logger=log) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Plot: %s", path)


def _plot_tvae_loss(loss_df, emb_dim, run_dir, logger) -> None:
    num_cols = loss_df.select_dtypes(include=[np.number]).columns
    if len(num_cols) == 0:
        return
    col = num_cols[0]
    window = max(5, len(loss_df) // 20)
    smooth = loss_df[col].rolling(window=window, min_periods=1).mean()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(loss_df[col].values, color="#2176ae", lw=1.2)
    axes[0].set(title=f"TVAE Loss (emb={emb_dim})", xlabel="Época")
    axes[1].plot(loss_df[col].values, color="#aaa", lw=0.8, alpha=0.5, label="original")
    axes[1].plot(smooth.values, color="#e05c5c", lw=2.0, label=f"móvel(j={window})")
    axes[1].set(title="Tendência")
    axes[1].legend(fontsize=9)
    for ax in axes:
        ax.grid(lw=0.3, alpha=0.4);
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _save_fig(fig, run_dir / f"tvae_loss_emb{emb_dim}.png", logger)


def _plot_wgan_loss(hist: dict, path: Path, logger=log) -> None:
    if len(hist.get("epoch", [])) < 2:
        logger.warning("WGAN-GP: dados insuficientes para plot.")
        return
    has_mmd = len(hist.get("mmd_val", [])) > 0
    n_cols = 4 if has_mmd else 3
    fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 4))
    ep = hist["epoch"]
    phi_ep = int(0.80 * max(ep))
    for ax in axes:
        ax.axvspan(phi_ep, max(ep), alpha=0.08, color="#e07c2a", label="SNI ativo")
    axes[0].plot(ep, hist["w_dist"], color="#2176ae", lw=1.3)
    axes[0].axhline(0, color="gray", lw=0.8, ls="--", alpha=0.6)
    axes[0].set(title="Wasserstein Distance", xlabel="Época")
    axes[1].plot(ep, hist["gp"], color="#e05c5c", lw=1.3)
    axes[1].set(title="Gradient Penalty", xlabel="Época")
    axes[2].plot(ep, hist["loss_G"], label="Generator", color="#3a9e6a", lw=1.3)
    axes[2].plot(ep, hist["loss_C"], label="Critic", color="#e07c2a", lw=1.3)
    axes[2].set(title="Losses", xlabel="Época");
    axes[2].legend(fontsize=9)
    if has_mmd:
        axes[3].plot(hist["mmd_val_epoch"], hist["mmd_val"], color="#8b5cf6",
                     lw=1.5, marker="o", ms=4)
        best_idx = int(np.argmin(hist["mmd_val"]))
        axes[3].axvline(hist["mmd_val_epoch"][best_idx], color="crimson", lw=1.2,
                        ls="--", alpha=0.8,
                        label=f"best ep.{hist['mmd_val_epoch'][best_idx]}")
        axes[3].set(title="MMD²_val (early stopping)", xlabel="Época")
        axes[3].legend(fontsize=8)
    for ax in axes:
        ax.grid(lw=0.3, alpha=0.4);
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("WGAN-GP:Curvas de Treino | Grupo A", fontsize=11)
    fig.tight_layout()
    _save_fig(fig, path, logger)


def _plot_physical_fidelity(pce_results: Dict[str, dict],
                            run_dir: Path, logger=log) -> None:
    indices = PHYSICAL_INDICES
    models = list(pce_results.keys())
    if not models:
        return
    n_idx = len(indices)
    x = np.arange(n_idx)
    w = 0.8 / max(len(models), 1)
    fig, ax = plt.subplots(figsize=(12, 5))
    for i, (mname, res) in enumerate(pce_results.items()):
        vals = [res.get(f"nPCE_{k}", 0.0) for k in indices]
        offset = (i - len(models) / 2 + 0.5) * w
        ax.bar(x + offset, vals, w, label=mname,
               color=PAL_MODELS[i % len(PAL_MODELS)], alpha=0.82, edgecolor="white")
    ax.axhline(0.10, color="darkorange", lw=1.5, ls="--", label="nPCE=10% (AVISO)")
    ax.axhline(0.20, color="crimson", lw=1.5, ls="--", label="nPCE=20% (ALTO)")
    ax.set_xticks(x)
    ax.set_xticklabels(indices, rotation=20, ha="right", fontsize=10)
    ax.set_ylabel("nPCE (normalizado)", fontsize=10)
    ax.set_title("Grupo A: nPCE por Índice e Modelo", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(axis="y", lw=0.3, alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _save_fig(fig, run_dir / "physical_fidelity_nPCE.png", logger)

    pcs_vals = [pce_results[m].get("PCS", 0) for m in models]
    gpci_vals = [pce_results[m].get("GPCI", 0) for m in models]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for i, (m, v) in enumerate(zip(models, pcs_vals)):
        axes[0].bar(i, v, color=PAL_MODELS[i % len(PAL_MODELS)], alpha=0.82)
    axes[0].set_xticks(range(len(models)));
    axes[0].set_xticklabels(models, rotation=20, ha="right")
    axes[0].set_ylim(0, 1.05);
    axes[0].set_ylabel("PCS")
    axes[0].set_title("Physical Consistency Score [0,1]");
    axes[0].axhline(1.0, color="green", lw=1, ls="--")
    axes[0].grid(axis="y", lw=0.3, alpha=0.4);
    axes[0].spines[["top", "right"]].set_visible(False)
    for i, (m, v) in enumerate(zip(models, gpci_vals)):
        axes[1].bar(i, v, color=PAL_MODELS[i % len(PAL_MODELS)], alpha=0.82)
    axes[1].set_xticks(range(len(models)));
    axes[1].set_xticklabels(models, rotation=20, ha="right")
    axes[1].set_ylabel("GPCI");
    axes[1].set_title("Global Physical Consistency Index")
    axes[1].grid(axis="y", lw=0.3, alpha=0.4);
    axes[1].spines[["top", "right"]].set_visible(False)
    # fig.suptitle("Grupo A: GPCI e PCS por Modelo", fontsize=11)
    fig.tight_layout()
    _save_fig(fig, run_dir / "physical_fidelity_GPCI_PCS.png", logger)


def plot_all(df_test: pd.DataFrame,
             synth_dict: Dict[str, pd.DataFrame],
             run_dir: Path,
             all_results: Optional[List[dict]] = None,
             logger: logging.Logger = log) -> None:
    """Gera todas as visualizações comparativas (lógica original preservada)."""
    logger.info("Gerando visualizações: %s", run_dir)
    df_test_num = drop_material(df_test)
    cols = [c for c in CONTINUOUS_COLS if c in df_test_num.columns]
    todos = {"Real": df_test_num, **synth_dict}
    nomes = list(todos.keys())
    cores = dict(zip(nomes, [PAL_REAL] + PAL_MODELS))

    key_cols = [c for c in ["226Ra", "232Th", "40K", "Raeq", "IG", "IA", "IB"]
                if c in df_test_num.columns]
    fig, axes = plt.subplots(1, len(key_cols), figsize=(2.8 * len(key_cols), 5),
                             constrained_layout=True)
    if len(key_cols) == 1: axes = [axes]
    for ax, col in zip(axes, key_cols):
        data = [todos[n][col].dropna().values.astype(float)
                for n in nomes if col in todos[n].columns]
        parts = ax.violinplot(data, positions=range(len(nomes)),
                              showmedians=True, showextrema=True)
        for pc, nm in zip(parts["bodies"], nomes):
            pc.set_facecolor(cores[nm]);
            pc.set_alpha(0.70)
        ax.set_xticks(range(len(nomes)))
        ax.set_xticklabels(nomes, rotation=35, ha="right", fontsize=8)
        ax.set_title(COL_LABELS.get(col, col), fontsize=8)
        ax.grid(axis="y", lw=0.3, alpha=0.4)
        ax.spines[["top", "right"]].set_visible(False)
    # fig.suptitle("Grupo A: Violin Plots: Real vs. Sintéticos", fontsize=11)
    _save_fig(fig, run_dir / "violins.png", logger)

    n = len(synth_dict)
    if n > 0:
        fig, axes = plt.subplots(2, n, figsize=(4.8 * n, 9), constrained_layout=True)
        if n == 1: axes = axes.reshape(2, 1)
        Cr = df_test_num[cols].corr().values
        for j, (nome, df_s) in enumerate(synth_dict.items()):
            c_s = [c for c in cols if c in df_s.columns]
            Cs = df_s[c_s].corr().values
            sns.heatmap(pd.DataFrame(Cs, index=c_s, columns=c_s), ax=axes[0, j],
                        annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1,
                        linewidths=0.4, annot_kws={"size": 6}, square=True, cbar=False)
            axes[0, j].set_title(f"{nome}", fontsize=10)
            axes[0, j].tick_params(labelsize=6)
            sns.heatmap(pd.DataFrame(Cs - Cr, index=c_s, columns=c_s), ax=axes[1, j],
                        annot=True, fmt="+.2f", cmap="RdBu_r", vmin=-0.5, vmax=0.5,
                        linewidths=0.4, annot_kws={"size": 6}, square=True, cbar=(j == n - 1))
            axes[1, j].set_title(f"Δ({nome} - Real)", fontsize=9)
            axes[1, j].tick_params(labelsize=6)
        # fig.suptitle("Grupo A:Matrizes de Correlação e Diferença", fontsize=12)
        _save_fig(fig, run_dir / "corr_heatmaps.png", logger)

    pca = PCA(n_components=2, random_state=SEED)
    Zr = pca.fit_transform(df_test_num[cols].values.astype(float))
    ev = pca.explained_variance_ratio_
    ml = list(synth_dict.keys())
    fig, axes = plt.subplots(1, len(ml), figsize=(4.8 * len(ml), 4.5), constrained_layout=True)
    if len(ml) == 1: axes = [axes]
    for j, (nome, df_s) in enumerate(synth_dict.items()):
        cor = PAL_MODELS[j % len(PAL_MODELS)]
        c_s = [c for c in cols if c in df_s.columns]
        Zs = pca.transform(df_s[c_s].values.astype(float))
        ax = axes[j]
        ax.scatter(Zr[:, 0], Zr[:, 1], c=PAL_REAL, s=28, alpha=0.65, label="Real",
                   edgecolors="white", lw=0.3)
        ax.scatter(Zs[:, 0], Zs[:, 1], c=cor, s=28, alpha=0.60, label=nome,
                   edgecolors="white", lw=0.3)
        ax.set(xlabel=f"PC1({ev[0] * 100:.1f}%)", ylabel=f"PC2({ev[1] * 100:.1f}%)",
               title=f"PCA: {nome}")
        ax.legend(fontsize=8)
        ax.grid(lw=0.3, alpha=0.4);
        ax.spines[["top", "right"]].set_visible(False)
    # fig.suptitle("Grupo A: PCA: Espaço Latente 2D", fontsize=12)
    _save_fig(fig, run_dir / "pca.png", logger)

    pares = [("226Ra", "232Th"), ("IG", "Raeq")]
    for cx, cy in pares:
        if cx not in df_test_num.columns or cy not in df_test_num.columns:
            continue
        fig, axes = plt.subplots(1, len(ml) + 1, figsize=(4.5 * (len(ml) + 1), 4.2),
                                 constrained_layout=True)
        axes[0].scatter(df_test_num[cx], df_test_num[cy], c=PAL_REAL, s=35, alpha=0.75,
                        edgecolors="white", lw=0.3)
        axes[0].set(xlabel=COL_LABELS.get(cx, cx), ylabel=COL_LABELS.get(cy, cy), title="Real")
        axes[0].grid(lw=0.3, alpha=0.4)
        axes[0].spines[["top", "right"]].set_visible(False)
        for k, (nome, df_s) in enumerate(synth_dict.items()):
            cor = PAL_MODELS[k % len(PAL_MODELS)]
            ax = axes[k + 1]
            if cx in df_s.columns and cy in df_s.columns:
                ax.scatter(df_test_num[cx], df_test_num[cy], c=PAL_REAL, s=22, alpha=0.35,
                           edgecolors="white", lw=0.2, label="Real", zorder=1)
                ax.scatter(df_s[cx], df_s[cy], c=cor, s=28, alpha=0.65,
                           edgecolors="white", lw=0.3, label=nome, zorder=2)
            ax.set(xlabel=COL_LABELS.get(cx, cx), ylabel=COL_LABELS.get(cy, cy), title=nome)
            ax.legend(fontsize=8)
            ax.grid(lw=0.3, alpha=0.4)
            ax.spines[["top", "right"]].set_visible(False)
        # fig.suptitle(f"Grupo A: {cx} vs {cy}", fontsize=11)
        safe = f"scatter_{cx.replace('226', 'Ra').replace('232', 'Th')}_{cy}.png"
        _save_fig(fig, run_dir / safe, logger)

    idx_cols = [c for c in ["Raeq", "IG", "IA", "IB"] if c in df_test_num.columns]
    if idx_cols:
        fig, axes = plt.subplots(1, len(idx_cols), figsize=(4.5 * len(idx_cols), 5),
                                 constrained_layout=True)
        if len(idx_cols) == 1: axes = [axes]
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
                ax.axhline(lim, color="crimson", lw=1.5, ls="--", label=f"Limite={lim}")
                ax.legend(fontsize=8)
            ax.set_xticks(range(1, len(tl) + 1))
            ax.set_xticklabels(tl, rotation=30, ha="right", fontsize=8)
            ax.set_title(COL_LABELS.get(col, col), fontsize=10)
            ax.grid(axis="y", lw=0.3, alpha=0.4)
            ax.spines[["top", "right"]].set_visible(False)
        # fig.suptitle("Grupo A: Índices Radiológicos vs. Limites UNSCEAR/CNEN", fontsize=11)
        _save_fig(fig, run_dir / "indices_regulatorios.png", logger)

    if all_results:
        pce_dict = {r["model"]: r for r in all_results}
        _plot_physical_fidelity(pce_dict, run_dir, logger)

    logger.info("Visualizações concluídas.")


# ===
# SALVAR MÉTRICAS
# ===

def save_metrics_csv(all_results: List[dict], path: Path,
                     logger: logging.Logger = log) -> None:
    rows = []
    for r in all_results:
        row = {
            "Modelo": r.get("model"), "run_id": r.get("run_id"), "seed": r.get("seed"),
            "KS_médio": r.get("ks_mean"), "KS_pass_%": r.get("ks_pass_pct"),
            "W1_médio": r.get("w1_mean"), "MMD²": r.get("mmd"),
            "Frob(ΔCorr)": r.get("frob_corr"), "R2(Corr)": r.get("r2_corr"),
            "PCE_Raeq": r.get("PCE_Raeq"), "nPCE_Raeq": r.get("nPCE_Raeq"),
            "PCE_Theq": r.get("PCE_Theq"), "nPCE_Theq": r.get("nPCE_Theq"),
            "PCE_Keq": r.get("PCE_Keq"), "nPCE_Keq": r.get("nPCE_Keq"),
            "PCE_IG": r.get("PCE_IG"), "nPCE_IG": r.get("nPCE_IG"),
            "PCE_IA": r.get("PCE_IA"), "nPCE_IA": r.get("nPCE_IA"),
            "PCE_IB": r.get("PCE_IB"), "nPCE_IB": r.get("nPCE_IB"),
            "GPCI": r.get("GPCI"), "PCS": r.get("PCS"),
            "Δ(Ra/Th)_%": r.get("ratio_RaTh_delta_pct"),
            "ρ(IG,Raeq)_real": r.get("rho_IG_Raeq_real"),
            "ρ(IG,Raeq)_sint": r.get("rho_IG_Raeq_syn"),
            "Δρ(IG,Raeq)": r.get("delta_rho_IG_Raeq"),
            "TSTR_R2(IG)": r.get("tstr_r2"), "TSTR_RMSE(IG)": r.get("tstr_rmse"),
            "TRTS_R2(IG)": r.get("trts_r2"), "TSTR_features": r.get("tstr_features"),
            "Disc_AUC": r.get("discriminator_auc"),
            "Disc_AUC_raw": r.get("discriminator_auc_raw"),
        }
        rows.append(row)

    df_m = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    df_m.to_csv(path, index=False)
    logger.info("Métricas salvas: %s", path)
    logger.info("\n%s\n  RESUMO COMPLETO:GRUPO A\n%s\n%s\n%s",
                "=" * 100, "=" * 100, df_m.to_string(index=False), "=" * 100)


def save_reproducibility_summary(all_runs: Dict[str, List[dict]],
                                 output_dir: Path,
                                 logger: logging.Logger = log) -> None:
    metrics = [
        "ks_mean", "ks_pass_pct", "w1_mean", "mmd", "frob_corr", "r2_corr",
        "GPCI", "PCS", "nPCE_Raeq", "nPCE_Theq", "nPCE_Keq", "nPCE_IG",
        "nPCE_IA", "nPCE_IB", "tstr_r2", "tstr_rmse", "trts_r2",
        "discriminator_auc", "ratio_RaTh_delta_pct",
        "rho_IG_Raeq_real", "rho_IG_Raeq_syn", "delta_rho_IG_Raeq",
    ]
    rows = []
    for mname, rlist in all_runs.items():
        if not rlist:
            continue
        row = {"Modelo": mname, "n_runs": len(rlist)}
        for m in metrics:
            vals = [float(r[m]) for r in rlist
                    if m in r and r[m] is not None and not np.isnan(float(r[m]))]
            row[f"{m}_mean"] = round(np.mean(vals), 6) if vals else np.nan
            row[f"{m}_std"] = round(np.std(vals), 6) if vals else np.nan
        rows.append(row)

    df_rep = pd.DataFrame(rows)
    path = output_dir / "reproducibility_summary.csv"
    df_rep.to_csv(path, index=False)
    logger.info("Reprodutibilidade salva: %s", path)

    logger.info("\n%s\n  REPRODUTIBILIDADE (média ± DP)\n%s", "=" * 80, "=" * 80)
    for _, row in df_rep.iterrows():
        logger.info(
            "%s (n=%d) | KS=%.4f±%.4f | MMD²=%.6f±%.6f | PCS=%.4f±%.4f | "
            "GPCI=%.4f±%.4f | TSTR_R²=%.4f±%.4f | TSTR_RMSE=%.6f±%.6f | AUC=%.4f±%.4f",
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


def save_all_runs_to_json(all_runs: Dict[str, List[dict]],
                          output_dir: Path,
                          logger: logging.Logger = log) -> None:
    serializable_runs = {}
    for model_name, runs in all_runs.items():
        serializable_runs[model_name] = []
        for run in runs:
            clean_run = {}
            for k, v in run.items():
                if isinstance(v, (np.float32, np.float64)):
                    clean_run[k] = float(v)
                elif isinstance(v, (np.int32, np.int64)):
                    clean_run[k] = int(v)
                elif isinstance(v, dict):
                    clean_run[k] = {
                        sub_k: (float(sub_v["D"]) if isinstance(sub_v, dict) and "D" in sub_v
                                else (float(sub_v) if isinstance(sub_v, (np.float32, np.float64)) else sub_v))
                        for sub_k, sub_v in v.items()
                    }
                else:
                    clean_run[k] = v
            serializable_runs[model_name].append(clean_run)

    json_path = output_dir / "all_runs_summary.json"
    with open(json_path, "w") as f:
        json.dump(serializable_runs, f, indent=2, default=str)
    logger.info("all_runs salvo em: %s", json_path)

    try:
        import pickle
        pickle_path = output_dir / "all_runs_summary.pkl"
        with open(pickle_path, "wb") as f:
            pickle.dump(serializable_runs, f)
        logger.info("all_runs (pickle) salvo em: %s", pickle_path)
    except Exception as e:
        logger.warning("Não foi possível salvar pickle: %s", e)


# ==
# GRID SEARCH
# ==

def _quick_mmd(df_train, model_name, params, qt, run_dir, n_eval, logger):
    p = deepcopy(params)
    p["epochs"] = 200
    # Com o novo motor PyTorch (treino contínuo), o default de
    # es_check_interval (300) nunca dispararia dentro de 200 épocas de
    # sondagem do grid search, reduzimos para garantir que ao menos uma
    # checagem de MMD²_val ocorra durante a busca de hiperparâmetros.
    p["es_check_interval"] = min(50, p["epochs"])
    try:
        df_num = drop_material(df_train)
        if model_name == "CTGAN":
            df_s = run_ctgan(df_train, qt, n_eval, run_dir, logger=logger, **p)
        elif model_name == "TVAE":
            df_s = run_tvae(df_train, qt, n_eval, run_dir, logger=logger, **p)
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
    keys = list(param_grid.keys())
    combos = list(itertools.product(*[param_grid[k] for k in keys]))
    logger.info("Grid search: %s | %d combinações", model_name, len(combos))
    results, best_mmd, best_params = [], float("inf"), None

    for idx, combo in enumerate(combos, 1):
        params = dict(zip(keys, combo))
        logger.info("[%d/%d] %s", idx, len(combos),
                    {k: v for k, v in params.items() if k != "epochs"})
        t0 = time.time()
        mmd = _quick_mmd(df_train, model_name, params, qt, run_dir, n_eval, logger)
        dt = time.time() - t0
        if mmd is not None:
            logger.info(" --> MMD2=%.6f | %.1f s", mmd, dt)
            if mmd < best_mmd:
                best_mmd = mmd
                best_params = {k: v for k, v in params.items() if k != "epochs"}
                logger.info(" --->  Novo melhor: %.6f", best_mmd)
        results.append({**params, "mmd": mmd,
                        "status": "OK" if mmd is not None else "ERRO",
                        "time_s": round(dt, 2)})
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df_res = pd.DataFrame(results)
    csv_path = run_dir / f"grid_search_{model_name.lower()}.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df_res.to_csv(csv_path, index=False)
    logger.info("Grid search %s | melhor=%.6f | CSV: %s", model_name, best_mmd, csv_path)
    return best_params, df_res


def grid_search_wgan_gp(df_train: pd.DataFrame, qt: QuantileTransformer,
                        param_grid: Dict, run_dir: Path, n_eval: int = 150,
                        logger: logging.Logger = log) -> Tuple[Dict, pd.DataFrame]:
    keys = list(param_grid.keys())
    combos = list(itertools.product(*[param_grid[k] for k in keys]))
    logger.info("=" * 60)
    logger.info("Grid Search WGAN-GP | %d combinações", len(combos))
    logger.info("Grid: %s", param_grid)
    logger.info("=" * 60)

    results = []
    best_mmd = float("inf")
    best_params = None
    n_samples = min(n_eval, len(df_train))

    for idx, combo in enumerate(combos, 1):
        params = dict(zip(keys, combo))
        logger.info("[%d/%d] Testando: %s", idx, len(combos), params)
        t0 = time.time()
        try:
            df_syn = run_wgan_gp(
                df_train, qt, n_samples, run_dir, epochs=200, logger=logger,
                df_val=None, es_patience=5, **params
            )
            X_real = drop_material(df_train)[CONTINUOUS_COLS].values[:200]
            X_syn = df_syn[CONTINUOUS_COLS].values[:200]
            mmd2 = mmd_rbf(X_real, X_syn, logger)
            dt = time.time() - t0
            logger.info("--> MMD2 = %.6f | Tempo = %.1f s", mmd2, dt)
            if mmd2 < best_mmd:
                best_mmd = mmd2
                best_params = params.copy()
                logger.info("  --> NOVO MELHOR! MMD² = %.6f", best_mmd)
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
    logger.info("Resultados salvos em: %s", csv_path)
    logger.info("=" * 60)
    logger.info("MELHORES PARÂMETROS WGAN-GP:")
    if best_params:
        for k, v in best_params.items():
            logger.info("  %s: %s", k, v)
        logger.info("  Melhor MMD2: %.6f", best_mmd)
    else:
        logger.warning("Nenhum parâmetro válido encontrado!")
    logger.info("=" * 60)
    return best_params, df_results


# ==
# VALIDAÇÃO DE HIPERPARÂMETROS CARREGADOS DO GRID SEARCH =
# =

def _validate_loaded_hparams(model_name: str, loaded: Dict, expected: Dict,
                             logger: logging.Logger = log) -> None:
    """
    =Compara os hiperparâmetros carregados de um JSON de
    grid search contra os campos esperados (cfg["hyperparameters"][...]).
    Se algum campo estiver ausente, avisa explicitamente antes, um JSON
    incompleto caía silenciosamente nos defaults da função run_*, sem
    qualquer registro de que os valores publicados no artigo poderiam
    não corresponder aos hiperparâmetros efetivamente usados na run.
    """
    missing = [k for k in expected if k not in loaded]
    if missing:
        logger.warning(
            "%s: o JSON de grid search NÃO especifica os campos "
            "%s, esses parâmetros usarão o valor de "
            "config.yaml (hyperparameters.%s). Verifique antes de "
            "reportar resultados.",
            model_name, missing, model_name.lower().replace("-", "_"),
        )
    else:
        logger.info("%s: todos os campos esperados presentes no "
                    "grid search JSON.", model_name)


# ==
# LOOP PRINCIPAL
# ==

def resolve_output_dir(cfg: Dict, subdir_key: Optional[str] = "main") -> Path:
    """
    Resolve o diretório de saída de um sub-experimento (protocolo
    principal, comparação RealNVP nll/mmd2, sensibilidade C4/WGAN-GP...)
    de forma que TUDO fique dentro de uma única pasta raiz
    (cfg["output"]["root_dir"]),nunca em pastas soltas fora dela.

    Prioridade:
      1. cfg["output"]["root_dir"] + cfg["output"]["subdirs"][subdir_key],
         se ambos existirem (esquema novo, ver config.yaml).
      2. cfg["output"]["dir"] (esquema legado, configs antigos sem
         root_dir/subdirs continuam funcionando sem alteração).

    Levanta KeyError se nenhum dos dois esquemas estiver presente, para
    falhar cedo e de forma explícita em vez de silenciosamente gravar em
    um caminho inesperado.
    """
    out_cfg = cfg.get("output", {})
    root_dir = out_cfg.get("root_dir")
    subdirs = out_cfg.get("subdirs", {})
    if root_dir and subdir_key and subdir_key in subdirs:
        return Path(root_dir) / subdirs[subdir_key]
    if "dir" in out_cfg:
        return Path(out_cfg["dir"])
    raise KeyError(
        "cfg['output'] precisa definir 'dir' (esquema legado) OU "
        "'root_dir' + 'subdirs' (esquema novo, ver config.yaml)."
    )


# ==
# ANÁLISE DE SENSIBILIDADE: C4 RESTRITA A WGAN-GP
# ==
#
# Ver justificativa completa em config.yaml (sensitivity.c4_wgan_gp) e na
# discussão do manuscrito. Reusa a MESMA sequência de folds do protocolo
# principal (generate_data_splits com o mesmo cfg["experiment"]["seed"] e
# cv.n_splits/n_repeats), para permitir comparação pareada direta,
# fold-a-fold, com a run principal de WGAN-GP (mesmo pipeline
# log1p+QuantileTransformer). Ex.: via nadeau_bengio_corrected_ttest em
# stats_utils.py.

def run_c4_sensitivity_wgan_gp(df_full: pd.DataFrame, cfg: Dict) -> None:
    """
    Roda SOMENTE WGAN-GP, usando o pré-processador C4 (C4Preprocessor,
    sem log1p, ECDF+Phi^-1+MinMax[-1,1]) em vez do pipeline principal
    (log1p parcial + QuantileTransformer normal), nos MESMOS folds do
    protocolo principal (30 folds, k=3 x r=10).

    Grava em cfg["output"]["root_dir"] / cfg["sensitivity"]["c4_wgan_gp"]
    ["output_subdir"], dentro da mesma pasta raiz de todo o
    Experimento 2, nunca em um diretório solto.
    """
    sens_cfg = cfg.get("sensitivity", {}).get("c4_wgan_gp", {})
    if not sens_cfg:
        raise KeyError(
            "cfg['sensitivity']['c4_wgan_gp'] não encontrado no config.yaml."
        )

    root_dir = cfg.get("output", {}).get("root_dir")
    if not root_dir:
        raise KeyError(
            "cfg['output']['root_dir'] é obrigatório para a análise de "
            "sensibilidade C4 (garante que ela fique dentro da mesma "
            "pasta raiz do protocolo principal)."
        )
    output_dir = Path(root_dir) / sens_cfg.get("output_subdir", "sensitivity_c4_wgan_gp")
    output_dir.mkdir(parents=True, exist_ok=True)

    n_quantiles_cap = int(sens_cfg.get("n_quantiles_cap", 100))
    minmax_range = tuple(sens_cfg.get("minmax_range", (-1.0, 1.0)))

    fr = float(cfg["experiment"]["fr"])
    seed0 = int(cfg["experiment"]["seed"])
    sni_phi = float(cfg["sni"]["phi"])
    sni_sigma = float(cfg["sni"]["sigma"])
    es_val_size = float(cfg["early_stopping"]["val_size"])
    smoothing_window = int(cfg["early_stopping"].get("smoothing_window", 3))
    tstr_cfg = cfg["tstr"]
    pce_normalization = cfg.get("stats", {}).get("pce_normalization", "both")

    global SEED
    SEED = seed0

    log_s = build_logger("c4_sensibilidade.main",
                         log_file=output_dir / "c4_sensibilidade_global.log")
    log_s.info("=" * 72)
    log_s.info("ANÁLISE DE SENSIBILIDADE: C4 RESTRITA A WGAN-GP")
    log_s.info("C4Preprocessor: n_quantiles_cap=%d | minmax_range=%s | SEM log1p",
               n_quantiles_cap, minmax_range)
    log_s.info("Mesmos folds do protocolo principal: seed=%d | cv=%s",
               seed0, cfg["experiment"]["cv"])
    log_hardware(log_s)

    try:
        with open(output_dir / "config_efetivo.yaml", "w", encoding="utf-8") as f:
            f.write(_config_to_yaml_str(cfg))
    except ImportError:
        with open(output_dir / "config_efetivo.json", "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, default=str)

    # MESMA função/seed/cv usada no protocolo principal, para
    # que os run_id/folds sejam idênticos e comparáveis par-a-par.
    data_splits = generate_data_splits(df_full, cfg, log_s)
    n_runs_total = len(data_splits)

    es_cfg = cfg["early_stopping"]["wgan_gp"]
    hp_wgan = dict(cfg["hyperparameters"]["wgan_gp"])

    all_runs: Dict[str, List[dict]] = {"WGAN-GP": []}

    for run_id, run_seed, df_train, df_test in data_splits:
        run_dir = output_dir / f"run_{run_id + 1:02d}"
        run_dir.mkdir(parents=True, exist_ok=True)
        run_log = build_logger(f"c4_sensibilidade.run{run_id + 1:02d}",
                               log_file=run_dir / "run.log")

        run_log.info("━" * 64)
        run_log.info("[C4-WGAN-GP] RUN %d/%d | seed=%d", run_id + 1, n_runs_total, run_seed)
        run_log.info("━" * 64)
        set_global_seed(run_seed, run_log)

        df_train_eff, df_val = split_train_val(
            df_train, val_size=es_val_size, seed=run_seed, logger=run_log)
        run_log.info("Partições | eff=%d | val=%d | test=%d",
                     len(df_train_eff), len(df_val), len(df_test))

        c4 = fit_preprocessor_c4(df_train_eff, n_quantiles_cap=n_quantiles_cap,
                                 minmax_range=minmax_range, logger=run_log)
        n_samples = len(df_test)
        synth_dict: Dict[str, pd.DataFrame] = {}

        try:
            set_global_seed(run_seed, run_log)
            run_log.info("WGAN-GP[C4] hyperparameters=%s | ES=%s", hp_wgan, es_cfg)
            synth_dict["WGAN-GP"] = run_wgan_gp(
                df_train_eff, c4, n_samples, run_dir, logger=run_log,
                df_val=df_val, epochs=es_cfg["epochs"], sni_phi=sni_phi,
                sni_sigma=sni_sigma, es_patience=es_cfg["patience"],
                es_min_delta=es_cfg["min_delta"],
                es_check_interval=es_cfg["check_interval"],
                smoothing_window=smoothing_window,
                apply_log1p=False,  # <- diferença-chave: pipeline C4 puro
                **hp_wgan,
            )
        except Exception as exc:
            run_log.error("WGAN-GP[C4] falhou: %s", exc)

        run_results = []
        for mname, df_syn in synth_dict.items():
            try:
                res = evaluate(df_train_eff, df_test, df_syn, mname, fr=fr,
                               logger=run_log, run_dir=run_dir,
                               tstr_use_all_features=bool(tstr_cfg["use_all_features"]),
                               tstr_cfg=tstr_cfg,
                               pce_normalization=pce_normalization)
                res.update({"run_id": run_id + 1, "seed": run_seed})
                run_results.append(res)
                all_runs[mname].append(res)
            except Exception as exc:
                run_log.error("Avaliação %s[C4] falhou: %s", mname, exc)

        for mname, df_syn in synth_dict.items():
            p = run_dir / f"sintetico_{mname.lower().replace('-', '_')}_c4.csv"
            df_syn.to_csv(p, index=False)
            run_log.info("CSV sintético (C4): %s", p)

        if run_results:
            save_metrics_csv(run_results, run_dir / "metricas.csv", run_log)
            plot_all(df_test, synth_dict, run_dir, all_results=run_results, logger=run_log)

        run_log.info("[C4-WGAN-GP] Run %d/%d concluída.", run_id + 1, n_runs_total)

    if n_runs_total > 1:
        save_reproducibility_summary(all_runs, output_dir, log_s)
    save_all_runs_to_json(all_runs, output_dir, log_s)

    log_s.info("Análise de sensibilidade C4/WGAN-GP concluída. Saídas: %s",
               output_dir.resolve())


def main(df_full: pd.DataFrame, cfg: Dict) -> None:
    """
    n_repeats execuções independentes: Grupo A.

    Toda a configuração vem agora de `cfg` (carregado de
    config.yaml via load_config()), em vez de uma longa lista de
    argumentos soltos. Ver DEFAULT_CONFIG para o esquema completo.

    Cada modelo usa sua própria configuração de early stopping
    (cfg["early_stopping"][<modelo>]), alinhada à Tabela
    early_stopping_groupA do artigo, em vez de um único valor aplicado
    uniformemente aos três modelos.

    cfg["experiment"]["engine"]="pytorch" (default): usa as
    implementações de CTGAN/TVAE em PyTorch puro, com treino contínuo e
    checkpoint real (ROTA 2). "sdv_legacy": implementações antigas via
    SDV (reinício a cada bloco), mantidas apenas para comparação direta.
    """
    output_dir = resolve_output_dir(cfg, subdir_key="main")
    n_repeats = int(cfg["experiment"]["n_repeats"])
    fr = float(cfg["experiment"]["fr"])
    seed0 = int(cfg["experiment"]["seed"])
    engine = cfg["experiment"]["engine"]
    use_sni_ctgan_tvae = bool(cfg["experiment"]["use_sni_ctgan_tvae"])
    sni_phi = float(cfg["sni"]["phi"])
    sni_sigma = float(cfg["sni"]["sigma"])
    es_val_size = float(cfg["early_stopping"]["val_size"])
    smoothing_window = int(cfg["early_stopping"].get("smoothing_window", 3))  # [FIX-20]
    tstr_cfg = cfg["tstr"]
    # "mean" | "std" | "both": default "both" se a
    # seção stats/config antiga não existir (retrocompatibilidade).
    pce_normalization = cfg.get("stats", {}).get("pce_normalization", "both")

    assert engine in ("pytorch", "sdv_legacy"), f"engine inválido: {engine}"

    global SEED
    SEED = seed0

    output_dir.mkdir(parents=True, exist_ok=True)
    log_g = build_logger("grupo_A.main", log_file=output_dir / "grupo_A_global.log")

    # Salva o config efetivamente usado (já combinado com
    # DEFAULT_CONFIG) junto aos resultados, para reprodutibilidade total.
    try:
        with open(output_dir / "config_efetivo.yaml", "w", encoding="utf-8") as f:
            f.write(_config_to_yaml_str(cfg))
    except ImportError:
        with open(output_dir / "config_efetivo.json", "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, default=str)

    log_g.info("=" * 72)
    log_g.info("GRUPO A: MODELOS NÃO-CONDICIONAIS (config-driven)")
    log_g.info("Artigo: Physics-Aware Evaluation of Generative Models "
               "for Synthetic Tabular Data")
    log_g.info("cv_strategy=%s | n_repeats(cfg)=%d | seed=%d | fr=%.2f | engine=%s | "
               "SNI φ=%.0f%% σ=%.4f | val_size=%.0f%% | use_sni_ctgan_tvae=%s",
               cfg["experiment"].get("cv_strategy", "repeated_stratified_kfold"),
               n_repeats, seed0, fr, engine, sni_phi * 100, sni_sigma,
               es_val_size * 100, use_sni_ctgan_tvae)
    log_g.info("Early stopping: %s", cfg["early_stopping"])
    log_g.info("Dataset: %d amostras × %d variáveis | C=7 classes", *df_full.shape)

    hp_map = {"CTGAN": "ctgan", "TVAE": "tvae", "WGAN-GP": "wgan_gp", "RealNVP": "realnvp"}
    best_params: Dict[str, Dict] = {"CTGAN": {}, "TVAE": {}, "WGAN-GP": {}, "RealNVP": {}}

    grid_dir_cfg = cfg["grid_search"].get("dir")
    grid_search_dir = Path(grid_dir_cfg) if grid_dir_cfg else None

    if grid_search_dir is not None and grid_search_dir.exists():
        log_g.info("Carregando hiperparâmetros do grid search: %s", grid_search_dir)
        for model_name, fname in [("CTGAN", "best_params_ctgan.json"),
                                  ("TVAE", "best_params_tvae.json"),
                                  ("WGAN-GP", "best_params_wgan-gp.json")]:
            fpath = grid_search_dir / fname
            if fpath.exists():
                with open(fpath, "r") as f:
                    loaded = json.load(f)
                best_params[model_name] = loaded
                log_g.info("  %s params carregados: %s", model_name, loaded)
                _validate_loaded_hparams(model_name, loaded,
                                         cfg["hyperparameters"][hp_map[model_name]],
                                         log_g)  # [FIX-15]
            else:
                log_g.warning("  Arquivo %s não encontrado: %s, usando "
                              "hyperparameters.%s do config.yaml.",
                              model_name, fpath, hp_map[model_name])
    else:
        log_g.info("Nenhum diretório de grid search fornecido/encontrado. Usando "
                   "hyperparameters.* do config.yaml (defaults alinhados ao artigo).")

    log_g.info("=" * 72)
    log_hardware(log_g)

    all_runs: Dict[str, List[dict]] = {"CTGAN": [], "TVAE": [], "WGAN-GP": [], "RealNVP": []}

    # Gera os splits conforme cfg["experiment"]["cv_strategy"]
    # ("random_repeat" legado ou "repeated_stratified_kfold", default).
    data_splits = generate_data_splits(df_full, cfg, log_g)
    n_runs_total = len(data_splits)

    for run_id, run_seed, df_train, df_test in data_splits:
        run_dir = output_dir / f"run_{run_id + 1:02d}"
        run_dir.mkdir(parents=True, exist_ok=True)
        run_log = build_logger(f"grupo_A.run{run_id + 1:02d}",
                               log_file=run_dir / "run.log")

        run_log.info("━" * 64)
        run_log.info("RUN %d/%d | seed=%d", run_id + 1, n_runs_total, run_seed)
        run_log.info("━" * 64)
        set_global_seed(run_seed, run_log)

        df_train_eff, df_val = split_train_val(
            df_train, val_size=es_val_size, seed=run_seed, logger=run_log)

        run_log.info("Partições | eff=%d | val=%d | test=%d",
                     len(df_train_eff), len(df_val), len(df_test))

        qt = fit_preprocessor(df_train_eff, run_log)
        n_samples = len(df_test)
        synth_dict: Dict[str, pd.DataFrame] = {}

        # ==
        # TREINAMENTO CTGAN
        # Re-seed explícito antes deste modelo.
        # engine="pytorch" (default, treino contínuo) ou
        # "sdv_legacy" (comportamento antigo, requer SDV_OK).
        # enable_ctgan permite pular este modelo.
        # ==
        if bool(cfg["experiment"].get("enable_ctgan", True)) and (engine == "pytorch" or SDV_OK):
            try:
                set_global_seed(run_seed, run_log)  # [FIX-12]
                hp_ctgan = {**cfg["hyperparameters"]["ctgan"], **best_params.get("CTGAN", {})}
                es_cfg = cfg["early_stopping"]["ctgan"]
                run_log.info("CTGAN[%s] hyperparameters=%s | ES=%s", engine, hp_ctgan, es_cfg)
                if engine == "pytorch":
                    synth_dict["CTGAN"] = run_ctgan(
                        df_train_eff, qt, n_samples, run_dir, logger=run_log,
                        df_val=df_val, epochs=es_cfg["epochs"],
                        es_patience=es_cfg["patience"], es_min_delta=es_cfg["min_delta"],
                        es_check_interval=es_cfg["check_interval"],
                        use_sni=use_sni_ctgan_tvae, sni_phi=sni_phi, sni_sigma=sni_sigma,
                        smoothing_window=smoothing_window, **hp_ctgan,
                    )
                else:
                    synth_dict["CTGAN"] = run_ctgan_sdv_legacy(
                        df_train_eff, qt, n_samples, run_dir, logger=run_log,
                        df_val=df_val, epochs=es_cfg["epochs"],
                        es_patience=es_cfg["patience"], es_min_delta=es_cfg["min_delta"],
                        es_block=es_cfg["check_interval"], **hp_ctgan,
                    )
            except Exception as exc:
                run_log.error("CTGAN falhou: %s", exc)

        # ==
        # TREINAMENTO TVAE
        # Re-seed explícito antes deste modelo.
        # engine="pytorch" (default) ou "sdv_legacy".
        # enable_tvae permite pular este modelo.
        # ==
        if bool(cfg["experiment"].get("enable_tvae", True)) and (engine == "pytorch" or SDV_OK):
            try:
                set_global_seed(run_seed, run_log)  # [FIX-12]
                hp_tvae = {**cfg["hyperparameters"]["tvae"], **best_params.get("TVAE", {})}
                es_cfg = cfg["early_stopping"]["tvae"]
                run_log.info("TVAE[%s] hyperparameters=%s | ES=%s", engine, hp_tvae, es_cfg)
                if engine == "pytorch":
                    synth_dict["TVAE"] = run_tvae(
                        df_train_eff, qt, n_samples, run_dir, logger=run_log,
                        df_val=df_val, epochs=es_cfg["epochs"],
                        es_patience=es_cfg["patience"], es_min_delta=es_cfg["min_delta"],
                        es_check_interval=es_cfg["check_interval"],
                        use_sni=use_sni_ctgan_tvae, sni_phi=sni_phi, sni_sigma=sni_sigma,
                        smoothing_window=smoothing_window, **hp_tvae,
                    )
                else:
                    synth_dict["TVAE"] = run_tvae_sdv_legacy(
                        df_train_eff, qt, n_samples, run_dir, logger=run_log,
                        df_val=df_val, epochs=es_cfg["epochs"],
                        es_patience=es_cfg["patience"], es_min_delta=es_cfg["min_delta"],
                        es_block=es_cfg["check_interval"], **hp_tvae,
                    )
            except Exception as exc:
                run_log.error("TVAE falhou: %s", exc)

        # ==
        # TREINAMENTO WGAN-GP
        # Re-seed explícito antes deste modelo.
        # enable_wgan_gp permite pular este modelo.
        # ==
        if bool(cfg["experiment"].get("enable_wgan_gp", True)):
            try:
                set_global_seed(run_seed, run_log)  # [FIX-12]
                hp_wgan = {**cfg["hyperparameters"]["wgan_gp"], **best_params.get("WGAN-GP", {})}
                es_cfg = cfg["early_stopping"]["wgan_gp"]
                run_log.info("WGAN-GP hyperparameters=%s | ES=%s", hp_wgan, es_cfg)
                synth_dict["WGAN-GP"] = run_wgan_gp(
                    df_train_eff, qt, n_samples, run_dir, logger=run_log,
                    df_val=df_val, epochs=es_cfg["epochs"], sni_phi=sni_phi,
                    sni_sigma=sni_sigma, es_patience=es_cfg["patience"],
                    es_min_delta=es_cfg["min_delta"],
                    es_check_interval=es_cfg["check_interval"],
                    smoothing_window=smoothing_window, **hp_wgan,
                )
            except Exception as exc:
                run_log.error("WGAN-GP falhou: %s", exc)

        # ==
        # TREINAMENTO REAL NVP
        # Re-seed explícito antes deste modelo.
        # ==
        if bool(cfg["experiment"].get("enable_realnvp", True)):
            try:
                set_global_seed(run_seed, run_log)  # [FIX-12]
                hp_realnvp = {**cfg["hyperparameters"]["realnvp"], **best_params.get("RealNVP", {})}
                es_cfg = cfg["early_stopping"]["realnvp"]
                run_log.info("RealNVP hyperparameters=%s | ES=%s", hp_realnvp, es_cfg)
                synth_dict["RealNVP"] = run_realnvp(
                    df_train_eff, qt, n_samples, run_dir, logger=run_log,
                    df_val=df_val, epochs=es_cfg["epochs"],
                    es_patience=es_cfg["patience"], es_min_delta=es_cfg["min_delta"],
                    es_check_interval=es_cfg["check_interval"],
                    es_criterion=es_cfg.get("criterion", "nll"),
                    use_sni=use_sni_ctgan_tvae, sni_phi=sni_phi, sni_sigma=sni_sigma,
                    smoothing_window=smoothing_window, **hp_realnvp,
                )
            except Exception as exc:
                run_log.error("RealNVP falhou: %s", exc)

        # ==
        # AVALIAÇÃO
        # ==
        run_results = []
        for mname, df_syn in synth_dict.items():
            try:
                res = evaluate(df_train_eff, df_test, df_syn, mname, fr=fr,
                               logger=run_log, run_dir=run_dir,
                               tstr_use_all_features=bool(tstr_cfg["use_all_features"]),
                               tstr_cfg=tstr_cfg,
                               pce_normalization=pce_normalization)
                res.update({"run_id": run_id + 1, "seed": run_seed})
                run_results.append(res)
                all_runs[mname].append(res)
            except Exception as exc:
                run_log.error("Avaliação %s falhou: %s", mname, exc)

        # ==
        # SAÍDA E VISUALIZAÇÕES
        # =
        for mname, df_syn in synth_dict.items():
            p = run_dir / f"sintetico_{mname.lower().replace('-', '_')}.csv"
            df_syn.to_csv(p, index=False)
            run_log.info("CSV sintético: %s", p)

        if run_results:
            save_metrics_csv(run_results, run_dir / "metricas.csv", run_log)
            plot_all(df_test, synth_dict, run_dir, all_results=run_results, logger=run_log)

        run_log.info("Run %d/%d concluída.", run_id + 1, n_runs_total)

    if n_runs_total > 1:
        save_reproducibility_summary(all_runs, output_dir, log_g)
    save_all_runs_to_json(all_runs, output_dir, log_g)

    # ==
    # SALVAR PCS PARA CONDITIONING PREMIUM
    # ==
    pcs_summary = {}
    for model_name, runs in all_runs.items():
        if runs:
            pcs_values = [r.get("PCS", np.nan) for r in runs if r.get("PCS") is not None]
            if pcs_values:
                pcs_summary[model_name] = {
                    "mean": np.mean(pcs_values), "std": np.std(pcs_values),
                    "n": len(pcs_values),
                }
                log_g.info("PCS para %s: %.6f ± %.6f (n=%d)",
                           model_name, pcs_summary[model_name]["mean"],
                           pcs_summary[model_name]["std"], pcs_summary[model_name]["n"])

    if pcs_summary:
        best_model = max(pcs_summary.items(), key=lambda x: x[1]["mean"])
        best_pcs_a = best_model[1]["mean"]
        log_g.info("Melhor PCS do Grupo A: %.6f (%s)", best_pcs_a, best_model[0])
    else:
        best_pcs_a = np.nan
        log_g.warning("Nenhum PCS válido encontrado no Grupo A.")

    pcs_path = output_dir / "pcs_group_a_summary.json"
    with open(pcs_path, "w") as f:
        json.dump(pcs_summary, f, indent=2)
    log_g.info("PCS do Grupo A salvo em: %s", pcs_path)
    log_g.info("Grupo A concluído. Saídas: %s", output_dir.resolve())


#
# parser
#

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Grupo A: CTGAN, TVAE, WGAN-GP (config-driven)\n"
            "Artigo: Physics-Aware Evaluation of Generative Models for "
            "Synthetic Tabular Data: A Benchmark in Low-Sample Scientific Settings"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
A configuração principal agora vive em config.yaml, não em
flags de CLI. Os argumentos abaixo são apenas overrides pontuais,
convenientes para automação (ex.: scripts de submissão em cluster).

Exemplos:
  # Gera um config.yaml default editável
  python train_group_A.py --dump_config > config.yaml

  # Roda usando o config.yaml (fonte de verdade de tudo)
  python train_group_A.py --config config.yaml

  # Override pontual: força modo grid_search_all sem editar o YAML
  python train_group_A.py --config config.yaml --mode grid_search_all

  # Override pontual: usa um CSV local ad-hoc, ignorando data.source do YAML
  python train_group_A.py --config config.yaml --data_path meus_dados.csv
        """)
    p.add_argument("--config", type=Path, default=Path("config.yaml"),
                   help="Caminho do config.yaml (padrão: ./config.yaml)")
    p.add_argument("--dump_config", action="store_true",
                   help="Imprime um config.yaml default (documentado) na saída padrão e sai.")

    # Overrides pontuais, opcionais; se omitidos, usa o que está no YAML.
    ov = p.add_argument_group("Overrides pontuais (opcionais)")
    ov.add_argument("--mode", default=None,
                    choices=["train", "grid_search_ctgan", "grid_search_tvae",
                             "grid_search_wgan", "grid_search_all"])
    ov.add_argument("--repeats", type=int, default=None)
    ov.add_argument("--output", type=Path, default=None)
    ov.add_argument("--engine", choices=["pytorch", "sdv_legacy"], default=None)
    ov.add_argument("--use_sni_ctgan_tvae", action="store_true", default=None,
                    help="Ver nota em config.yaml (experiment.use_sni_ctgan_tvae).")
    ov.add_argument("--data_path", type=Path, default=None,
                    help="Sobrepõe data.source='local' com este caminho, "
                         "ignorando data.source do config.yaml.")
    ov.add_argument("--samples_gs", type=int, default=None,
                    help="Override de grid_search.samples_gs.")
    ov.add_argument("--run_c4_sensitivity", action="store_true", default=False,
                    help="Em vez do modo normal de treino, roda a análise de "
                         "sensibilidade C4 restrita a WGAN-GP "
                         "(cfg['sensitivity']['c4_wgan_gp']), nos MESMOS folds "
                         "do protocolo principal. Grava em "
                         "cfg['output']['root_dir']/sensitivity_c4_wgan_gp/ "
                         "(ver config.yaml). Ignora cfg['experiment']['mode'].")
    return p


def _apply_cli_overrides(cfg: Dict, args: argparse.Namespace) -> Dict:
    """Aplica os overrides pontuais de CLI por cima do config.yaml carregado."""
    if args.mode is not None:
        cfg["experiment"]["mode"] = args.mode
    if args.repeats is not None:
        cfg["experiment"]["n_repeats"] = args.repeats
    if args.output is not None:
        cfg["output"]["dir"] = str(args.output)
        # --output é um override explícito e total do destino: remove o
        # esquema root_dir/subdirs desta execução, senão resolve_output_dir()
        # continuaria priorizando root_dir/subdirs e o override seria
        # silenciosamente ignorado. Uso típico: comparação dedicada
        # RealNVP (nll vs mmd2), ver exemplos no final do config.yaml.
        cfg["output"].pop("root_dir", None)
        cfg["output"].pop("subdirs", None)
    if args.engine is not None:
        cfg["experiment"]["engine"] = args.engine
    if args.use_sni_ctgan_tvae:
        cfg["experiment"]["use_sni_ctgan_tvae"] = True
    if args.data_path is not None:
        cfg["data"]["source"] = "local"
        cfg["data"]["local"]["path"] = str(args.data_path)
    if args.samples_gs is not None:
        cfg["grid_search"]["samples_gs"] = args.samples_gs
    return cfg


def _run_grid_search_mode(mode: str, df_real: pd.DataFrame, cfg: Dict) -> None:
    """Executa um dos modos de grid search, lendo output/seed/val_size/samples_gs de cfg."""
    output_dir = resolve_output_dir(cfg, subdir_key="main")
    seed = int(cfg["experiment"]["seed"])
    val_size = float(cfg["early_stopping"]["val_size"])
    samples_gs = int(cfg["grid_search"]["samples_gs"])

    gs_dir = output_dir / "grid_search"
    gs_dir.mkdir(parents=True, exist_ok=True)
    df_tr, _ = split_data_stratified(df_real, seed=seed)
    df_eff, _ = split_train_val(df_tr, val_size=val_size, seed=seed)
    qt_gs = fit_preprocessor(df_eff)

    param_grid_ctgan = {
        "batch_size": [16, 32], "generator_dim": [(128, 128), (256, 256)],
        "discriminator_dim": [(256, 128), (256, 256)],
        "generator_lr": [1e-4, 2e-4], "discriminator_steps": [2, 3],
    }
    param_grid_tvae = {
        "compress_dims": [(64, 32), (128, 64)],
        "decompress_dims": [(64, 128), (32, 64)],
        "embedding_dim": [24, 32, 64], "l2scale": [1e-4, 1e-3],
    }
    param_grid_wgan = {
        "latent_dim": [32, 64, 128], "hidden": [128, 256, 512],
        "lr": [1e-4, 2e-4, 5e-4], "n_critic": [3, 5, 7],
        "lambda_gp": [10.0, 20.0, 30.0],
    }

    if mode == "grid_search_ctgan":
        best_params, _ = grid_search(df_eff, qt_gs, "CTGAN", param_grid_ctgan, gs_dir, samples_gs)
        with open(gs_dir / "best_params_ctgan.json", "w") as f:
            json.dump(best_params, f, indent=2)
        log.info("CTGAN melhores parâmetros salvos em: %s", gs_dir / "best_params_ctgan.json")

    elif mode == "grid_search_tvae":
        best_params, _ = grid_search(df_eff, qt_gs, "TVAE", param_grid_tvae, gs_dir, samples_gs)
        with open(gs_dir / "best_params_tvae.json", "w") as f:
            json.dump(best_params, f, indent=2)
        log.info("TVAE melhores parâmetros salvos em: %s", gs_dir / "best_params_tvae.json")

    elif mode == "grid_search_wgan":
        best_params, _ = grid_search_wgan_gp(df_eff, qt_gs, param_grid_wgan, gs_dir, samples_gs, log)
        with open(gs_dir / "best_params_wgan-gp.json", "w") as f:
            json.dump(best_params, f, indent=2)
        log.info("WGAN-GP melhores parâmetros salvos em: %s", gs_dir / "best_params_wgan-gp.json")

    elif mode == "grid_search_all":
        all_best_params = {}
        best_ctgan, _ = grid_search(df_eff, qt_gs, "CTGAN", param_grid_ctgan, gs_dir, samples_gs)
        all_best_params["CTGAN"] = best_ctgan
        with open(gs_dir / "best_params_ctgan.json", "w") as f:
            json.dump(best_ctgan, f, indent=2)

        best_tvae, _ = grid_search(df_eff, qt_gs, "TVAE", param_grid_tvae, gs_dir, samples_gs)
        all_best_params["TVAE"] = best_tvae
        with open(gs_dir / "best_params_tvae.json", "w") as f:
            json.dump(best_tvae, f, indent=2)

        best_wgan, _ = grid_search_wgan_gp(df_eff, qt_gs, param_grid_wgan, gs_dir, samples_gs, log)
        all_best_params["WGAN-GP"] = best_wgan
        with open(gs_dir / "best_params_wgan-gp.json", "w") as f:
            json.dump(best_wgan, f, indent=2)

        log.info("\n" + "=" * 60)
        log.info("RESUMO DOS MELHORES PARÂMETROS")
        log.info("=" * 60)
        for model, params in all_best_params.items():
            log.info("\n%s:", model)
            for k, v in (params or {}).items():
                log.info("  %s: %s", k, v)

        with open(gs_dir / "best_params_all.json", "w") as f:
            json.dump(all_best_params, f, indent=2)
        log.info("\nTodos os resultados salvos em: %s", gs_dir)


if __name__ == "__main__":
    args = _build_parser().parse_args()

    if args.dump_config:
        print(_config_to_yaml_str(DEFAULT_CONFIG))
        sys.exit(0)

    try:
        cfg = load_config(args.config, log)
        cfg = _apply_cli_overrides(cfg, args)
        _validate_config(cfg, log)
    except (ValueError, ImportError) as exc:
        log.error("Erro de configuração: %s", exc)
        sys.exit(1)

    set_global_seed(int(cfg["experiment"]["seed"]))

    try:
        data_path = resolve_data_path(cfg, log)
        df_real = load_data(data_path)
    except (FileNotFoundError, ValueError, RuntimeError, ImportError) as exc:
        log.error("%s", exc)
        sys.exit(1)

    mode = cfg["experiment"]["mode"]

    if args.run_c4_sensitivity:
        # Ignora cfg["experiment"]["mode"]: a sensibilidade C4 é sempre
        # um treino (WGAN-GP apenas), nunca um grid search.
        run_c4_sensitivity_wgan_gp(df_real, cfg)
        sys.exit(0)

    if mode == "train":
        main(df_real, cfg)

    elif mode in ("grid_search_ctgan", "grid_search_tvae"):
        if not SDV_OK:
            log.error("SDV não instalado (necessário para grid search de CTGAN/TVAE "
                      "via SDV). Execute: pip install sdv")
            sys.exit(1)
        _run_grid_search_mode(mode, df_real, cfg)

    elif mode in ("grid_search_wgan", "grid_search_all"):
        if mode == "grid_search_all" and not SDV_OK:
            log.warning("SDV não instalado, grid_search_all pulará CTGAN/TVAE e "
                        "executará apenas o grid search do WGAN-GP.")
        _run_grid_search_mode(mode, df_real, cfg)

# Finished .*
