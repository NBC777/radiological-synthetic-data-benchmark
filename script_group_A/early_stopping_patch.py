"""
early_stopping_patch.py
========================
Patch de early stopping para train_grupo_A.py.

APENAS as funções que mudam ou são novas estão aqui.
Substitua as correspondentes no arquivo original.

Funções modificadas
-------------------
  run_ctgan      — blocos de épocas + EarlyStopper no val set
  run_tvae       — blocos de épocas + EarlyStopper no val set
  run_wgan_gp    — substitui W_dist de treino por MMD² no val set
  main           — cria df_val a partir de df_train; repassa para treino
  _build_parser  — novos flags: --es_patience, --es_min_delta, --es_val_size

Funções novas
-------------
  EarlyStopper          — classe reutilizável por todos os modelos
  _eval_mmd_val         — calcula MMD² no val set (sem refit do QT)
  _split_train_val      — divide df_train em treino_efetivo + val
"""

# ════════════════════════════════════════════════════════════════════════════
# IMPORTS (acrescente ao bloco de imports do arquivo original se ausentes)
# ════════════════════════════════════════════════════════════════════════════

from __future__ import annotations

import argparse
import logging
import time
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer

# Os demais imports já existem no arquivo original.


# ════════════════════════════════════════════════════════════════════════════
# NOVA CLASSE — EarlyStopper
# ════════════════════════════════════════════════════════════════════════════

@dataclass
class EarlyStopper:
    """
    Early stopping reutilizável e independente de modelo.

    Monitora uma métrica de validação (menor = melhor) e sinaliza
    parada quando não há melhoria suficiente por `patience` verificações.

    Parâmetros
    ----------
    patience    : int   — verificações consecutivas sem melhoria antes de parar.
    min_delta   : float — melhoria mínima absoluta para ser considerada progresso.
    warmup      : int   — verificações iniciais ignoradas (sem possibilidade de stop).

    Uso
    ---
        es = EarlyStopper(patience=10, min_delta=1e-4, warmup=5)
        for bloco in range(max_blocos):
            val_score = treinar_e_avaliar_bloco(...)
            if es.step(val_score):
                modelo.load_state(es.best_state)
                break
    """
    patience  : int   = 10
    min_delta : float = 1e-4
    warmup    : int   = 5

    # Estado interno — não configure externamente
    best_score       : float = field(default=float("inf"), init=False)
    best_state       : object = field(default=None,         init=False)
    checks_no_improve: int   = field(default=0,             init=False)
    n_checks         : int   = field(default=0,             init=False)
    best_check       : int   = field(default=0,             init=False)

    def step(self, score: float, state: object = None) -> bool:
        """
        Registra uma verificação.

        Parâmetros
        ----------
        score : métrica de validação atual (menor = melhor).
        state : objeto a preservar quando score for o melhor
                (ex.: deepcopy(model.state_dict())).

        Retorna
        -------
        True  → deve parar.
        False → continua treinando.
        """
        self.n_checks += 1

        if score < self.best_score - self.min_delta:
            self.best_score  = score
            self.best_check  = self.n_checks
            self.best_state  = state
            self.checks_no_improve = 0
        else:
            self.checks_no_improve += 1

        if self.n_checks <= self.warmup:
            return False

        return self.checks_no_improve >= self.patience

    @property
    def improved(self) -> bool:
        """True se a última chamada a step() foi uma melhoria."""
        return self.checks_no_improve == 0

    def summary(self) -> str:
        return (
            f"EarlyStopper | melhor={self.best_score:.6f} "
            f"(check {self.best_check}) | "
            f"sem melhoria={self.checks_no_improve}/{self.patience}"
        )


# ════════════════════════════════════════════════════════════════════════════
# NOVA FUNÇÃO — _split_train_val
# ════════════════════════════════════════════════════════════════════════════

def _split_train_val(
    df_train: pd.DataFrame,
    val_size: float = 0.15,
    seed: int = 42,
    logger: logging.Logger = logging.getLogger(),
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Divide df_train em treino_efetivo (85%) e val (15%).

    O val set é usado EXCLUSIVAMENTE para monitorar early stopping.
    Nunca é visto pelos modelos durante o treinamento.

    Por que 15% e não 30%?
    Com N=109 e split externo 70/30, df_train tem ≈76 amostras.
    15% interno → val≈11, treino_efetivo≈65 — mínimo funcional.
    Aumentar para 20% reduz o treino_efetivo para 61, prejudicando
    modelos adversariais em datasets tão pequenos.

    Parâmetros
    ----------
    val_size : fração de df_train reservada para validação.
    """
    df_eff, df_val = train_test_split(
        df_train, test_size=val_size, random_state=seed, shuffle=True,
    )
    logger.info(
        "Split interno treino/val: treino_efetivo=%d | val=%d (%.0f%%)",
        len(df_eff), len(df_val), val_size * 100,
    )
    return df_eff, df_val


# ════════════════════════════════════════════════════════════════════════════
# NOVA FUNÇÃO — _eval_mmd_val
# ════════════════════════════════════════════════════════════════════════════

def _eval_mmd_val(
    synth,                          # objeto SDV (CTGAN/TVAE) ou callable
    df_val: pd.DataFrame,
    qt: QuantileTransformer,
    n_samples: int,
    is_wgan: bool = False,
    G: Optional[object] = None,
    latent_dim: int = 64,
    device: Optional[object] = None,
    logger: logging.Logger = logging.getLogger(),
) -> float:
    """
    Gera amostras sintéticas e calcula MMD² contra df_val.

    Usado pelo EarlyStopper em todos os três modelos.
    O QuantileTransformer (qt) não é refitado — apenas usado para
    inverse_transform das amostras do WGAN-GP.

    Parâmetros
    ----------
    synth       : CTGANSynthesizer | TVAESynthesizer | None (para WGAN)
    df_val      : conjunto de validação (nunca visto no treino)
    qt          : QuantileTransformer já fitado em treino_efetivo
    n_samples   : número de amostras sintéticas a gerar (= len(df_val))
    is_wgan     : True → usa G (WGenerator) em vez de synth
    G           : WGenerator (necessário quando is_wgan=True)
    latent_dim  : dimensão do vetor latente do WGAN-GP
    device      : torch.device (necessário quando is_wgan=True)
    """
    import torch

    try:
        if is_wgan:
            # Geração WGAN-GP
            assert G is not None and device is not None
            G.eval()
            with torch.no_grad():
                z    = torch.randn(n_samples, latent_dim, device=device)
                fake = G(z).cpu().numpy()
            G.train()
            df_syn = pd.DataFrame(
                np.clip(qt.inverse_transform(fake), 0.0, None),
                columns=CONTINUOUS_COLS,
            )
        else:
            # Geração SDV (CTGAN / TVAE)
            df_syn = synth.sample(n_samples)
            for col in CONTINUOUS_COLS:
                if col in df_syn.columns:
                    df_syn[col] = np.clip(df_syn[col], 0.0, None)

        nm   = min(len(df_val), len(df_syn), 200)
        X_v  = df_val[CONTINUOUS_COLS].values[:nm].astype(float)
        X_s  = df_syn[CONTINUOUS_COLS].values[:nm].astype(float)
        mmd2 = mmd_rbf(X_v, X_s, logger)
        logger.debug("MMD² val=%.6f (n=%d)", mmd2, nm)
        return mmd2

    except Exception as exc:
        logger.warning("_eval_mmd_val falhou: %s", exc)
        return float("inf")


# ════════════════════════════════════════════════════════════════════════════
# FUNÇÃO MODIFICADA — run_ctgan
# ════════════════════════════════════════════════════════════════════════════

def run_ctgan(
    df_train: pd.DataFrame,
    qt: QuantileTransformer,
    n_samples: int,
    run_dir: Path,
    epochs: int = 4500,
    logger: logging.Logger = logging.getLogger(),
    # ── Novos parâmetros de early stopping ──────────────────────────────
    df_val: Optional[pd.DataFrame] = None,
    es_patience: int   = 10,
    es_min_delta: float = 1e-4,
    es_warmup: int     = 5,
    es_block: int      = 300,    # épocas por bloco de avaliação
    es_val_size: float = 0.15,   # usado se df_val não for fornecido
    **kwargs,
) -> pd.DataFrame:
    """
    CTGAN com early stopping baseado em MMD² no val set.

    Estratégia de blocos
    --------------------
    O SDV não expõe callbacks de época, então o treinamento é dividido
    em blocos de `es_block` épocas. Após cada bloco, o modelo gera
    amostras e o MMD² é calculado contra df_val.

    Se df_val não for fornecido, é criado internamente a partir de
    df_train (split es_val_size). Neste caso, o treino efetivo é
    df_train sem o val set.

    Parâmetros novos
    ----------------
    df_val       : val set externo (recomendado — fornecido por main()).
    es_patience  : blocos sem melhoria antes de parar.
    es_min_delta : melhoria mínima de MMD² para contar como progresso.
    es_warmup    : blocos iniciais ignorados pelo early stopping.
    es_block     : épocas por bloco de avaliação.
    es_val_size  : fração usada se df_val não for fornecido.
    """
    assert SDV_OK, "SDV não instalado."

    logger.info("=" * 60)
    logger.info("CTGAN — early stopping ativado | épocas_máx=%d | bloco=%d",
                epochs, es_block)

    # ── Prepara val set ──────────────────────────────────────────────────
    if df_val is None:
        df_eff, df_val = _split_train_val(df_train, es_val_size,
                                          seed=42, logger=logger)
        logger.info("CTGAN: val set criado internamente (%d amostras)", len(df_val))
    else:
        df_eff = df_train
        logger.info("CTGAN: val set externo recebido (%d amostras)", len(df_val))

    # ── Parâmetros do modelo ─────────────────────────────────────────────
    meta = SingleTableMetadata()
    meta.detect_from_dataframe(df_eff[CONTINUOUS_COLS])

    batch_size          = int(kwargs.get("batch_size", 32))
    generator_dim       = kwargs.get("generator_dim", (256, 256))
    discriminator_dim   = kwargs.get("discriminator_dim", (256, 256))
    generator_lr        = float(kwargs.get("generator_lr", 2e-4))
    discriminator_lr    = float(kwargs.get("discriminator_lr", 2e-4))
    discriminator_steps = int(kwargs.get("discriminator_steps", 2))
    pac                 = int(kwargs.get("pac", 1))
    enable_gpu          = torch.cuda.is_available()

    batch_size = max(2, min(batch_size, len(df_eff)))
    if batch_size % 2 != 0:
        batch_size -= 1
    batch_size = max(batch_size, 2)

    logger.debug("Parâmetros CTGAN: bs=%d, gen_dim=%s, disc_dim=%s, "
                 "gen_lr=%.1e, disc_lr=%.1e, disc_steps=%d, pac=%d",
                 batch_size, generator_dim, discriminator_dim,
                 generator_lr, discriminator_lr, discriminator_steps, pac)

    # ── Early stopper ────────────────────────────────────────────────────
    es = EarlyStopper(patience=es_patience,
                      min_delta=es_min_delta,
                      warmup=es_warmup)

    best_synth  = None
    n_blocos    = max(1, epochs // es_block)
    t0          = time.time()
    epoch_total = 0

    for bloco in range(1, n_blocos + 1):
        epocas_bloco = min(es_block, epochs - epoch_total)
        if epocas_bloco <= 0:
            break

        logger.debug("CTGAN bloco %d/%d | %d épocas", bloco, n_blocos, epocas_bloco)

        # Cria e treina sintetizador por epocas_bloco épocas
        synth = CTGANSynthesizer(
            meta,
            epochs=epocas_bloco,
            batch_size=batch_size,
            generator_dim=generator_dim,
            discriminator_dim=discriminator_dim,
            generator_lr=generator_lr,
            discriminator_lr=discriminator_lr,
            discriminator_steps=discriminator_steps,
            pac=pac,
            verbose=False,
            enable_gpu=enable_gpu,
        )
        synth.fit(df_eff[CONTINUOUS_COLS])
        epoch_total += epocas_bloco

        # Avalia no val set
        mmd2 = _eval_mmd_val(synth, df_val, qt,
                              n_samples=min(len(df_val), 100),
                              logger=logger)

        logger.info("CTGAN | bloco %2d/%d | épocas=%d | MMD²_val=%.6f | %s",
                    bloco, n_blocos, epoch_total, mmd2, es.summary())

        # Preserva melhor modelo em memória
        state = deepcopy(synth)

        if es.step(mmd2, state):
            logger.info(
                "CTGAN early stopping no bloco %d | %s",
                bloco, es.summary(),
            )
            break

        if es.improved:
            best_synth = state

    # Restaura melhor modelo
    if es.best_state is not None:
        best_synth = es.best_state
        logger.info("CTGAN: melhor modelo restaurado do bloco %d "
                    "(MMD²_val=%.6f)", es.best_check, es.best_score)
    elif best_synth is None:
        best_synth = synth   # fallback: último modelo treinado

    elapsed = time.time() - t0
    logger.info("CTGAN treinado em %.1f s | épocas efetivas=%d", elapsed, epoch_total)

    # Salva modelo
    model_path = run_dir / "modelos" / "ctgan.pkl"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    best_synth.save(str(model_path))
    logger.info("Modelo CTGAN salvo: %s", model_path)

    df_syn = best_synth.sample(n_samples)[CONTINUOUS_COLS]
    for col in CONTINUOUS_COLS:
        df_syn[col] = np.clip(df_syn[col], 0.0, None)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    logger.info("CTGAN gerou %d amostras sintéticas.", len(df_syn))
    return df_syn


# ════════════════════════════════════════════════════════════════════════════
# FUNÇÃO MODIFICADA — run_tvae
# ════════════════════════════════════════════════════════════════════════════

def run_tvae(
    df_train: pd.DataFrame,
    qt: QuantileTransformer,
    n_samples: int,
    run_dir: Path,
    epochs: int = 5500,
    logger: logging.Logger = logging.getLogger(),
    # ── Novos parâmetros de early stopping ──────────────────────────────
    df_val: Optional[pd.DataFrame] = None,
    es_patience: int    = 10,
    es_min_delta: float = 1e-4,
    es_warmup: int      = 5,
    es_block: int       = 300,
    es_val_size: float  = 0.15,
    **kwargs,
) -> pd.DataFrame:
    """
    TVAE com early stopping baseado em MMD² no val set.

    A lógica de blocos é idêntica ao run_ctgan — o SDV não expõe
    callbacks internos, então o controle é feito externamente.

    Por que monitorar MMD² e não a ELBO?
    A ELBO (Evidence Lower Bound) é a loss interna do TVAE e mede
    quão bem o modelo reconstrói os dados de treino. MMD² mede
    quão próxima a distribuição sintética está da distribuição real
    no val set — que é o que importa para o artigo. Monitorar ELBO
    levaria a overfitting ao treino sem garantia de generalização.
    """
    assert SDV_OK, "SDV não instalado."

    logger.info("=" * 60)
    logger.info("TVAE — early stopping ativado | épocas_máx=%d | bloco=%d",
                epochs, es_block)

    # ── Prepara val set ──────────────────────────────────────────────────
    if df_val is None:
        df_eff, df_val = _split_train_val(df_train, es_val_size,
                                          seed=42, logger=logger)
        logger.info("TVAE: val set criado internamente (%d amostras)", len(df_val))
    else:
        df_eff = df_train
        logger.info("TVAE: val set externo recebido (%d amostras)", len(df_val))

    # ── Parâmetros ───────────────────────────────────────────────────────
    meta = SingleTableMetadata()
    meta.detect_from_dataframe(df_eff[CONTINUOUS_COLS])

    compress_dims   = kwargs.get("compress_dims",   (64, 32))
    decompress_dims = kwargs.get("decompress_dims", (32, 64))
    embedding_dim   = int(kwargs.get("embedding_dim", 32))
    l2scale         = float(kwargs.get("l2scale", 1e-3))
    batch_size      = 32
    enable_gpu      = torch.cuda.is_available()

    logger.debug("Parâmetros TVAE: compress=%s, decompress=%s, "
                 "emb=%d, l2=%.1e",
                 compress_dims, decompress_dims, embedding_dim, l2scale)

    # ── Early stopper ────────────────────────────────────────────────────
    es = EarlyStopper(patience=es_patience,
                      min_delta=es_min_delta,
                      warmup=es_warmup)

    best_synth  = None
    n_blocos    = max(1, epochs // es_block)
    t0          = time.time()
    epoch_total = 0

    for bloco in range(1, n_blocos + 1):
        epocas_bloco = min(es_block, epochs - epoch_total)
        if epocas_bloco <= 0:
            break

        logger.debug("TVAE bloco %d/%d | %d épocas", bloco, n_blocos, epocas_bloco)

        synth = TVAESynthesizer(
            meta,
            epochs=epocas_bloco,
            batch_size=batch_size,
            compress_dims=compress_dims,
            decompress_dims=decompress_dims,
            embedding_dim=embedding_dim,
            l2scale=l2scale,
            verbose=False,
            enable_gpu=enable_gpu,
        )
        synth.fit(df_eff[CONTINUOUS_COLS])
        epoch_total += epocas_bloco

        mmd2 = _eval_mmd_val(synth, df_val, qt,
                              n_samples=min(len(df_val), 100),
                              logger=logger)

        logger.info("TVAE  | bloco %2d/%d | épocas=%d | MMD²_val=%.6f | %s",
                    bloco, n_blocos, epoch_total, mmd2, es.summary())

        state = deepcopy(synth)

        if es.step(mmd2, state):
            logger.info(
                "TVAE early stopping no bloco %d | %s",
                bloco, es.summary(),
            )
            break

        if es.improved:
            best_synth = state

    # Restaura melhor
    if es.best_state is not None:
        best_synth = es.best_state
        logger.info("TVAE: melhor modelo restaurado do bloco %d "
                    "(MMD²_val=%.6f)", es.best_check, es.best_score)
    elif best_synth is None:
        best_synth = synth

    elapsed = time.time() - t0
    logger.info("TVAE treinado em %.1f s | épocas efetivas=%d", elapsed, epoch_total)

    # Plot da loss (último bloco)
    try:
        lv = best_synth.get_loss_values()
        if lv is not None and len(lv) > 0:
            _plot_tvae_loss(lv, embedding_dim, run_dir, logger)
    except Exception as exc:
        logger.debug("Não foi possível extrair loss do TVAE: %s", exc)

    model_path = run_dir / "modelos" / "tvae.pkl"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    best_synth.save(str(model_path))
    logger.info("Modelo TVAE salvo: %s", model_path)

    df_syn = best_synth.sample(n_samples)[CONTINUOUS_COLS]
    for col in CONTINUOUS_COLS:
        df_syn[col] = np.clip(df_syn[col], 0.0, None)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    logger.info("TVAE gerou %d amostras sintéticas.", len(df_syn))
    return df_syn


# ════════════════════════════════════════════════════════════════════════════
# FUNÇÃO MODIFICADA — run_wgan_gp
# ════════════════════════════════════════════════════════════════════════════

def run_wgan_gp(
    df_train: pd.DataFrame,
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
    # ── Parâmetros de early stopping (substituem warmup + patience antigos) ──
    df_val: Optional[pd.DataFrame] = None,
    es_patience: int    = 15,     # épocas de avaliação sem melhoria
    es_min_delta: float = 1e-4,   # melhoria mínima de MMD²
    es_warmup: int      = 5,      # épocas de avaliação ignoradas
    es_check_interval: int = 100, # a cada quantas épocas avalia val MMD²
    es_val_size: float  = 0.15,   # fração interna se df_val=None
    logger: logging.Logger = logging.getLogger(),
) -> pd.DataFrame:
    """
    WGAN-GP com early stopping baseado em MMD² no val set.

    Diferença em relação à versão anterior
    ---------------------------------------
    Antes: monitorava W_dist de TREINO (problemático — W_dist pode
           cair monotonicamente mesmo com o gerador overfittando).

    Agora: a cada `es_check_interval` épocas, o Generator gera amostras
           e o MMD² é calculado contra df_val (nunca visto no treino).
           O EarlyStopper decide se para ou continua.

    Por que não usar W_dist como critério?
    W_dist mede o quão bem o Crítico distingue real de fake — é uma
    métrica interna do adversário, não uma medida de qualidade das
    amostras geradas. Dois modelos podem ter o mesmo W_dist e MMD²
    completamente diferentes. MMD² no val set é mais alinhado com o
    que medimos no artigo.

    Parâmetros novos
    ----------------
    df_val            : val set externo (recomendado via main()).
    es_patience       : verificações sem melhoria antes de parar.
    es_min_delta      : delta mínimo de MMD² para contar melhoria.
    es_warmup         : verificações iniciais sem possibilidade de stop.
    es_check_interval : épocas entre verificações do val MMD².
    es_val_size       : fração de df_train para val set interno.
    """
    logger.info("=" * 60)
    logger.info("WGAN-GP — early stopping via MMD²_val | épocas=%d | "
                "check_interval=%d", epochs, es_check_interval)
    logger.debug("Parâmetros: latent=%d, hidden=%d, λ_gp=%.1f, "
                 "n_critic=%d, lr=%.1e, bs=%d",
                 latent_dim, hidden, lambda_gp, n_critic, lr, batch_size)

    # ── Prepara val set ──────────────────────────────────────────────────
    if df_val is None:
        df_eff, df_val = _split_train_val(df_train, es_val_size,
                                          seed=42, logger=logger)
        logger.info("WGAN-GP: val set criado internamente (%d amostras)",
                    len(df_val))
    else:
        df_eff = df_train
        logger.info("WGAN-GP: val set externo recebido (%d amostras)",
                    len(df_val))

    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Dispositivo: %s", device)

    # [FIX-3] Transforma df_eff (não df_train completo) com qt pré-fitado
    X_norm   = transform(df_eff, qt)
    data_dim = X_norm.shape[1]

    logger.debug("X_norm — min=%.3f, max=%.3f, mean=%.3f, std=%.3f",
                 X_norm.min(), X_norm.max(), X_norm.mean(), X_norm.std())

    bs = max(2, min(batch_size, len(df_eff)))
    if bs % 2 != 0:
        bs -= 1
    bs = max(bs, 2)

    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.FloatTensor(X_norm)),
        batch_size=bs, shuffle=True, drop_last=False,
        pin_memory=device.type == "cuda",
    )
    logger.debug("DataLoader: bs=%d, n_batches=%d", bs, len(loader))

    # Redes e optimizers
    G    = WGenerator(latent_dim, data_dim, hidden).to(device)
    C    = WCritic(data_dim, hidden).to(device)
    optG = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.9))
    optC = torch.optim.Adam(C.parameters(), lr=lr, betas=(0.5, 0.9))

    schedulerG = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optG, mode="min", factor=0.8, patience=400, min_lr=1e-7)
    schedulerC = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optC, mode="min", factor=0.8, patience=400, min_lr=1e-7)

    # Histórico e early stopper
    hist: Dict[str, List] = {
        "epoch": [], "w_dist": [], "gp": [], "loss_G": [], "loss_C": [],
        "mmd_val": [], "mmd_val_epoch": [],
    }
    es = EarlyStopper(patience=es_patience,
                      min_delta=es_min_delta,
                      warmup=es_warmup)

    t0 = time.time()

    for epoch in range(1, epochs + 1):
        eW, eGP, eG, eC = [], [], [], []

        for (xb,) in loader:
            xb = xb.to(device)
            n  = xb.size(0)

            # ── Crítico ────────────────────────────────────────────────
            for _ in range(n_critic):
                z    = torch.randn(n, latent_dim, device=device)
                fake = G(z).detach()
                gp   = gradient_penalty(C, xb, fake, device, lambda_gp)
                dr   = C(xb).mean()
                df_  = C(fake).mean()
                lC   = df_ - dr + gp
                optC.zero_grad()
                lC.backward()
                torch.nn.utils.clip_grad_norm_(C.parameters(), max_norm=1.0)
                optC.step()
                eW.append((dr - df_).item())
                eGP.append(gp.item())
                eC.append(lC.item())

            # ── Generator ──────────────────────────────────────────────
            z    = torch.randn(n, latent_dim, device=device)
            fake = G(z)
            lG   = -C(fake).mean()
            optG.zero_grad()
            lG.backward()
            torch.nn.utils.clip_grad_norm_(G.parameters(), max_norm=1.0)
            optG.step()
            eG.append(lG.item())

        # ── Métricas da época ────────────────────────────────────────
        mean_w  = float(np.mean(eW))
        mean_gp = float(np.mean(eGP))
        mean_lG = float(np.mean(eG))
        mean_lC = float(np.mean(eC))

        hist["epoch"].append(epoch)
        hist["w_dist"].append(mean_w)
        hist["gp"].append(mean_gp)
        hist["loss_G"].append(mean_lG)
        hist["loss_C"].append(mean_lC)

        schedulerG.step(mean_lG)
        schedulerC.step(mean_lC)

        if epoch % log_interval == 0:
            gp_ok = "✓" if 8.0 < mean_gp < 12.0 else "⚠"
            logger.info(
                "Epoch %4d/%d | W_dist=%+.4f | GP=%.4f%s | "
                "lossG=%+.4f | lr=%.1e",
                epoch, epochs, mean_w, mean_gp, gp_ok,
                mean_lG, optG.param_groups[0]["lr"],
            )

        # ── Verificação de early stopping (a cada es_check_interval) ────
        if epoch % es_check_interval == 0:
            mmd2_val = _eval_mmd_val(
                synth=None, df_val=df_val, qt=qt,
                n_samples=min(len(df_val), 100),
                is_wgan=True, G=G,
                latent_dim=latent_dim, device=device,
                logger=logger,
            )
            hist["mmd_val"].append(mmd2_val)
            hist["mmd_val_epoch"].append(epoch)

            # Estado atual do Generator (deepcopy in-memory)
            current_state = deepcopy(G.state_dict())

            logger.info(
                "Epoch %4d | MMD²_val=%.6f | %s",
                epoch, mmd2_val, es.summary(),
            )

            if es.step(mmd2_val, current_state):
                logger.info(
                    "WGAN-GP early stopping na época %d | %s",
                    epoch, es.summary(),
                )
                break

    elapsed = time.time() - t0
    logger.info(
        "WGAN-GP treinado em %.1f s | épocas=%d | "
        "melhor MMD²_val=%.6f (check %d)",
        elapsed, len(hist["epoch"]),
        es.best_score, es.best_check,
    )

    # ── Restaura melhor Generator ────────────────────────────────────────
    if es.best_state is not None:
        G.load_state_dict(es.best_state)
        logger.info("WGAN-GP: melhor Generator restaurado (check %d, "
                    "MMD²_val=%.6f)", es.best_check, es.best_score)

    # ── Salva Generator + QT ─────────────────────────────────────────────
    model_dir = run_dir / "modelos"
    model_dir.mkdir(parents=True, exist_ok=True)

    gen_path = model_dir / "wgan_gp_generator_best.pt"
    torch.save({
        "state_dict":     G.state_dict(),
        "latent_dim":     latent_dim,
        "hidden":         hidden,
        "data_dim":       data_dim,
        "cols":           CONTINUOUS_COLS,
        "best_mmd2_val":  es.best_score,
        "best_check":     es.best_check,
    }, gen_path)

    qt_path = model_dir / "wgan_gp_qt.pkl"
    import joblib
    joblib.dump(qt, qt_path)

    logger.info("Generator salvo: %s", gen_path)
    logger.info("QuantileTransformer salvo: %s", qt_path)

    # Plot de loss (inclui MMD²_val)
    _plot_wgan_loss(hist, run_dir / "wgan_gp_loss.png", logger)

    # ── Geração final ────────────────────────────────────────────────────
    G.eval()
    with torch.no_grad():
        z    = torch.randn(n_samples, latent_dim, device=device)
        fake = G(z).cpu().numpy()

    df_syn = pd.DataFrame(
        np.clip(qt.inverse_transform(fake), 0.0, None),
        columns=CONTINUOUS_COLS,
    )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    logger.info("WGAN-GP gerou %d amostras sintéticas.", len(df_syn))
    return df_syn


# ════════════════════════════════════════════════════════════════════════════
# FUNÇÃO MODIFICADA — main
# ════════════════════════════════════════════════════════════════════════════

def main(
    df_full: pd.DataFrame,
    output_dir: Path,
    n_repeats: int   = 1,
    # ── Novos parâmetros de early stopping (repassados aos modelos) ──────
    es_patience: int    = 10,
    es_min_delta: float = 1e-4,
    es_val_size: float  = 0.15,
    es_block: int       = 300,
    es_check_interval: int = 100,
) -> None:
    """
    Loop principal — n_repeats runs independentes.

    Mudança em relação à versão anterior
    -------------------------------------
    Após o split externo 70/30, df_train é dividido internamente em
    df_train_eff (85%) e df_val (15%). df_val é passado explicitamente
    para run_ctgan, run_tvae e run_wgan_gp — todos usam o mesmo val set
    por run, garantindo comparabilidade entre modelos.

    Por que um único df_val por run (não por modelo)?
    Usando o mesmo val set para os três modelos, a comparação de
    MMD²_val entre eles é justa — qualquer diferença reflete o modelo,
    não variação do val set.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    log_global = build_logger(
        "grupo_A.main",
        log_file=output_dir / "grupo_A_global.log",
    )

    log_global.info("=" * 70)
    log_global.info("GRUPO A — MODELOS NÃO CONDICIONAIS | n_repeats=%d", n_repeats)
    log_global.info("Early stopping | patience=%d | min_delta=%.1e | "
                    "val_size=%.0f%%", es_patience, es_min_delta, es_val_size * 100)
    log_global.info("Dataset: %d amostras × %d variáveis", *df_full.shape)
    log_global.info("=" * 70)

    log_hardware(log_global)

    all_runs_results: Dict[str, List[dict]] = {
        "CTGAN": [], "TVAE": [], "WGAN-GP": [],
    }

    for run_id in range(n_repeats):
        run_seed = SEED + run_id * 1000
        run_dir  = output_dir / f"run_{run_id + 1:02d}"
        run_dir.mkdir(parents=True, exist_ok=True)

        run_log = build_logger(
            f"grupo_A.run{run_id + 1:02d}",
            log_file=run_dir / "run.log",
        )

        run_log.info("━" * 60)
        run_log.info("RUN %d/%d | seed=%d | dir=%s",
                     run_id + 1, n_repeats, run_seed, run_dir)
        run_log.info("━" * 60)

        set_global_seed(run_seed, run_log)

        # ── Split externo 70/30 (holdout) ────────────────────────────────
        df_train, df_test = split_data(df_full, test_size=0.30,
                                       seed=run_seed, logger=run_log)

        # ── Split interno para val set de early stopping ──────────────────
        #    df_train  →  df_train_eff (85%)  +  df_val (15%)
        #    df_val é passado para os três modelos — mesmo val por run.
        df_train_eff, df_val = _split_train_val(
            df_train, val_size=es_val_size,
            seed=run_seed, logger=run_log,
        )
        run_log.info("Partições | treino_eff=%d | val=%d | test=%d",
                     len(df_train_eff), len(df_val), len(df_test))

        # ── QuantileTransformer fitado em df_train_eff ────────────────────
        qt = fit_preprocessor(df_train_eff, run_log)

        n_samples = len(df_test)

        # ── Treinamento ───────────────────────────────────────────────────
        synth_dict: Dict[str, pd.DataFrame] = {}

        if SDV_OK:
            try:
                synth_dict["CTGAN"] = run_ctgan(
                    df_train_eff, qt, n_samples, run_dir,
                    logger=run_log,
                    df_val=df_val,          # val set compartilhado
                    es_patience=es_patience,
                    es_min_delta=es_min_delta,
                    es_block=es_block,
                )
            except Exception as exc:
                run_log.error("CTGAN falhou: %s", exc)

            try:
                synth_dict["TVAE"] = run_tvae(
                    df_train_eff, qt, n_samples, run_dir,
                    logger=run_log,
                    df_val=df_val,
                    es_patience=es_patience,
                    es_min_delta=es_min_delta,
                    es_block=es_block,
                )
            except Exception as exc:
                run_log.error("TVAE falhou: %s", exc)

        try:
            synth_dict["WGAN-GP"] = run_wgan_gp(
                df_train_eff, qt, n_samples, run_dir,
                logger=run_log,
                df_val=df_val,
                es_patience=es_patience,
                es_min_delta=es_min_delta,
                es_check_interval=es_check_interval,
            )
        except Exception as exc:
            run_log.error("WGAN-GP falhou: %s", exc)

        # ── Avaliação no holdout test (df_test) ───────────────────────────
        run_results = []
        for model_name, df_syn in synth_dict.items():
            try:
                res = evaluate(df_train_eff, df_test, df_syn,
                               model_name, run_log)
                res["run_id"] = run_id + 1
                res["seed"]   = run_seed
                run_results.append(res)
                all_runs_results[model_name].append(res)
            except Exception as exc:
                run_log.error("Avaliação de %s falhou: %s", model_name, exc)

        # ── Salva CSVs e visualizações ────────────────────────────────────
        for model_name, df_syn in synth_dict.items():
            safe = model_name.lower().replace("-", "_")
            p    = run_dir / f"sintetico_{safe}.csv"
            df_syn.to_csv(p, index=False)
            run_log.info("CSV sintético salvo: %s", p)

        if run_results:
            save_metrics_csv(run_results, run_dir / "metricas.csv", run_log)
            plot_all(df_test, synth_dict, run_dir, run_log)

        run_log.info("Run %d/%d concluída.", run_id + 1, n_repeats)

    # ── Reprodutibilidade ─────────────────────────────────────────────────
    if n_repeats > 1:
        log_global.info("=" * 70)
        log_global.info("ANÁLISE DE REPRODUTIBILIDADE (%d runs)", n_repeats)
        log_global.info("=" * 70)

        metrics = [
            "ks_mean", "ks_pass_pct", "w1_mean", "mmd",
            "frob_corr", "r2_corr", "tstr_r2",
            "discriminator_auc", "ratio_RaTh_delta_pct",
        ]
        summary_rows = []

        for model_name, results_list in all_runs_results.items():
            if not results_list:
                continue
            row: dict = {"Modelo": model_name, "n_runs": len(results_list)}
            for metric in metrics:
                vals = [r[metric] for r in results_list
                        if metric in r and r[metric] is not None]
                vals = [v for v in vals if not np.isnan(float(v))]
                row[f"{metric}_mean"] = round(np.mean(vals), 6) if vals else np.nan
                row[f"{metric}_std"]  = round(np.std(vals),  6) if vals else np.nan
            summary_rows.append(row)
            log_global.info(
                "%s (n=%d) | KS=%.4f±%.4f | MMD²=%.6f±%.6f | "
                "TSTR R²=%.4f±%.4f | AUC=%.4f±%.4f",
                model_name, len(results_list),
                row.get("ks_mean_mean",  np.nan), row.get("ks_mean_std",  np.nan),
                row.get("mmd_mean",      np.nan), row.get("mmd_std",      np.nan),
                row.get("tstr_r2_mean",  np.nan), row.get("tstr_r2_std",  np.nan),
                row.get("discriminator_auc_mean", np.nan),
                row.get("discriminator_auc_std",  np.nan),
            )

        df_summary = pd.DataFrame(summary_rows)
        csv_path   = output_dir / "reproducibility_summary.csv"
        df_summary.to_csv(csv_path, index=False)
        log_global.info("Resumo de reprodutibilidade: %s", csv_path)

    log_global.info("Grupo A concluído. Saídas em: %s", output_dir.resolve())


# ════════════════════════════════════════════════════════════════════════════
# FUNÇÃO MODIFICADA — _build_parser
# ════════════════════════════════════════════════════════════════════════════

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Grupo A — Modelos Não-Condicionais (CTGAN, TVAE, WGAN-GP)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos:
  # Treinamento com early stopping (padrões)
  python train_grupo_A.py --mode train --data dados.csv

  # Early stopping mais agressivo (datasets muito pequenos)
  python train_grupo_A.py --mode train --data dados.csv \\
      --es_patience 5 --es_min_delta 1e-3 --es_val_size 0.20

  # 10 execuções independentes
  python train_grupo_A.py --mode train --data dados.csv --repeats 10

  # Grid search
  python train_grupo_A.py --mode grid_search_all --data dados.csv
        """,
    )
    p.add_argument("--mode", default="train",
                   choices=["train", "grid_search_ctgan",
                             "grid_search_tvae", "grid_search_all"],
                   help="Modo de execução (padrão: train)")
    p.add_argument("--data",    type=Path, default=None,
                   help="Caminho para o CSV de dados reais")
    p.add_argument("--output",  type=Path, default=DEFAULT_OUT,
                   help=f"Diretório de saída (padrão: {DEFAULT_OUT})")
    p.add_argument("--repeats", type=int,  default=1,
                   help="Execuções independentes (padrão: 1)")
    p.add_argument("--samples_gs", type=int, default=150,
                   help="Amostras para grid search (padrão: 150)")

    # ── Novos argumentos de early stopping ──────────────────────────────
    es = p.add_argument_group("Early Stopping")
    es.add_argument(
        "--es_patience", type=int, default=10,
        help="Verificações sem melhoria antes de parar "
             "(CTGAN/TVAE: blocos; WGAN: checks). Padrão: 10",
    )
    es.add_argument(
        "--es_min_delta", type=float, default=1e-4,
        help="Melhoria mínima de MMD²_val para contar como progresso. "
             "Padrão: 1e-4",
    )
    es.add_argument(
        "--es_val_size", type=float, default=0.15,
        help="Fração de df_train reservada para val set interno. "
             "Ignorado se main() receber df_val externo. Padrão: 0.15",
    )
    es.add_argument(
        "--es_block", type=int, default=300,
        help="Épocas por bloco de avaliação para CTGAN e TVAE. Padrão: 300",
    )
    es.add_argument(
        "--es_check_interval", type=int, default=100,
        help="Épocas entre verificações de val MMD² no WGAN-GP. Padrão: 100",
    )
    return p
