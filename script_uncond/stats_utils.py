"""
stats_utils.py

Módulo de estatística compartilhado entre `train_group_A.py`,
`plots_results.py` e `compute_dependence_diagnostics.py`.

Implementa as correções estatísticas observadas no primeiro manuscrito:

  1. Teste t pareado corrigido de Nadeau & Bengio (2003), com correção de
     Holm-Bonferroni para múltiplas comparações. Corrige a subestimação da
     variância que ocorre quando os "folds" de uma validação cruzada
     repetida NÃO são amostras independentes (o mesmo dado de treino
     aparece em múltiplos folds), o que viola a premissa do teste de
     Friedman padrão e infla a significância estatística.

  2. TOST (Two One-Sided Tests, Schuermann 1987/Lakens 2017) e intervalo
     de confiança bootstrap, para testar EQUIVALÊNCIA prática (não apenas
     ausência de diferença) entre dois critérios de seleção de checkpoint
     (ex.: NLL vs. MMD2 no RealNVP, Seção 5.3 do artigo).

Todas as funções são puras (sem estado global) e dependem apenas de
numpy/scipy, para poderem ser importadas de qualquer um dos scripts do
pipeline sem criar dependência circular.

REFERÊNCIAS:

Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error.
    Machine Learning, 52(3), 239-281.
Bouckaert, R. R., & Frank, E. (2004). Evaluating the replicability of
    significance tests for comparing learning algorithms. PAKDD.
Holm, S. (1979). A simple sequentially rejective multiple test procedure.
    Scandinavian Journal of Statistics, 6(2), 65-70.
Lakens, D. (2017). Equivalence tests: A practical primer for t-tests,
    correlations, and meta-analyses. Social Psychological and Personality
    Science, 8(4), 355-362.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

__all__ = [
    "NadeauBengioResult",
    "nadeau_bengio_corrected_ttest",
    "HolmResult",
    "holm_bonferroni",
    "pairwise_nadeau_bengio_holm",
    "BootstrapResult",
    "bootstrap_ci",
    "TOSTResult",
    "tost_paired_equivalence",
]

#==
# 1. TESTE T PAREADO DE NADEAU-BENGIO
#==


@dataclass
class NadeauBengioResult:
    """Resultado de um teste t pareado corrigido de Nadeau-Bengio (2003)."""

    mean_diff: float
    t_stat: float
    p_value: float
    dof: int
    correction_factor: float
    n_folds: int
    n_train: int
    n_test: int

    def __repr__(self) -> str:  # pragma: no cover - conveniência de log
        return (
            f"NadeauBengioResult(mean_diff={self.mean_diff:.6f}, "
            f"t={self.t_stat:.4f}, p={self.p_value:.6f}, dof={self.dof})"
        )


def nadeau_bengio_corrected_ttest(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_splits: int,
    n_repeats: int,
    n_train: int,
    n_test: int,
) -> NadeauBengioResult:
    """
    Teste t pareado corrigido de Nadeau & Bengio (2003) para comparar dois
    modelos avaliados nos MESMOS folds de uma validação cruzada repetida
    (k-fold com R repetições).

    A diferença com o teste t pareado padrão (`scipy.stats.ttest_rel`) está
    apenas no denominador: a variância amostral das diferenças é inflada
    pelo fator de correção

        correction = 1/(n_splits * n_repeats) + n_test/n_train,

    em vez do fator padrão 1/n_folds. Isso compensa a subestimação da
    variância causada pela sobreposição dos conjuntos de treino entre
    folds (o teste t/Friedman padrão assume folds independentes, o que
    não é verdade sob k-fold CV: o mesmo dado de treino é reamostrado em
    múltiplos folds).

    Parâmetros:
    
    scores_a, scores_b : sequências pareadas (mesmo fold i em scores_a[i]
        e scores_b[i]) de igual comprimento n_folds = n_splits * n_repeats.
    n_splits, n_repeats : parâmetros do RepeatedStratifiedKFold usado para
        gerar os folds (ex.: k=3, r=10 ----> 30 folds).
    n_train, n_test : tamanhos médios das partições de treino/teste em
        CADA fold individual (não o total do dataset). Para um k-fold
        estratificado padrão sobre N amostras, n_test approx N/n_splits e
        n_train approx N - n_test.

    Retorna:

    NadeauBengioResult
    """
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(
            f"scores_a e scores_b devem ter o mesmo formato (pareados por "
            f"fold); recebido {a.shape} vs {b.shape}."
        )
    n_folds_data = a.shape[0]
    n_folds_expected = n_splits * n_repeats
    if n_folds_data != n_folds_expected:
        raise ValueError(
            f"Número de folds nos dados ({n_folds_data}) não bate com "
            f"n_splits*n_repeats ({n_splits}*{n_repeats}="
            f"{n_folds_expected}). Verifique se scores_a/scores_b "
            f"cobrem exatamente os folds da CV configurada."
        )
    if n_train <= 0 or n_test <= 0:
        raise ValueError("n_train e n_test devem ser positivos.")

    diffs = a - b
    mean_diff = float(np.mean(diffs))
    # ddof=1 ----> variância amostral não-viesada, consistente com a
    # formulação original de Nadeau-Bengio.
    var_diff = float(np.var(diffs, ddof=1))

    correction = 1.0 / (n_splits * n_repeats) + (n_test / n_train)

    if var_diff == 0.0:
        # Diferença constante em todos os folds: t ---> +inf/-inf/0 conforme
        # o sinal de mean_diff. Tratado explicitamente para evitar 0/0.
        t_stat = 0.0 if mean_diff == 0.0 else math.copysign(math.inf, mean_diff)
        p_value = 1.0 if mean_diff == 0.0 else 0.0
    else:
        denom = math.sqrt(correction * var_diff)
        t_stat = mean_diff / denom
        dof = n_folds_data - 1
        p_value = float(2.0 * (1.0 - stats.t.cdf(abs(t_stat), dof)))

    return NadeauBengioResult(
        mean_diff=mean_diff,
        t_stat=float(t_stat),
        p_value=float(p_value),
        dof=n_folds_data - 1,
        correction_factor=float(correction),
        n_folds=n_folds_data,
        n_train=int(n_train),
        n_test=int(n_test),
    )


#====
#CORREÇÃO DE HOLM-BONFERRONI
#==


@dataclass
class HolmResult:
    """Resultado da correção de Holm-Bonferroni para múltiplas comparações."""

    labels: List[str]
    p_raw: List[float]
    p_adjusted: List[float]
    reject: List[bool]
    alpha: float
    order: List[int] = field(repr=False)  # índices originais, em ordem crescente de p_raw


def holm_bonferroni(
    p_values: Sequence[float],
    labels: Optional[Sequence[str]] = None,
    alpha: float = 0.05,
) -> HolmResult:
    """
    Correção sequencial (step-down) de Holm (1979) para m comparações
    múltiplas. Menos conservadora que Bonferroni simples, mas ainda
    controla o erro familywise (FWER) de forma exata sob dependência
    arbitrária entre os testes. Adequada aqui porque os 6 testes
    pareados SÃO dependentes entre si (compartilham os
    mesmos folds/modelos).

    Procedimento:
      1. Ordenar os m p-valores em ordem crescente: p_(1) <= ... <= p_(m).
      2. Para i = 1, ..., m: comparar p_(i) com alpha / (m - i + 1).
      3. Rejeitar H_(1), ..., H_(k) até o primeiro i em que
         p_(i) > alpha/(m-i+1); todas as hipóteses seguintes NÃO são
         rejeitadas (mesmo que seu p bruto seja < alpha).
      4. p-valor ajustado (monótono): p_adj_(i) = max_{j<=i} [(m-j+1) p_(j)],
         truncado em 1.0.

    Parâmetros
    ----------
    p_values : p-valores brutos, em qualquer ordem.
    labels : rótulos opcionais (ex.: "TVAE vs CTGAN") na MESMA ordem de
        p_values, só para facilitar leitura do resultado.
    alpha : nível de significância familywise nominal (default 0.05).

    Retorna:
    HolmResult, com p_raw/p_adjusted/reject na ORDEM ORIGINAL de entrada
    (não na ordem ordenada), para facilitar remontar tabelas.
    """
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        raise ValueError("p_values não pode ser vazio.")
    if labels is None:
        labels = [f"test_{i}" for i in range(m)]
    if len(labels) != m:
        raise ValueError("labels deve ter o mesmo comprimento de p_values.")

    order = np.argsort(p, kind="stable")  # índices que ordenam p crescente
    p_sorted = p[order]

    # Passo 3: primeira falha na sequência crescente define o corte.
    reject_sorted = np.zeros(m, dtype=bool)
    thresholds = alpha / (m - np.arange(m))  # alpha/(m-i+1), i=1..m (0-indexado)
    still_rejecting = True
    for i in range(m):
        if still_rejecting and p_sorted[i] <= thresholds[i]:
            reject_sorted[i] = True
        else:
            still_rejecting = False  # todas as seguintes também não rejeitam
            reject_sorted[i] = False

    # Passo 4: p-valores ajustados, monotonicamente não-decrescentes.
    raw_adj = (m - np.arange(m)) * p_sorted
    p_adj_sorted = np.maximum.accumulate(raw_adj)
    p_adj_sorted = np.clip(p_adj_sorted, 0.0, 1.0)

    # Remonta na ordem original de entrada.
    p_adjusted = np.empty(m, dtype=float)
    reject = np.empty(m, dtype=bool)
    p_adjusted[order] = p_adj_sorted
    reject[order] = reject_sorted

    return HolmResult(
        labels=list(labels),
        p_raw=list(p.tolist()),
        p_adjusted=list(p_adjusted.tolist()),
        reject=list(reject.tolist()),
        alpha=alpha,
        order=list(order.tolist()),
    )


def pairwise_nadeau_bengio_holm(
    scores_by_model: dict,
    n_splits: int,
    n_repeats: int,
    n_train: int,
    n_test: int,
    alpha: float = 0.05,
) -> List[dict]:
    """
    Executa o teste t corrigido de Nadeau-Bengio para TODOS os pares de
    modelos em `scores_by_model` (dict {nome_modelo: array pareado por
    fold}) e aplica a correção de Holm-Bonferroni sobre o conjunto de
    p-valores resultante. Implementa o "Passo 1-3".

    Parâmetros:

    scores_by_model : dict[str, array-like], todos os arrays com o MESMO
        comprimento (n_splits*n_repeats) e alinhados pelo mesmo run_id.
    n_splits, n_repeats, n_train, n_test, alpha : ver
        `nadeau_bengio_corrected_ttest`/`holm_bonferroni`.

    Retorna:

    list[dict], uma entrada por par de modelos, com:
        model_a, model_b, mean_diff, t_stat, p_raw, p_holm, reject_holm,
        n_folds, correction_factor.
    """
    models = list(scores_by_model.keys())
    if len(models) < 2:
        raise ValueError("São necessários pelo menos 2 modelos para comparação pareada.")

    pair_results = []
    pair_labels = []
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            m_a, m_b = models[i], models[j]
            nb = nadeau_bengio_corrected_ttest(
                scores_by_model[m_a], scores_by_model[m_b],
                n_splits=n_splits, n_repeats=n_repeats,
                n_train=n_train, n_test=n_test,
            )
            pair_results.append(nb)
            pair_labels.append(f"{m_a} vs {m_b}")

    holm = holm_bonferroni(
        [r.p_value for r in pair_results], labels=pair_labels, alpha=alpha,
    )

    out = []
    for label, nb, p_adj, rej in zip(pair_labels, pair_results,
                                      holm.p_adjusted, holm.reject):
        m_a, m_b = label.split(" vs ")
        out.append({
            "model_a": m_a, "model_b": m_b,
            "mean_diff": nb.mean_diff, "t_stat": nb.t_stat,
            "p_raw": nb.p_value, "p_holm": p_adj, "reject_holm": rej,
            "n_folds": nb.n_folds, "dof": nb.dof,
            "correction_factor": nb.correction_factor,
        })
    return out


#===
#INTERVALO DE CONFIANÇA BOOTSTRAP (PERCENTIL)
#===


@dataclass
class BootstrapResult:
    point_estimate: float
    ci_low: float
    ci_high: float
    ci_level: float
    n_boot: int


def bootstrap_ci(
    data: Sequence[float],
    statistic=np.mean,
    n_boot: int = 10_000,
    ci: float = 0.95,
    random_state: Optional[int] = 42,
) -> BootstrapResult:
    """
    Intervalo de confiança bootstrap não-paramétrico (percentil) para uma
    estatística arbitrária (default: média) calculada sobre `data`.

    Reamostragem com reposição, n_boot réplicas. Método simples e
    adequado ao tamanho de amostra deste estudo (N_fold pequeno); para
    amostras muito pequenas (<15) o intervalo percentil pode ser
    ligeiramente anticonservador. Reportar isso como limitação se
    aplicado a validações internas com N_val approx 16-22 (Seção 5.4).
    """
    x = np.asarray(data, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 2:
        raise ValueError("bootstrap_ci requer pelo menos 2 observações válidas.")

    rng = np.random.default_rng(random_state)
    boot_stats = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        sample = rng.choice(x, size=n, replace=True)
        boot_stats[b] = statistic(sample)

    alpha = 1.0 - ci
    lo, hi = np.percentile(boot_stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])

    return BootstrapResult(
        point_estimate=float(statistic(x)),
        ci_low=float(lo), ci_high=float(hi),
        ci_level=ci, n_boot=n_boot,
    )


#===
#TOST:TESTE DE EQUIVALÊNCIA (TWO ONE-SIDED TESTS)
#==


@dataclass
class TOSTResult:
    mean_diff: float
    low_bound: float
    high_bound: float
    t_lower: float
    p_lower: float
    t_upper: float
    p_upper: float
    p_tost: float
    dof: int
    equivalent: bool
    alpha: float


def tost_paired_equivalence(
    diffs: Sequence[float],
    low_bound: float,
    high_bound: float,
    alpha: float = 0.05,
    corrected_variance_factor: Optional[float] = None,
) -> TOSTResult:
    """
    TOST(Two One-Sided Tests, Schuermann 1987) para diferenças pareadas,
    testando a hipótese de EQUIVALÊNCIA PRÁTICA H1: low_bound < mean_diff
    < high_bound, contra H0: mean_diff <= low_bound OU mean_diff >=
    high_bound.

    Ausência de significância em um teste de diferença (ex.: Wilcoxon,
    Seção 5.3) NÃO é evidência de equivalência, apenas ausência de
    evidência de diferença. O TOST resolve isso testando diretamente se a
    diferença está contida numa margem de equivalência pré-especificada
    [low_bound, high_bound], escolhida a priori com base no menor efeito
    considerado praticamente relevante (não deve ser ajustada a posteriori
    para "fazer o teste passar", isso invalidaria a inferência).

    Parâmetros:

    diffs : diferenças pareadas (ex.: PCS_nll[i] & PCS_mmd2[i] por fold).
    low_bound, high_bound : margem de equivalência (mesma unidade de
        `diffs`), tipicamente simétrica (-delta, + delta), definida a
        priori.
    alpha : nível de significância de CADA teste unilateral (o TOST
        combinado com dois testes a alpha=0.05 corresponde a um teste de
        equivalência com erro tipo I global de 0.05, sem necessidade de
        correção adicional, este é o procedimento padrão, Lakens 2017).
    corrected_variance_factor : se fornecido, multiplica a variância
        amostral pelo fator de correção de Nadeau-Bengio (ver
        `nadeau_bengio_corrected_ttest`) antes de calcular o erro-padrão,
        para manter consistência com o restante da análise sob CV
        repetida. Se None, usa o erro-padrão pareado padrão (var/n).

    Retorna:
    
    TOSTResult. `equivalent=True` se AMBOS os testes unilaterais
    rejeitarem H0 (isto é, p_lower < alpha E p_upper < alpha), o que
    implica mean_diff dentro de (low_bound, high_bound) com confiança
    (1-2*alpha) combinada (equivalente a alpha global via a dualidade
    IC-TOST).
    """
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    if n < 2:
        raise ValueError("tost_paired_equivalence requer pelo menos 2 folds.")
    if low_bound >= high_bound:
        raise ValueError("low_bound deve ser estritamente menor que high_bound.")

    mean_diff = float(np.mean(d))
    var_diff = float(np.var(d, ddof=1))

    if corrected_variance_factor is not None:
        se = math.sqrt(corrected_variance_factor * var_diff)
        dof = n - 1  #aproximação: mesma dof do NB t-test pareado
    else:
        se = math.sqrt(var_diff / n)
        dof = n - 1

    if se == 0.0:
        # Diferença constante entre folds: equivalência é trivialmente
        # determinada pela posição de mean_diff em relação à margem.
        equivalent = low_bound < mean_diff < high_bound
        return TOSTResult(
            mean_diff=mean_diff, low_bound=low_bound, high_bound=high_bound,
            t_lower=math.inf if equivalent else -math.inf, p_lower=0.0 if equivalent else 1.0,
            t_upper=math.inf if equivalent else -math.inf, p_upper=0.0 if equivalent else 1.0,
            p_tost=0.0 if equivalent else 1.0, dof=dof,
            equivalent=equivalent, alpha=alpha,
        )

    # Teste unilateral 1:H0: mean_diff <= low_bound  vs  H1: mean_diff > low_bound
    t_lower = (mean_diff - low_bound) / se
    p_lower = float(1.0 - stats.t.cdf(t_lower, dof))

    # Teste unilateral 2: H0: mean_diff >= high_bound  vs  H1: mean_diff < high_bound
    t_upper = (mean_diff - high_bound) / se
    p_upper = float(stats.t.cdf(t_upper, dof))

    p_tost = max(p_lower, p_upper)  # o TOST é conservador: reporta o maior dos dois p
    equivalent = bool((p_lower < alpha) and (p_upper < alpha))

    return TOSTResult(
        mean_diff=mean_diff, low_bound=low_bound, high_bound=high_bound,
        t_lower=float(t_lower), p_lower=p_lower,
        t_upper=float(t_upper), p_upper=p_upper,
        p_tost=p_tost, dof=dof, equivalent=equivalent, alpha=alpha,
    )
    
    
    
# Finished.
