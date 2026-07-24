"""
compute_dependence_diagnostics.py
═══════════════════════════════════════════════════════════════════════════
Computa Distance Correlation (Székely et al., 2007) e HSIC (Gretton et al.,
2005) — os diagnósticos de dependência não-linear formalizados na Seção
"Extended Multivariate Dependence Diagnostics" do artigo — comparando pares
de variáveis reais vs. sintéticas, por fold e por modelo.

POR QUE ESTE SCRIPT É NECESSÁRIO (e não só um passo do plots_results.py):
O pipeline principal (train_group_A_corrected.py) salva o CSV sintético de
cada fold (`sintetico_<modelo>.csv`), mas NÃO salva o conjunto de teste real
daquele fold como arquivo separado. Este script regenera os folds de forma
determinística (mesmo config.yaml -> mesmo RepeatedStratifiedKFold ->
mesmos folds) para recuperar o real de cada fold e comparar contra os
sintéticos já salvos.

USO
---
cd ~/NancyB_linux/testes_gan/radiological-synthetic-data-benchmark

python script_group_uncond/compute_dependence_diagnostics.py \
    --config script_group_uncond/config.yaml \
    --results_dir outputs_grupo_A_2 \
    --realnvp_alt_dir outputs_grupo_A_2_realnvp_mmd2 \
    --out_dir figuras_resultados_compute_dependence


Requer que train_group_A.py esteja no mesmo diretório (importado
como módulo, sem reprocessamento nenhum de treino).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

sys.path.insert(0, str(Path(__file__).resolve().parent))
_IMPORT_ERRORS = []
_pipeline_module = None
for _modname in ("train_group_A_corrected", "train_group_A"):
    try:
        _pipeline_module = __import__(_modname)
        break
    except ImportError as _exc:
        _IMPORT_ERRORS.append(f"  - {_modname}.py: {_exc}")

if _pipeline_module is None:
    print(
        "[ERRO] Não foi possível importar o script do pipeline (tentei "
        "'train_group_A_corrected.py' e 'train_group_A.py'):\n"
        + "\n".join(_IMPORT_ERRORS) +
        "\nEste script precisa estar na MESMA PASTA que o pipeline principal. "
        "Se o seu arquivo do pipeline tiver outro nome, ajuste a lista de "
        "nomes tentados no topo deste script (variável do loop acima).",
        file=sys.stderr,
    )
    sys.exit(1)

CONTINUOUS_COLS = _pipeline_module.CONTINUOUS_COLS
drop_material = _pipeline_module.drop_material
generate_data_splits = _pipeline_module.generate_data_splits
load_config = _pipeline_module.load_config
load_data = _pipeline_module.load_data
resolve_data_path = _pipeline_module.resolve_data_path
print(f"[Import OK] Pipeline carregado de: {_pipeline_module.__name__}.py")

# Pares de variáveis examinados — mesmos usados nos diagnósticos de
# correlação do artigo (Fig. corr_diff / Seção "Extended Multivariate
# Dependence Diagnostics").
VARIABLE_PAIRS: List[Tuple[str, str]] = [
    ("226Ra", "232Th"), ("IG", "Raeq"), ("40K", "Keq"),
]

MODEL_FILE_MAP = {
    "CTGAN": "sintetico_ctgan.csv", "TVAE": "sintetico_tvae.csv",
    "WGAN-GP": "sintetico_wgan_gp.csv", "RealNVP": "sintetico_realnvp.csv",
}


# ════════════════════════════════════════════════════════════════════════════
# DISTANCE CORRELATION E HSIC
# ════════════════════════════════════════════════════════════════════════════

def distance_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """
    dCor(X,Y) — Székely, Rizzo & Bakirov (2007). Retorna 0 se a variância
    de distância de X ou Y for numericamente nula (evita divisão por zero
    em amostras degeneradas).
    """
    x = np.asarray(x, dtype=float).reshape(-1, 1)
    y = np.asarray(y, dtype=float).reshape(-1, 1)
    a = squareform(pdist(x, "euclidean"))
    b = squareform(pdist(y, "euclidean"))
    A = a - a.mean(axis=0, keepdims=True) - a.mean(axis=1, keepdims=True) + a.mean()
    B = b - b.mean(axis=0, keepdims=True) - b.mean(axis=1, keepdims=True) + b.mean()
    dcov2 = float((A * B).mean())
    dvar_x = float((A * A).mean())
    dvar_y = float((B * B).mean())
    denom = np.sqrt(max(dvar_x, 0.0) * max(dvar_y, 0.0))
    if denom < 1e-12 or dcov2 <= 0:
        return 0.0
    return float(np.sqrt(dcov2 / denom))


def hsic(x: np.ndarray, y: np.ndarray) -> float:
    """
    HSIC(X,Y) — Gretton et al. (2005), kernel RBF com heurística da
    mediana (mesma convenção usada em mmd_rbf() do pipeline principal,
    para consistência metodológica).
    """
    x = np.asarray(x, dtype=float).reshape(-1, 1)
    y = np.asarray(y, dtype=float).reshape(-1, 1)
    n = len(x)

    def _rbf_gram(v: np.ndarray) -> np.ndarray:
        d2 = squareform(pdist(v, "sqeuclidean"))
        nonzero = d2[d2 > 0]
        med = float(np.median(nonzero)) if nonzero.size else 1.0
        gamma = 1.0 / (2.0 * med) if med > 0 else 1.0
        return np.exp(-gamma * d2)

    K, L = _rbf_gram(x), _rbf_gram(y)
    H = np.eye(n) - np.ones((n, n)) / n
    return float(np.trace(K @ H @ L @ H) / ((n - 1) ** 2))


# ════════════════════════════════════════════════════════════════════════════
# ORQUESTRAÇÃO
# ════════════════════════════════════════════════════════════════════════════

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    p.add_argument("--results_dir", type=Path, required=True,
                   help="Pasta com run_XX/sintetico_<modelo>.csv (CTGAN/TVAE/WGAN-GP)")
    p.add_argument("--realnvp_alt_dir", type=Path, default=None,
                   help="Pasta alternativa com o RealNVP (ex.: rerun mmd2)")
    p.add_argument("--out_dir", type=Path, default=Path("figuras_resultados"))
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config(args.config)
    data_path = resolve_data_path(cfg)
    df_full = load_data(data_path)
    splits = generate_data_splits(df_full, cfg)
    print(f"[1/3] {len(splits)} folds regenerados deterministicamente a partir de {args.config}")

    model_sources = {
        "CTGAN": args.results_dir, "TVAE": args.results_dir, "WGAN-GP": args.results_dir,
        "RealNVP": args.realnvp_alt_dir if args.realnvp_alt_dir else args.results_dir,
    }

    rows = []
    print("[2/3] Calculando dCor/HSIC por fold, modelo e par de variáveis...")
    for run_id, run_seed, df_train, df_test in splits:
        df_test_num = drop_material(df_test)
        for model, source_dir in model_sources.items():
            run_dir = source_dir / f"run_{run_id + 1:02d}"
            syn_path = run_dir / MODEL_FILE_MAP[model]
            if not syn_path.exists():
                continue
            df_syn = pd.read_csv(syn_path)

            for (vx, vy) in VARIABLE_PAIRS:
                if vx not in df_test_num.columns or vy not in df_test_num.columns:
                    continue
                if vx not in df_syn.columns or vy not in df_syn.columns:
                    continue
                dcor_real = distance_correlation(df_test_num[vx].values, df_test_num[vy].values)
                dcor_syn = distance_correlation(df_syn[vx].values, df_syn[vy].values)
                hsic_real = hsic(df_test_num[vx].values, df_test_num[vy].values)
                hsic_syn = hsic(df_syn[vx].values, df_syn[vy].values)
                rows.append({
                    "run_id": run_id + 1, "model": model, "pair": f"{vx}-{vy}",
                    "dCor_real": dcor_real, "dCor_syn": dcor_syn,
                    "delta_dCor": abs(dcor_real - dcor_syn),
                    "HSIC_real": hsic_real, "HSIC_syn": hsic_syn,
                    "delta_HSIC": abs(hsic_real - hsic_syn),
                })

    df_results = pd.DataFrame(rows)
    raw_path = args.out_dir / "dependence_diagnostics_raw.csv"
    df_results.to_csv(raw_path, index=False)
    print(f"      Resultados brutos salvos: {raw_path}")

    print("[3/3] Agregando por modelo e par...")
    summary = (df_results.groupby(["model", "pair"])
               .agg(delta_dCor_mean=("delta_dCor", "mean"), delta_dCor_std=("delta_dCor", "std"),
                    delta_HSIC_mean=("delta_HSIC", "mean"), delta_HSIC_std=("delta_HSIC", "std"),
                    n_folds=("delta_dCor", "count"))
               .reset_index())
    summary_path = args.out_dir / "tabela4_dependencia_nao_linear.csv"
    summary.to_csv(summary_path, index=False)
    print(f"      Tabela-resumo salva: {summary_path}")

    tex_path = args.out_dir / "tabela4_dependencia_nao_linear.tex"
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(summary.round(4).to_latex(
            index=False, escape=False,
            caption="Distance correlation e HSIC: diferença absoluta média "
                    "(real vs.\\ sint\\'etico) por par de vari\\'aveis e modelo, "
                    "agregada sobre os folds dispon\\'iveis.",
            label="tab:dependencia_nao_linear"))
    print(f"      Tabela LaTeX salva: {tex_path}")

    fig_path = plot_dependence_bars(summary, args.out_dir)
    print(f"      Figura salva: {fig_path}")

    print(f"\nConcluído. {len(df_results)} linhas brutas, "
          f"{len(summary)} combinações modelo×par agregadas.")


def plot_dependence_bars(summary: pd.DataFrame, out_dir: Path) -> Path:
    """
    Barras agrupadas de Delta-dCor e Delta-HSIC médios por par de
    variáveis e modelo — mesmo estilo visual de fig3_nPCE_por_indice.png
    (plots_results.py), para leitura rápida de qual modelo preserva
    melhor a dependência não-linear em cada par.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model_colors = {
        "CTGAN": "#2176ae", "TVAE": "#e05c5c",
        "WGAN-GP": "#3a9e6a", "RealNVP": "#e07c2a",
    }
    models = [m for m in model_colors if m in summary["model"].unique()]
    models += sorted(m for m in summary["model"].unique() if m not in model_colors)
    pairs = list(summary["pair"].unique())

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (metric_col, err_col, title) in zip(
            axes,
            [("delta_dCor_mean", "delta_dCor_std", r"$\Delta\,\mathrm{dCor}$ (real vs. synthetic)"),
             ("delta_HSIC_mean", "delta_HSIC_std", r"$\Delta\,\mathrm{HSIC}$ (real vs. synthetic)")],
    ):
        x = np.arange(len(pairs))
        w = 0.8 / max(len(models), 1)
        for i, m in enumerate(models):
            sub = summary[summary["model"] == m].set_index("pair").reindex(pairs)
            vals = sub[metric_col].values
            errs = sub[err_col].values
            offset = (i - len(models) / 2 + 0.5) * w
            ax.bar(x + offset, vals, w, yerr=errs, capsize=2, label=m,
                   color=model_colors.get(m, "#8b5cf6"), alpha=0.82,
                   edgecolor="white", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(pairs, rotation=15)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", lw=0.3, alpha=0.4)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=8)
    axes[0].set_ylabel("Mean absolute difference (lower = better)")
    #fig.suptitle("Preservação de dependência não-linear: real vs. sintético", fontsize=11)
    fig.tight_layout()

    path = out_dir / "fig8_dependencia_nao_linear.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


if __name__ == "__main__":
    main()




