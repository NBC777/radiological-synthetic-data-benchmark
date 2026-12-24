from __future__ import annotations

import argparse
import paths_cfg
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

import train_group_A as T
import stats_utils as S

MODELS = ["CTGAN", "TVAE", "WGAN-GP", "RealNVP"]
FILE_KEY = {"CTGAN": "ctgan", "TVAE": "tvae", "WGAN-GP": "wgan_gp", "RealNVP": "realnvp"}

# (coluna, rotulo, principal?, "maior_melhor"?)
METRICS = [
    ("mmd2_common", "MMD^2 (common bandwidth)", True, False),
    ("tstr_gbr", "TSTR R2 (GBR)", True, True),
    ("dcr_ratio", "DCR ratio (memorization_ratio)", True, None),   # sem direcao "melhor" unica
    ("ks_mean", "Mean KS", False, False),
    ("w1_mean", "Mean W1 (physical units)", False, False),
    ("r2_corr", "R2(Corr)", False, True),
    ("frob_corr", "Frobenius(Corr)", False, False),
    ("tstr_ols", "TSTR R2 (OLS)", False, True),
    ("tstr_xgb", "TSTR R2 (XGBoost)", False, True),
    ("trts_ols", "TRTS R2 (OLS)", False, True),
    ("trts_gbr", "TRTS R2 (GBR)", False, True),
    ("trts_xgb", "TRTS R2 (XGBoost)", False, True),
    ("disc_auc", "Discriminator AUC", False, None),
    ("near_dup", "Near-duplicate rate", False, None),
    ("dcr_train_median", "Median DCR to train", False, None),
    ("PCS", "PCS (sanity check)", False, True),
]


def load_summary(d: Path) -> pd.DataFrame:
    raw = json.load(open(d / "all_runs_summary.json", encoding="utf-8"))
    rows = []
    for model, lst in raw.items():
        for r in lst:
            tb = r.get("tstr_by_regressor", {}) or {}
            g = lambda reg, k: (tb.get(reg, {}) or {}).get(k, np.nan)
            rows.append({
                "model": model, "run_id": int(r["run_id"]),
                "ks_mean": r.get("ks_mean"), "w1_mean": r.get("w1_mean"),
                "r2_corr": r.get("r2_corr"), "frob_corr": r.get("frob_corr"),
                "tstr_ols": g("ols", "tstr_r2"), "tstr_gbr": g("gbr", "tstr_r2"),
                "tstr_xgb": g("xgboost", "tstr_r2"),
                "trts_ols": g("ols", "trts_r2"), "trts_gbr": g("gbr", "trts_r2"),
                "trts_xgb": g("xgboost", "trts_r2"),
                "disc_auc": r.get("discriminator_auc"), "PCS": r.get("PCS"),
                "mmd_stored": r.get("mmd"),
            })
    return pd.DataFrame(rows)


def load_mem(d: Path) -> pd.DataFrame:
    p = d / "memorization" / "memorization_per_fold.csv"
    if not p.exists():
        print(f"[aviso] {p} nao existe; rode evaluate_memorization.py nessa pasta.", file=sys.stderr)
        return pd.DataFrame(columns=["model", "run_id", "dcr_ratio", "near_dup", "dcr_train_median"])
    m = pd.read_csv(p)
    return m.rename(columns={"memorization_ratio": "dcr_ratio", "near_duplicate_rate": "near_dup"})[
        ["model","run_id", "dcr_ratio", "near_dup", "dcr_train_median"]]


def mmd2_fixed_sigma(X: np.ndarray, Y: np.ndarray, sigma: float) -> float:
    """MMD^2 (U-estatistica nao viesada, nucleo RBF) com sigma FIXO; sem truncar em 0."""
    g = 1.0 / (2.0 * sigma ** 2)
    n, m = len(X), len(Y)
    Kxx = np.exp(-cdist(X, X,"sqeuclidean") * g); np.fill_diagonal(Kxx, 0.0)
    Kyy = np.exp(-cdist(Y, Y,"sqeuclidean") * g); np.fill_diagonal(Kyy, 0.0)
    Kxy = np.exp(-cdist(X, Y,"sqeuclidean") * g)
    return float(Kxx.sum() / max(n * (n - 1), 1) + Kyy.sum() / max(m * (m - 1), 1) - 2 * Kxy.mean())


def common_sigma(X_real: np.ndarray) -> float:
    d2 = cdist(X_real, X_real, "sqeuclidean"); np.fill_diagonal(d2, np.nan)
    return float(np.sqrt(max(np.nanmedian(d2), 1e-6) / 2.0))


def compute_common_mmd(dir_a: Path, dir_b: Path, cfg: dict, df_full: pd.DataFrame):
    splits = T.generate_data_splits(df_full, cfg)
    rows, n_train, n_test = [], [], []
    for run_id, _seed, df_train, df_test in splits:
        n_train.append(len(df_train)); n_test.append(len(df_test))
        Xr = T.drop_material(df_test)[T.CONTINUOUS_COLS].values.astype(float)
        sig = common_sigma(Xr)
        for tag, d in (("9", dir_a), ("3", dir_b)):
            rd = d / f"run_{run_id + 1:02d}"
            for model in MODELS:
                f = rd / f"sintetico_{FILE_KEY[model]}.csv"
                if not f.exists():
                    continue
                Xs = pd.read_csv(f)[T.CONTINUOUS_COLS].values.astype(float)
                nm = min(300, len(Xr), len(Xs))
                rows.append({"design": tag, "model": model, "run_id": run_id + 1,
                             "mmd2_common": mmd2_fixed_sigma(Xr[:nm], Xs[:nm], sig), "sigma_common": sig})
    return pd.DataFrame(rows), int(round(np.mean(n_train))), int(round(np.mean(n_test)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir9", type=Path, default=None, help="Padrão: <root_dir>/<subdirs.main> de --config.")
    ap.add_argument("--dir3", type=Path, default=None, help="Padrão: <root_dir>/<subdirs.main_3var> de --config.")
    ap.add_argument("--config", type=Path, default=Path("config_main.yaml"))
    ap.add_argument("--data", type=Path, default=None, help="Padrão: data.local.path do --config.")
    ap.add_argument("--out_dir", type=Path, default=None, help="Padrão: <root_dir>/<subdirs.comparison_3var>.")
    ap.add_argument("--n_boot", type=int, default=10000)
    a = ap.parse_args()
    if a.data is None:
        import yaml as _y
        a.data = Path(_y.safe_load(open(a.config, encoding="utf-8"))["data"]["local"]["path"])
    P = paths_cfg.load_paths(a.config)
    a.dir9 = a.dir9 or P["main"]; a.dir3 = a.dir3 or P["main_3var"]
    a.out_dir = a.out_dir or P["comparison_3var"]
    a.out_dir.mkdir(parents=True, exist_ok=True)

    cfg = T.load_config(a.config, T.log)
    df_full = pd.read_csv(a.data)
    k = int(cfg["experiment"]["cv"]["n_splits"]); r = int(cfg["experiment"]["cv"]["n_repeats"])

    s9, s3 = load_summary(a.dir9), load_summary(a.dir3)
    m9, m3 = load_mem(a.dir9), load_mem(a.dir3)
    mm, n_train, n_test = compute_common_mmd(a.dir9, a.dir3, cfg, df_full)

    def assemble(s, m, tag):
        x = s.merge(m, on=["model", "run_id"], how="left")
        x = x.merge(mm[mm.design == tag][["model", "run_id", "mmd2_common"]], on=["model", "run_id"], how="left")
        x["design"] = tag
        return x
    long = pd.concat([assemble(s9, m9, "9"), assemble(s3, m3, "3")], ignore_index=True)
    long.to_csv(a.out_dir / "per_fold_both_designs.csv", index=False)

    # sanity check: PCS do braco de 3 variaveis
    pcs3 = long[(long.design == "3")]["PCS"].astype(float)
    print(f"[sanity] PCS (3 variaveis): min={pcs3.min():.10f} max={pcs3.max():.10f} (esperado 1)")
    if (1 - pcs3.min()) > 1e-6:
        print("[ALERTA] PCS do braco de 3 variaveis difere de 1; verifique antes de interpretar.", file=sys.stderr)

    rows, desc = [], []
    for col, label, primary, _hb in METRICS:
        pvals, tmp = [], []
        for model in MODELS:
            a9 = long[(long.design == "9") & (long.model == model)].set_index("run_id")[col].astype(float)
            a3 = long[(long.design == "3") & (long.model == model)].set_index("run_id")[col].astype(float)
            both = pd.concat([a3.rename("d3"), a9.rename("d9")], axis=1).dropna()
            desc.append({"metric": col, "model": model, "design": "9 vars", "mean": a9.mean(), "sd": a9.std(), "n": a9.notna().sum()})
            desc.append({"metric": col, "model": model, "design": "3 vars", "mean": a3.mean(), "sd": a3.std(), "n": a3.notna().sum()})
            if len(both) < 3 or np.allclose(both.d3.values, both.d9.values):
                tmp.append(dict(metric=col, model=model, n_folds=len(both), mean_diff=float((both.d3 - both.d9).mean()) if len(both) else np.nan,
                                ci_low=np.nan, ci_high=np.nan, t=np.nan, p_nb=np.nan)); pvals.append(np.nan); continue
            diff = (both.d3 - both.d9).values
            try:
                nb = S.nadeau_bengio_corrected_ttest(both.d3.values, both.d9.values, n_splits=k, n_repeats=r, n_train=n_train, n_test=n_test)
                t, p = nb.t_stat, nb.p_value
            except Exception as e:  # variancia nula etc.
                t, p = np.nan, np.nan
            ci = S.bootstrap_ci(diff, n_boot=a.n_boot)
            tmp.append(dict(metric=col, model=model, n_folds=len(both), mean_diff=float(diff.mean()),
                            ci_low=ci.ci_low, ci_high=ci.ci_high, t=t, p_nb=p)); pvals.append(p)
        ok = [i for i, p in enumerate(pvals) if p == p]
        padj = [np.nan] * len(pvals); rej = [False] * len(pvals)
        if ok:
            h = S.holm_bonferroni([pvals[i] for i in ok])
            for j, i in enumerate(ok):
                padj[i], rej[i] = h.p_adjusted[j], h.reject[j]
        for i, d in enumerate(tmp):
            d.update(label=label, primary=primary, p_holm=padj[i], reject_holm=rej[i]); rows.append(d)

    res = pd.DataFrame(rows)[["metric", "label", "primary", "model", "n_folds", "mean_diff", "ci_low", "ci_high", "t", "p_nb", "p_holm", "reject_holm"]]
    res.to_csv(a.out_dir / "paired_differences_3var_minus_9var.csv", index=False)
    pd.DataFrame(desc).to_csv(a.out_dir / "descriptive_means_by_design.csv", index=False)
    print(f"\nFolds: n_splits={k}, n_repeats={r}, n_train~{n_train}, n_test~{n_test}  (diferenca = 3 variaveis - 9 variaveis)")
    print("\n=== METRICAS PRINCIPAIS ===")
    print(res[res.primary].drop(columns=["label", "primary"]).round(4).to_string(index=False))
    print(f"\nTudo salvo em {a.out_dir.resolve()}")


if __name__ == "__main__":
    main()
