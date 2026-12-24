# script_uncond — unconditional generators (Article 1A)

Code to reproduce the benchmark of four **unconditional** tabular generators (CTGAN, TVAE, WGAN-GP, RealNVP) on 109 gamma-spectrometric samples of Brazilian building materials, using a physics-informed evaluation of the algebraic relations between the three primary activities (²²⁶Ra, ²³²Th, ⁴⁰K) and six derived quantities (Ra_eq, Th_eq, K_eq, I_G, I_A, I_B).

> **Associated article (submitted, under revision).**
> Baygorrea Cusihuallpa, N.; Mendes da Silva, J. V.; Gomes, O. F. M.; Xavier da Silva, A.
> *Physics-Informed Evaluation of Deep Generative Models for Synthetic Gamma-Spectrometry Under Severe Data Scarcity.*
> Submitted to *Applied Radiation and Isotopes* (manuscript ARI-D-26-01834), 2026. Not yet published; update this entry (journal, volume, DOI) when it is accepted.
>
> **Dataset.** Barbosa, L.; Baygorrea, N. *Radionuclide Dataset for Building Materials.* Zenodo, 2026. https://doi.org/10.5281/zenodo.21348303
> **Code.** https://github.com/NBC777/radiological-synthetic-data-benchmark

```bibtex
@unpublished{baygorrea2026physics,
  author = {Baygorrea Cusihuallpa, Nancy and Mendes da Silva, Jo{\~a}o Vitor and Gomes, Ot{\'a}vio da Fonseca Martins and Xavier da Silva, Ademir},
  title  = {Physics-Informed Evaluation of Deep Generative Models for Synthetic Gamma-Spectrometry Under Severe Data Scarcity},
  note   = {Submitted to Applied Radiation and Isotopes (manuscript ARI-D-26-01834)},
  year   = {2026}
}
```

---

## 1. Repository layout

```
<repo>/
├── data/                              # input table (not versioned here; see Section 2)
│   └── Tabela_clean_radionuclideus.csv
├── results_uncond/                    # ALL outputs of the article experiment (path set in the YAML)
│   ├── main_30folds/                  #   Run 1: 4 architectures, primary protocol (run_01 ... run_30)
│   │   ├── memorization/              #     DCR tables (figures go to figures/memorization/)
│   │   ├── memorization_baseline/     #     real-real reference
│   │   └── trtr_control/              #     TRTR control (real-real)
│   ├── sensitivity_c4_wgan_gp/        #   Run 2: WGAN-GP under the C4 normalization
│   ├── realnvp_nll_check/             #   Run 3: RealNVP with criterion = nll
│   ├── main_3var_30folds/             #   Run 4: three-variable comparator
│   ├── comparison_3var_vs_9var/       #   paired comparison of the two designs
│   ├── report/                        #   consolidated tables (.csv/.tex) + figures_manifest.txt
│   └── figures/                       #   ALL consolidated figures
│       ├── report/                    #     figures of generate_results.py
│       ├── memorization/<run name>/   #     proximity (DCR) figures
│       └── paper/                     #     Fig. critical-difference diagram and forest plot
└── script_uncond/                     # code (run everything from this folder)
    ├── config_main.yaml               # Run 1 (also holds the output map used by the post-hoc scripts)
    ├── config_c4sens.yaml             # Run 2
    ├── config_realnvp_nll.yaml        # Run 3
    ├── config_main3var.yaml           # Run 4
    ├── train_group_A.py               # training + evaluation (4 architectures, pure PyTorch)
    ├── train_group_A3.py              # three-variable comparator (imports train_group_A.py)
    ├── stats_utils.py                 # Nadeau-Bengio test, Holm, bootstrap, TOST
    ├── plots_results.py               # loaders, Friedman-Nemenyi, classic figures/tables
    ├── generate_results.py            # consolidated report
    ├── evaluate_memorization.py       # DCR / proximity diagnostic
    ├── evaluate_memorization_baseline.py   # real-real reference for DCR
    ├── evaluate_trtr_control.py       # TRTR control for the OLS vs GBR gap
    ├── compare_designs.py             # 3-variable minus 9-variable paired comparison
    ├── plot_cd_diagram_pcs.py         # critical-difference figure used in the paper
    ├── plot_forest_3var_vs_9var.py    # forest plot used in the paper
    ├── check_folds.py                 # checks that the table + config reproduce the folds
    ├── verify_outputs.py              # compares your PCS values with the article
    ├── paths_cfg.py, mpl_compat.py    # helpers (YAML output paths; matplotlib compatibility)
    ├── PROTOCOLO_EXECUCAO.md          # pre-run checklist (code/data hashes, fold identity)
    ├── extras/                        # code NOT used in the article experiment
    └── results_extra/                 # outputs of the extras (not part of the article)
```

**Where outputs go.** Every training and post-hoc script reads `output.root_dir` (`../results_uncond`), `output.subdirs.*` and `output.figures_dir` from `config_main.yaml`. To move the results, edit these keys only. Paths in the YAML are relative to `script_uncond/`, the folder from which all commands are run. Per-fold training diagnostics (`run_XX/*.png`, models, synthetic CSVs) stay inside each `run_XX/`; only the consolidated figures are collected in `results_uncond/figures/`.

## 2. Data

* Table: 109 samples (rows) and 11 columns: a sample identifier, the material class (7 classes) and the 9 modelled variables (²²⁶Ra, ²³²Th, ⁴⁰K and the six derived quantities Ra_eq, Th_eq, K_eq, I_G, I_A, I_B). File `Tabela_clean_radionuclideus.csv`, Zenodo record 10.5281/zenodo.21348303.
* Place it at `data/Tabela_clean_radionuclideus.csv`, or, alternatively, set `data.source: zenodo` and fill `data.zenodo.record_id` and `data.zenodo.filename` in the YAML (the file is then downloaded to `data/.cache`; `data.zenodo.sha256` optionally checks integrity). The default is `data.source: local`.
* Reference checksums of the table used in the article:
  `md5 = 811b523cf0ccca4d2c4f47b7de5a9c85`
  `sha256 = cab75452491dd67f8f71262ce5d72f47f5c5b811280159d848ac56dfbb14817c`
* For the physical-consistency metrics the derived quantities are recomputed by the code from the three primary activities with the equations of Section 2.1 of the article (Dataset Description) (f_r = 0.20 in I_B). Applied to the 109 real records, I_B differs from the tabulated value in six records (tabulated value 2.0–11.3 % lower); the other five quantities agree within rounding (real-record PCS = 0.9966). This is a property of the table, not of the code.

## 3. Environment

Python 3.12.11. Main packages (unpinned in this repository; record yours with `pip freeze > requirements_lock.txt` after a successful run):

```bash
pip install torch pandas numpy scipy scikit-learn matplotlib seaborn joblib pyyaml
pip install xgboost      # optional; without it the XGBoost regressor of the TSTR/TRTS suite is skipped with a warning
```

CTGAN and TVAE are pure PyTorch reimplementations (`experiment.engine: pytorch`); the `sdv` package is not required for the paths used here. A log line saying that SDV is not installed is expected and harmless with this engine. Training uses a GPU if available; results can differ slightly across hardware and library versions (see `verify_outputs.py`).

## 4. What the experiment does (step by step)

1. **Data and folds.** `RepeatedStratifiedKFold`, 3 splits × 10 repeats = 30 folds, `seed = 42`, stratified by material class (≈73 training and ≈36 held-out samples per fold). Inside each training partition a further 20 % split, also stratified by class, is reserved for early stopping (N_val ≈ 15, N_eff ≈ 58 samples for fitting). The same 30 folds are used by all runs, a condition for the paired comparisons.
2. **Preprocessing (primary pipeline).** log(1+x) on ²²⁶Ra and ²³²Th, followed by a `QuantileTransformer` (normal output, min(500, N_eff) quantiles) fitted on the effective training partition of each fold. The **C4** pipeline (empirical-CDF transform with at most 100 knots, no log transform, then rescaling to [−1, 1]) is used only in the WGAN-GP sensitivity run.
3. **Generators (unconditional).** CTGAN, TVAE, WGAN-GP and RealNVP, implemented in PyTorch with fixed hyperparameters defined in the YAML files (not tuned by a search). Batch sizes: CTGAN 16, TVAE 32, WGAN-GP 16, RealNVP 16; Adam optimizers (β = (0.5, 0.9) for the adversarial pairs). Maximum epochs / patience (in validation checks) / check interval: CTGAN 4500 / 5 / 300, TVAE 5500 / 5 / 300, WGAN-GP 3000 / 15 / 100, RealNVP 4500 / 5 / 300; minimum improvement 0.001 (0.0001 for WGAN-GP). Early stopping monitors the validation MMD² smoothed by a three-check moving average (the untruncated estimate is used to compare checkpoints); in Run 3 RealNVP uses the validation negative log-likelihood (`criterion: nll`) instead. Scheduled noise injection (after 80 % of the maximum epochs, zero-mean Gaussian noise with σ = 0.05 on the normalized training batches) is applied to all four architectures.
4. **Generation and inversion.** After early stopping, each model generates as many records as the held-out partition of the fold; the preprocessing is inverted to physical units before every metric. In the nine-variable design all nine variables are generated, so the six derived quantities are generated, not computed.
5. **Physics-informed metrics.** For each of the six derived quantities k, PCE_k is the RMSE between the generated value and the value recomputed from the generated primary activities with the equations of Section 2.1 of the article (Dataset Description); nPCE_k = PCE_k / (|mean of k in the effective training partition| + 10⁻⁹); GPCI is the mean nPCE over the six quantities; PCS = 1 − mean(min(nPCE, 1)). A version normalized by the training standard deviation (`nPCEstd`, `GPCIstd`, `PCSstd`) is also saved; the article reports the version normalized by the mean.
6. **Conventional metrics.** KS and Wasserstein-1 (per variable, in physical units, then averaged), MMD² (RBF kernel, unbiased U-statistic, median-heuristic bandwidth on the pooled real and synthetic samples, negative values truncated at zero in the reported value), correlation-matrix summaries (R²(Corr), Frobenius norm), discriminator AUC (Random Forest), boundary violation rate (BVR), and TSTR/TRTS for I_G predicted from the three primary activities with OLS, gradient boosting (GBR) and XGBoost. Note: with the generated I_G as target, OLS-TSTR is partly circular with PCS (it equals 1 by construction in the three-variable design); GBR is the main regressor for utility comparisons.
7. **Proximity diagnostic (DCR).** The nine variables, in physical units, are standardized with the mean and standard deviation of the effective training partition; for each synthetic record the Euclidean distance to the nearest training record (DCR_train) and to the nearest held-out record (DCR_test) is computed. The fold-level ratio is median DCR_train / median DCR_test (values below 1: synthetic records lie closer to training than to held-out records). The near-duplicate rate is the fraction of synthetic records whose DCR_train is below the 5th percentile of the nearest-neighbour distances among distinct training records. The real-real reference ratio (0.864 ± 0.182, no generative model involved) is computed by `evaluate_memorization_baseline.py`. It is a relative measure of proximity, not proof of memorization.
8. **Statistics.** Friedman–Nemenyi (descriptive) and Nadeau–Bengio corrected paired t-tests (df = 29) with Holm adjustment for inference; bootstrap intervals; TOST for the RealNVP criterion comparison. All standard deviations reported in the article use divisor n − 1.
9. **Sensitivity analyses.** WGAN-GP under C4 (Run 2); RealNVP early-stopping criterion (Run 3).
10. **Three-variable comparator (Run 4).** The same four generators generate only ²²⁶Ra, ²³²Th and ⁴⁰K; the six derived quantities are computed from the equations of Section 2.1, so PCS = 1 by construction. Same folds, hyperparameters, noise injection, stopping criteria and metrics; only the input/output dimension changes (nine → three; 4 × 30 = 120 trainings). The article reports the resulting trainable-parameter counts (three-variable vs nine-variable design: CTGAN 67,972 vs 70,282; TVAE 14,230 vs 15,394; WGAN-GP 72,068 vs 73,610; RealNVP 55,332 vs 64,620). The paired comparison uses three main metrics: MMD² with a bandwidth common to both designs (computed on the real test set of each fold and not truncated at zero), TSTR R² (GBR) and the DCR ratio; all other metrics are exploratory.

## 5. Reproduction

Run everything from `script_uncond/`. Allow for long runs: Runs 1–4 train 30 folds each (Run 4: 120 trainings); measure the time of the 3-fold test below before launching Run 4.

### 5.0 Preconditions (once)

```bash
sha256sum ../data/Tabela_clean_radionuclideus.csv      # must match Section 2
sha256sum train_group_A.py > CODE_VERSION.sha256        # do not edit the code between runs
# then compare the three configs by value (script in PROTOCOLO_EXECUCAO.md, Step 0.3)
```

The configs must share `experiment.seed`, `experiment.cv` and `data.local.path`; see `PROTOCOLO_EXECUCAO.md` for the full checklist and the success condition of each run.

### 5.1 Training (Runs 1–3, in this order)

```bash
python train_group_A.py --config config_main.yaml                              # Run 1 -> ../results_uncond/main_30folds
python train_group_A.py --config config_c4sens.yaml --run_c4_sensitivity       # Run 2 -> ../results_uncond/sensitivity_c4_wgan_gp
python train_group_A.py --config config_realnvp_nll.yaml                       # Run 3 -> ../results_uncond/realnvp_nll_check
```

Run 2 needs the extra flag (without it the config writes to a folder named `NAO_USAR_...` on purpose). Runs 2 and 3 can run in parallel, after Run 1 has finished.

### 5.2 Checks before Run 4, and the three-variable comparator (Run 4)

First check that the table and the config reproduce the folds of Run 1 (the DCR table recomputed here must match the stored one):

```bash
python train_group_A3.py --self_test                                           # quick check of the preprocessing patch
python evaluate_memorization.py --results_dir ../results_uncond/main_30folds \
       --config config_main.yaml --out_dir /tmp/mem_check --fig_dir /tmp/mem_check/figs
python check_folds.py /tmp/mem_check/memorization_per_fold.csv \
       ../results_uncond/main_30folds/memorization/memorization_per_fold.csv    # must print "iguais"
```

Optional timing test on the first repetition (3 folds, results in `results_extra/`):

```bash
time python train_group_A3.py --config extras/config_main3var_teste3folds.yaml --data_path ../data/Tabela_clean_radionuclideus.csv
```

(estimated total time of Run 4 = time of the 3 folds × 10). Full run:

```bash
nohup python train_group_A3.py --config config_main3var.yaml > run_3var.log 2>&1 &
```

Check: PCS must be 1.000000 for all models and folds. Use the same `train_group_A.py` (hash of Section 5.0) as in Runs 1–3, because `train_group_A3.py` imports it.

### 5.3 Post-hoc analyses (no retraining)

```bash
# proximity (DCR) in both designs; tables next to the runs, figures in results_uncond/figures/memorization/
python evaluate_memorization.py                                                 # nine-variable design (defaults from config_main.yaml)
python evaluate_memorization.py --results_dir ../results_uncond/main_3var_30folds --config config_main3var.yaml
python evaluate_memorization_baseline.py                                        # real-real reference
python evaluate_trtr_control.py                                                 # TRTR control
python compare_designs.py                                                       # -> ../results_uncond/comparison_3var_vs_9var
```

### 5.4 Report and figures of the article

```bash
python generate_results.py            # tables -> ../results_uncond/report ; figures -> ../results_uncond/figures/report
python plot_cd_diagram_pcs.py         # -> ../results_uncond/figures/paper/fig4_diagrama_diferenca_critica_PCS.{pdf,png}
python plot_forest_3var_vs_9var.py    # -> ../results_uncond/figures/paper/fig_forest_3var_vs_9var.{pdf,png}
python verify_outputs.py              # compares PCS (mean ± SD) with the article
```

All defaults come from the YAML; every script still accepts explicit paths (`--help`).

### 5.5 Reference values (PCS, 30 folds, mean ± sample SD)

| Run | Model | PCS |
|---|---|---|
| Main | TVAE | 0.9191 ± 0.0319 |
| Main | RealNVP | 0.8857 ± 0.0776 |
| Main | WGAN-GP | 0.8492 ± 0.0757 |
| Main | CTGAN | 0.7851 ± 0.0825 |
| C4 sensitivity | WGAN-GP | 0.7839 ± 0.1387 |
| RealNVP, criterion `nll` | RealNVP | 0.8983 ± 0.0631 |

Corrected pairwise tests (Holm) did not identify significant PCS differences between architectures. In the three-variable comparison no primary metric differed after correction (smallest adjusted p = 0.289).

### 5.6 Figures of the article and the script that produces them

| File | Produced by |
|---|---|
| `fig1_pcs_boxplot`, `fig2_metricas_barras_ci`, `fig3_nPCE_por_indice`, `fig5_pcs_vs_tstr_scatter`, `fig6_pcs_por_fold`, `fig7_realnvp_criterio_nll_vs_mmd2`, `fig_c4_sensitivity_wgan_gp` | `generate_results.py` → `figures/report/` |
| `fig4_diagrama_diferenca_critica_PCS` | `plot_cd_diagram_pcs.py` → `figures/paper/` (the file `fig4_legacy_cd_diagram_PCS.png` of `figures/report/` is an older version and is not the one used in the article) |
| `fig_forest_3var_vs_9var` | `plot_forest_3var_vs_9var.py` → `figures/paper/` |

Other figures produced by `generate_results.py` and `evaluate_memorization.py` (radar, nPCE heatmap, fold matrix, significance comparison, TSTR by regressor, DCR figures) are supplementary and are not cited in the article.

## 6. Extras (outside the article experiment)

`extras/` holds code and files that are not needed to reproduce Article 1A: `compute_dependence_diagnostics.py` (distance correlation / HSIC), `inference_model_A.py` (extra samples from a trained WGAN-GP checkpoint), `config.yaml` (an older generic config, identical to `config_main.yaml` except for the C4 flag; kept for reference only), `config_main3var_teste3folds.yaml` (3-fold timing test), `utils.txt` (old run notes) and the 3-fold test archive; the earlier READMEs are kept in `extras/originais_antes_da_reorganizacao/` by `organize_project.sh`. Their outputs go to `script_uncond/results_extra/`.

## 7. Audit notes

Corrections documented in the code comments (markers `[FIX-n]`, `[BUGFIX]`) and in the files of this repository:

* `run_ctgan()`: a BVR-saving bug (`with open(...)` missing, so `f` was undefined and raised `NameError`) caused CTGAN to be lost in every fold; fixed. `PROTOCOLO_EXECUCAO.md` (Step 1) checks that CTGAN has 30 folds.
* Defaults aligned with the hyperparameter table of the article: validation fraction 0.20 (was 0.15), patience 5 and minimum improvement 0.001 (were the global CLI values), `QuantileTransformer` with min(500, N_eff) quantiles (was min(1000, N_eff)), log1p on ²²⁶Ra and ²³²Th before the quantile transform.
* `fig_realnvp_criterion_compare()`: a hard-coded group label could merge the two groups when the main pipeline used `criterion=mmd2`; the label is now a parameter.
* Output paths: previously partly hard-coded (`outputs_experimento2`, absolute paths on one machine); now read from the YAML.
* Two scripts wrote a figure with the same file name (`fig4_diagrama_diferenca_critica_PCS`); the older version is now named `fig4_legacy_cd_diagram_PCS.png`.
* `boxplot(labels=...)` was removed in matplotlib 3.11; the scripts now pick the argument that exists in the installed version.
* The code equations for the derived quantities (`compute_physical_indices`) were checked against the equations of Section 2.1 of the article: I_G = A_Ra/300 + A_Th/200 + A_K/3000 and I_B = A_Ra(1 + f_r)/360 + A_Th/240 + A_K/3600 with f_r = 0.20.

Points to keep in mind when reading the results:

* The common-bandwidth MMD² of the three-variable comparison is untruncated (negative fold values occur), whereas the MMD² of the primary tables is truncated at zero.
* Legacy comments in the code (e.g. the source tags `[UNSCEAR 2000]`, `[Silva 2024]` next to the equations, the Portuguese log messages) were not rewritten; the equations of Section 2.1 of the article and its references are authoritative.
* Relative to the files used to produce the article, the training code (`train_group_A.py`, `train_group_A3.py`, `stats_utils.py`) differs only in default paths (`data/`, `results_uncond/`), the default `--config` name, the help text and the title in the header/log messages; no numerical logic was changed. `train_group_A.py` is therefore not byte-identical to the original (a new hash is expected; record it with Section 5.0).
* The Nadeau–Bengio correction is used because the 30 folds share the same 109 observations; bootstrap intervals that ignore fold dependence are narrower.
* The three-variable results were obtained with the v1 table (checksums in Section 2).

## 8. Citation

If you use this code or dataset, please cite the article (submitted; see the top of this file) and the Zenodo dataset (10.5281/zenodo.21348303). Please update the article citation when it is published.
