# Physics-Informed Benchmarking of Deep Generative Models for Synthetic Gamma-Spectrometry Under Severe Data Scarcity

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This repository contains the full experimental pipeline behind a two-part research program benchmarking tabular generative models on a small (N=109), physically constrained, severely imbalanced dataset of gamma-spectrometric measurements of construction materials (Rio de Janeiro, Brazil). Full methodology, mathematical formalism, and discussion are in the accompanying papers (see [Citation](#citation)); this README summarizes only what is needed to run and understand the code.

## Overview

- **Group A: Unconditional benchmark** (`script_group_uncond/`): compares `CTGAN`, `TVAE`, `WGAN-GP`, and a `Real NVP` normalizing flow, under repeated stratified 5-fold cross-validation (k=5, R=4, 20 paired folds), using a family of physics-informed metrics (Physical Consistency Score and components) alongside standard statistical-fidelity and downstream-utility metrics.
- **Group B: Class-conditional benchmark** (`script_group_cond/`): extends the same framework to `CTGAN-Cond`, `CVAE`, `CTAB-GAN+`, and a class-conditional `Real NVP`, testing whether conditioning on material class recovers a geochemical dependence (226Ra–232Th) that all four unconditional models failed to preserve uniformly. Uses a k=3/R=10 (30 paired folds) protocol, chosen specifically so the rarest class (n=6) yields a non-degenerate test partition.

Both pipelines are entirely **config.yaml-driven**, support **local/Zenodo/GitHub** data sources, and train all architectures continuously in pure PyTorch (no restart-based training).

## Repository Structure

```
.
├── README.md
├── requirements.txt
│
├── script_group_uncond/
│   ├── train_group_A.py                  # main pipeline (Group A)
│   ├── plots_results.py                  # figures/tables for Results section
│   ├── compute_dependence_diagnostics.py # distance correlation / HSIC (post-hoc, no retraining)
│   ├── select_final_generator.py         # retrains winning architecture on 100% of data for deployment
│   ├── config.yaml
│   └── outputs_grupo_A_2/                # all_runs_summary.json, reproducibility_summary.csv, pcs_group_a_summary.json, per-fold artifacts
|
├── script_group_cond/
│   ├── train_group_B.py                  # main pipeline (Group B)
│   ├── plots_results_groupB.py           # figures/tables, incl. macro/micro and per-class breakdowns
│   ├── reevaluate_groupB.py              # re-evaluate with a different min_class_count, no retraining
│   ├── config.yaml
│   └── results_cond/                     # all_runs_summary.json, conditioning_premium_summary.json, per-fold artifacts
|
└── Data/   ## Dataset (not shown, place here)
    └── Tabela_clean_radionuclideus.csv
```

### Generated Outputs (Not Version Controlled)

The following directories are **automatically created** when running the pipelines:

| Directory | Description |
|-----------|-------------|
| `results_uncond/` | Unconditional results (Group A) |
| `results_cond/` | Conditional results (Group B, default settings) |
| `results_cond_min2/` | Conditional results with `min_class_count=2` |
| `outputs_grupo_B_teste/` | Test outputs for Group B |
| `figuras_resultados_B/` | Generated figures for Group B |

> **Note:** All output directories are **generated at runtime** and are **not** included in version control. They can be safely deleted and recreated by running the pipelines.

## Requirements

```
python >= 3.10
torch, numpy, pandas, scipy, scikit-learn, matplotlib, seaborn, joblib, pyyaml
```

`pip install torch numpy pandas scipy scikit-learn matplotlib seaborn joblib pyyaml`

(`sdv` is optional, only needed for `--engine sdv_legacy` in Group A.)

##  Dataset

The radionuclide dataset used in this study is available on Zenodo:

**Radionuclide Dataset for Construction Materials**  
*Leandro Barbosa and Nancy Baygorrea*  
Zenodo, Version 1.0 (2026)  
DOI: [10.5281/zenodo.21348303](https://doi.org/10.5281/zenodo.21348303)

```bibtex
@dataset{barbosa_baygorrea_2026_radionuclide,
  author       = {Leandro Barbosa and Nancy Baygorrea},
  title        = {Radionuclide Dataset for Construction Materials},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {1.0},
  doi          = {10.5281/zenodo.21348303},
  url          = {https://doi.org/10.5281/zenodo.21348303}
}
```

## Installation

```bash
# Clone the repository
git clone https://github.com/NBC777/radiological-synthetic-data-benchmark.git
cd radiological-synthetic-data-benchmark

# Create and activate conda environment
conda create -n nbc_env python=3.9
conda activate nbc_env

# Install dependencies
pip install -r requirements.txt
```




## Quick Start

Both pipelines share the same pattern: edit `config.yaml`, then run the main script.


### Group A (unconditional)

```bash
cd script_group_uncond
python train_group_A.py --config config.yaml
python plots_results.py --results_dir outputs_grupo_A_2 --out_dir figuras_resultados
```

Key `config.yaml` fields: `data.source` (local/zenodo/github), `experiment.cv` (`n_splits`, `n_repeats`), `experiment.engine` (`pytorch`/`sdv_legacy`), `early_stopping.<model>`, `hyperparameters.<model>`.

To additionally compare `Real NVP`'s two early-stopping criteria (NLL vs. MMD²), run a second pass with `experiment.enable_ctgan=false`, `enable_tvae=false`, `enable_wgan_gp=false`, and `early_stopping.realnvp.criterion=nll` (or `mmd2`), then:

```bash
python plots_results.py --results_dir outputs_grupo_A_2 \
    --realnvp_alt_dir outputs_grupo_A_2_realnvp_mmd2 --realnvp_alt_label "RealNVP (mmd2)"
```

Non-linear dependence diagnostics (distance correlation, HSIC) and the final deployable generator are produced without retraining:

```bash
python compute_dependence_diagnostics.py --config config.yaml --results_dir outputs_grupo_A_2 --out_dir figuras_resultados
python select_final_generator.py --config config.yaml --benchmark_dir outputs_grupo_A_2 --model TVAE --n_seeds 5 --out_dir final_generator
```

### Group B (class-conditional)

```bash   
cd script_group_cond
python train_group_B.py --config config.yaml
```

Key additional `config.yaml` fields: `experiment.cv` (default `n_splits=3`, `n_repeats=10`. See paper for why this differs from Group A), `experiment.min_class_count`, `conditioning_premium.groupA_summary_path` (point this at Group A's `pcs_group_a_summary.json` for an accurate Conditioning Premium).

Because the smallest class (n=6) is *exactly* 2 per test fold under k=3, it is excluded from any statistic requiring `n>=3` in every single fold by construction. Recover it without retraining:

```bash
python reevaluate_groupB.py --config config.yaml --results_dir results_cond \
    --min_class_count 2 --out_dir results_cond_min2
```

Then generate figures/tables (macro/micro breakdown, per-class heatmaps, Conditioning Premium, Friedman/Nemenyi):

```bash
python plots_results_groupB.py --results_dir results_cond_min2 --config config.yaml --out_dir figuras_resultados_B
```

## Outputs

Both pipelines write, per run: `all_runs_summary.json` (every metric, every fold, every model), `reproducibility_summary.csv` (aggregated mean +/- std), per-fold `run_XX/` directories (model checkpoints, synthetic CSVs, logs), and a `config_efetivo.yaml`/`.json` snapshot of the exact configuration used, for full reproducibility.

## Citation

If you use this code, please cite:

1. **Physics-Informed Benchmarking of Unconditional Generative Models for Small-Sample, Physically Constrained Tabular Data: A Radioecological Case Study**  
   *Nancy Baygorrea, Otávio Gomes, Leandro Barbosa, Ademir Xavier*  
   [Journal/Conference Name], [2026]  
   [DOI/URL]

2. **Quantifying the Conditioning Premium: A Physics-Informed Benchmark of Class-Conditional Generative Models under Extreme Class Imbalance**  
   *Nancy Baygorrea, Otávio Gomes, Leandro Barbosa, Ademir Xavier*  
   [Journal/Conference Name], [2026]  
   [DOI/URL]

## License

[To be completed]

## Contact

Corresponding author: nbaygorrea@gmail.com


