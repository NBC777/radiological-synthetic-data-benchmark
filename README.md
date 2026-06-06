# Radiological Synthetic Data Benchmark

[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Physics-Aware Evaluation of Generative Models for Synthetic Tabular Data: A Benchmark in Low-Sample Scientific Settings**

This repository contains the complete experimental pipeline for the benchmark study evaluating unconditional (Group A) and conditional (Group B) generative models for synthetic radiological data generation in low-sample regimes ($N=109$ samples, $d=9$ features, $C=7$ material classes).

---

## 📋 Table of Contents

- [Overview](#overview)
- [Repository Structure](#repository-structure)
- [Models Evaluated](#models-evaluated)
- [Key Findings](#key-findings)
- [Installation](#installation)
- [Usage](#usage)
  - [Group A (Unconditional Models)](#group-a-unconditional-models)
  - [Group B (Conditional Models)](#group-b-conditional-models)
  - [Grid Search](#grid-search)
- [Evaluation Metrics](#evaluation-metrics)
- [Output Structure](#output-structure)
- [Reproducibility](#reproducibility)
- [Citation](#citation)
- [License](#license)

---

## Overview

This benchmark evaluates six generative models for synthetic tabular data generation in the domain of **radiological risk assessment**. The dataset comprises 109 samples of natural and building materials with measurements of three primary radionuclides ($^{226}$Ra, $^{232}$Th, $^{40}$K) and six derived radiological indices.

**Key challenges addressed:**
- Extreme data scarcity ($N_{\text{eff}} = 60-61$ after validation split)
- Preservation of deterministic physical equations (Raeq, Iγ, Iα, IBRA)
- Class-conditional generation for seven material types
- Robust evaluation with 10 independent runs per model


---

## Repository Structure

radiological-synthetic-data-benchmark/
├── script_group_A/
│ ├── train_group_A_v3.py # Main script for unconditional models
│ ├── grid_search/ # Best hyperparameters (JSON files)
│ │ ├── best_params_ctgan.json
│ │ ├── best_params_tvae.json
│ │ └── best_params_wgan-gp.json
│ └── outputs_group_A_final/ # Results directory (created at runtime)
│
├── script_group_B/
│ ├── train_grupo_B_v3.py # Main script for conditional models
│ └── outputs_grupo_B_v3/ # Results directory (created at runtime)
│
├── data/
│ └── Tabela_clean_radionuclideus.csv # Input dataset (109 samples)
│
└── README.md


---

## Models Evaluated

### Group A (Unconditional Models)

| Model | Implementation | SNI | Key Hyperparameters |
|-------|---------------|-----|---------------------|
| **CTGAN** | SDV 1.9 | No | bs=16, gen=(128,128), disc=(256,128), lr=1e-4 |
| **TVAE** | SDV 1.9 | No | bs=32, compress=(64,32), decompress=(64,128), emb=24 |
| **WGAN-GP** | PyTorch 2.0 | Yes (φ=80%, σ=0.05) | latent=32, hidden=128, n_critic=5, λ_gp=20.0 |

### Group B (Conditional Models)

| Model | Implementation | SNI | Key Hyperparameters |
|-------|---------------|-----|---------------------|
| **CTGAN-Cond** | SDV 1.9 | No | bs=16, gen=(128,128), disc=(64,64), lr=2e-4 |
| **CVAE** | PyTorch 2.0 | Yes (φ=50%, σ=0.05) | latent=15, hidden=128, lr=1e-3 |
| **CTabGAN+** | PyTorch 2.0 | Yes (φ=8%, σ=0.05) | latent=32, hidden=64, λ_gp=20.0, λ_cls=0.2 |

---

## Key Findings

### Ranking by Physical Consistency Score (PCS)

| Rank | Group | Model | PCS (mean ± std) | CV |
|------|-------|-------|------------------|-----|
| 1 | B | **CVAE** | **0.802 ± 0.032** | 4.0% |
| 2 | B | CTabGAN+ | 0.799 ± 0.040 | 5.0% |
| 3 | A | WGAN-GP | 0.792 ± 0.051 | 6.4% |
| 4 | A | TVAE | 0.648 ± 0.045 | 6.9% |
| 5 | A | CTGAN | 0.538 ± 0.082 | 15.2% |
| 6 | B | CTGAN-Cond | 0.477 ± 0.076 | 15.9% |

### Key Insights

1. **CVAE** (conditional VAE) achieved the highest physical consistency (PCS=0.802) with excellent reproducibility (CV=4.0%)
2. **WGAN-GP** was the best unconditional model (PCS=0.792), outperforming CTGAN and TVAE by substantial margins
3. **CTabGAN+** showed near-perfect multivariate fidelity (MMD²=0.001±0.003), though physical consistency was slightly lower than CVAE
4. **CTGAN-Cond** underperformed relative to other conditional models, suggesting that the SDV implementation may not be optimal for this domain
5. All models achieved >95% KS pass rate, indicating good marginal fidelity
6. **CTGAN** exhibited high variability (CV=15.2%) with one catastrophic failure (run 4, PCS=0.337)

---

## Installation

### Prerequisites

- Python 3.10 or higher
- CUDA-capable GPU (recommended; 12.9 GB memory)
- Conda/Miniconda (recommended for environment management)

### Setup

```bash
# Clone the repository
git clone https://github.com/nbc777/radiological-synthetic-data-benchmark.git
cd radiological-synthetic-data-benchmark

# Create and activate conda environment (recommended)
conda create -n radbench python=3.10 -y
conda activate radbench

# Install dependencies
pip install torch==2.0.0 torchvision==0.15.0 --index-url https://download.pytorch.org/whl/cu118
pip install sdv==1.9.0 scikit-learn==1.3.0 scipy==1.11.0 pandas==2.0.0
pip install numpy matplotlib seaborn joblib



Usage
Data Preparation

Place your dataset (CSV format) with the following columns:

    Primary activities: 226Ra, 232Th, 40K (Bq/kg)

    Derived indices: Raeq, Theq, Keq, IG, IA, IB

    Class label: Material (for stratified splits and conditional models)

Default path: ../Data/Tabela_clean_radionuclideus.csv
Group A (Unconditional Models)
bash

cd script_group_A

# Basic training with 10 repetitions
python train_group_A_v3.py --mode train \
    --data ../Data/Tabela_clean_radionuclideus.csv \
    --output ./outputs_group_A_final \
    --repeats 10

# With log transformations (recommended for ²²⁶Ra and ²³²Th)
python train_group_A_v3.py --mode train \
    --data ../Data/Tabela_clean_radionuclideus.csv \
    --output ./outputs_group_A_final \
    --repeats 10 \
    --log_transform_ra \
    --log_transform_th

# With custom hyperparameters (using grid search results)
python train_group_A_v3.py --mode train \
    --data ../Data/Tabela_clean_radionuclideus.csv \
    --output ./outputs_group_A_final \
    --repeats 10 \
    --grid_search ./grid_search \
    --es_patience 5 \
    --es_min_delta 0.001

Group B (Conditional Models)
bash

cd script_group_B

# Basic training with 10 repetitions
python train_grupo_B_v3.py \
    --data ../Data/Tabela_clean_radionuclideus.csv \
    --output ./outputs_grupo_B_v3 \
    --repeats 10

# With custom SNI configuration
python train_grupo_B_v3.py \
    --data ../Data/Tabela_clean_radionuclideus.csv \
    --output ./outputs_grupo_B_v3 \
    --repeats 10 \
    --sni_phi_cvae 0.50 \
    --sni_phi_ctabgan 0.08 \
    --sni_sigma 0.05

Grid Search
bash

# Group A grid search (individual models)
python train_group_A_v3.py --mode grid_search_ctgan --data ../Data/Tabela_clean_radionuclideus.csv
python train_group_A_v3.py --mode grid_search_tvae --data ../Data/Tabela_clean_radionuclideus.csv
python train_group_A_v3.py --mode grid_search_wgan --data ../Data/Tabela_clean_radionuclideus.csv

# Group A full grid search (all models sequentially)
python train_group_A_v3.py --mode grid_search_all --data ../Data/Tabela_clean_radionuclideus.csv

```

# Note: Grid search for Group B requires manual configuration within the script
---
## Directory Structure After Execution

```
outputs_group_A_final/
├── run_01/
│   ├── metricas.csv                    # All evaluation metrics for this run
│   ├── modelos/
│   │   ├── ctgan.pkl                   # Trained CTGAN model
│   │   ├── tvae.pkl                    # Trained TVAE model
│   │   └── wgan_gp_generator_best.pt   # Best WGAN-GP generator
│   ├── bvr_ctgan.json                  # Boundary Violation Rates (pre-clipping)
│   ├── bvr_tvae.json
│   ├── bvr_wgan_gp.json
│   ├── sintetico_ctgan.csv             # Generated synthetic samples
│   ├── sintetico_tvae.csv
│   ├── sintetico_wgan_gp.csv
│   ├── violins.png                     # Violin plots (marginal distributions)
│   ├── corr_heatmaps.png               # Correlation matrices comparison
│   ├── pca.png                         # PCA projection (real vs synthetic)
│   ├── scatter_IG_Raeq.png             # Physical relationship scatter plots
│   ├── indices_regulatorios.png        # Box plots vs regulatory limits
│   ├── physical_fidelity_nPCE.png      # nPCE bar chart by index
│   └── physical_fidelity_GPCI_PCS.png  # GPCI and PCS comparison
├── run_02/ ... run_10/                 # Additional runs
├── reproducibility_summary.csv         # Mean ± std across 10 runs
├── all_runs_summary.json               # Complete per-run results (JSON)
└── pcs_group_a_summary.json            # PCS statistics for conditioning premium
```  
---

## Reproducibility
Fixed Random Seeds


| Group   | Base Seed | Run Seeds                                                                 |
|---------|-----------|---------------------------------------------------------------------------|
| Group A | 42        | 42, 1042, 2042, 3042, 4042, 5042, 6042, 7042, 8042, 9042                 |
| Group B | 3042      | 3042, 4042, 5042, 6042, 7042, 8042, 9042, 10042, 11042, 12042            |


---
#  Citation

If you use this code, data, or results in your research, please cite:
```   
@article{silva2025radiological,
  title = {Physics-Aware Evaluation of Generative Models for Synthetic Tabular Data: A Benchmark in Low-Sample Scientific Settings},
  author = {Baygorrea, N. and [others]},
  journal = {[Journal Name]},
  year = {2025},
  note = {Under review},
  url = {https://github.com/nbc777/radiological-synthetic-data-benchmark}
}
```  
