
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
