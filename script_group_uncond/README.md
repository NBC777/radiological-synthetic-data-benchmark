# radiological-synthetic-data-benchmark / script_group_uncond

Training and evaluation pipeline for the **unconditional tabular generative models** (Group A) of the radiological generative modeling research program: `CTGAN`, `TVAE`, `WGAN-GP`, and `RealNVP`, evaluated under a repeated stratified cross-validation protocol ($k=3$, $r=10$, 30 paired folds) and a physics-informed metric suite (physical consistency with the UNSCEAR equations, statistical fidelity, downstream predictive utility, discriminability, and a memorization diagnostic).

This README documents **what each file does** and **the exact execution order**. For the detailed precondition checklist (code hash, dataset hash, fold identity across runs), see [`PROTOCOLO_EXECUCAO.md`](./PROTOCOLO_EXECUCAO.md).

---

## Visão geral do pipeline

```
                         ┌─────────────────────┐
                         │   train_group_A.py  │  (script único, 3 invocações)
                         └──────────┬───────────┘
              ┌──────────────────────┼──────────────────────┐
              ▼                      ▼                      ▼
      config_main.yaml      config_c4sens.yaml     config_realnvp_nll.yaml
              │                      │                      │
              ▼                      ▼                      ▼
  outputs_experimento2/    outputs_experimento2/   outputs_experimento2/
    main_30folds/          sensitivity_c4_wgan_gp/    realnvp_nll_check/
   (4 arquiteturas)          (WGAN-GP sob C4)          (RealNVP sob nll)
              │                      │                      │
              └──────────────────────┼──────────────────────┘
                                     ▼
                     evaluate_memorization.py  (roda sobre main_30folds/)
                                     │
                                     ▼
                    outputs_experimento2/main_30folds/memorization/
                                     │
                                     ▼
                          generate_results.py
                     (consome as 4 pastas acima juntas)
                                     │
                                     ▼
                     outputs_experimento2/relatorio/
                (todas as figuras, tabelas e o manifesto final)
```

---

## Files in this directory

### Main training script

| File                 | Description |
|---|---|
| `train_group_A.py`   | Code  to train  4 architectures (pure PyTorch implementations **never** uses SDV). Fully config-driven: all behavior is controlled by the `.yaml` passed via `--config`. Supports 3 invocation modes (see [How to run](#how-to-run) below). |

### Configs (one per run. See `PROTOCOLO_EXECUCAO.md` for why these are separate files rather than one config edited in place)

| Files | What is run | Output |
|---|---|---|
| `config_main.yaml` | All 4 architectures, primary normalization pipeline, `RealNVP` under `criterion=mmd2`, full `TSTR`/`TRTS` suite (OLS/GBR/XGBoost) | `outputs_experimento2/main_30folds/` |
| `config_c4sens.yaml` | `WGAN-GP` only, under the C4 normalization(sensitivity analysis) | `outputs_experimento2/sensitivity_c4_wgan_gp/` |
| `config_realnvp_nll.yaml` | `RealNVP` only, under `criterion=nll`(early-stopping criterion ablation) | `outputs_experimento2/realnvp_nll_check/` |

The three configs **must** share the same `experiment.seed`, `experiment.cv` (n_splits/n_repeats), and `data.local.path`. This is what guarantees the 30 folds are identical across the three runs, a necessary condition for any paired comparison between them (C4 sensitivity vs.\ main; `nll` vs.\ `mmd2`) to be statistically meaningful.

### Analysis scripts (run after training, never retrain anything)

| Files | Function                                                                                                                                                                                                                                                                                                     |
|---|---|
| `stats_utils.py` | Shared statistics module: Nadeau-Bengio (2003) corrected paired $t$-test + Holm-Bonferroni, bootstrap CI, TOST equivalence test. Imported by `plots_results.py`, `generate_results.py`, and `evaluate_memorization.py`. Run its self-tests with `python stats_utils.py`.                                     |
| `plots_results.py` | Library of loading functions, significance testing (Friedman-Nemenyi), and "classic" figures/tables. Reused (not duplicated) by `generate_results.py`.                                                                                                                                                       |
| `generate_results.py` | **Main report-generation script.** Consumes output from up to 4 sources (main protocol, C4 sensitivity, RealNVP ablation, memorization diagnostic, the last three optional, skipped with a warning if absent) and produces all consolidated figures/tables.                                                  |
| `evaluate_memorization.py` | Memorization diagnostic via Distance to Closest Record (DCR): compares the distance of synthetic samples to training points vs.\ to test points, per fold and per model. Reconstructs the train/test splits from the same config + dataset used in the original training run. No model checkpoint required.  |
| `compute_dependence_diagnostics.py` | Non-linear dependence diagnostics (distance correlation, HSIC) over physically relevant variable pairs.                                                                                                                                                                                                      |
| `inference_model_A.py` | Generates additional synthetic samples from an already-trained checkpoint (`WGAN-GP`), without retraining.                                                                                                                                                                                                   |

### Documentation

| File | Contents |
|---|---|
| `PROTOCOLO_EXECUCAO.md` | Step-by-step checklist for the 3 training runs: code/dataset hashes, success conditions, empirical verification of fold identity across runs, protection against accidental overwrite. **Read before running any training.** |
| `README.md` | This file. |

---

## Dependences

```bash
pip install torch pandas numpy scipy scikit-learn matplotlib seaborn joblib pyyaml
pip install xgboost   # opcional, mas recomendado. Sem ele, o regressor
                       # "xgboost" da suíte TSTR/TRTS é pulado com aviso,
                       # não erro (ver stats_utils.py / train_group_A.py)
```

`train_group_A.py` **never** uses the `sdv` library on the active training path (`experiment.engine: pytorch`, the only value accepted by the 3 configs in this directory). `CTGAN` and `TVAE` are pure PyTorch reimplementations.

---

## How to run

### 1.Preconditions (once, before anything else)

See `PROTOCOLO_EXECUCAO.md`, Step 0:record the code and dataset hashes, and confirm the 3 configs differ only where they are supposed to.

### 2. Training (3 runs, in this order)

```bash
# Run 1:Protocolo principal (obrigatório rodar primeiro)
python train_group_A.py --config config_main.yaml

# Run 2: Sensibilidade C4 (note a flag extra, obrigatória)
python train_group_A.py --config config_c4sens.yaml --run_c4_sensitivity

# Run 3: Ablação RealNVP (criterion=nll)
python train_group_A.py --config config_realnvp_nll.yaml
```

Runs 2 and 3 can be executed in parallel with each other (neither depends on the other), but both must run **after** Run 1 has finished and passed its success condition (`PROTOCOLO_EXECUCAO.md`, Step 1).

### 3. Memorization diagnostic

```bash
python evaluate_memorization.py \
    --results_dir outputs_experimento2/main_30folds \
    --config config_main.yaml \
    --data <caminho_do_dataset>
```
Writes to `outputs_experimento2/main_30folds/memorization/` by default.

### 4.Consolidated report

```bash
python generate_results.py \
    --main_dir outputs_experimento2/main_30folds \
    --c4_dir outputs_experimento2/sensitivity_c4_wgan_gp \
    --realnvp_nll_dir outputs_experimento2/realnvp_nll_check \
    --memorization_dir outputs_experimento2/main_30folds/memorization \
    --out_dir outputs_experimento2/relatorio
```


`--c4_dir`, `--realnvp_nll_dir`, and `--memorization_dir` are all optional. Any one that is missing is skipped with a warning, without breaking generation of the rest of the report.

---

## Output structure
Everything is written under a single root folder (`outputs_experimento2/`), never outside it, each run in its own subfolder:

```
outputs_experimento2/
├── main_30folds/
│   ├── all_runs_summary.json      # per-fold x model results (source of truth)
│   ├── reproducibility_summary.csv
│   ├── config_efetivo.yaml         # actual config used for this run (audit trail)
│   ├── grupo_A_global.log
│   └── memorization/               # output of evaluate_memorization.py
│       ├── memorization_per_fold.csv
│       ├── memorization_summary.csv
│       └── fig_*.png
├── sensitivity_c4_wgan_gp/
│   └── (mesma estrutura, só WGAN-GP)
├── realnvp_nll_check/
│   └── (mesma estrutura, só RealNVP)
└── relatorio/
    ├── figures_manifest.txt        # file list + sources included in this generation
    ├── fig*.png
    └── tabela*.csv / tabela*.tex
```

---

## Audit notes / fixed bugs

- **`run_ctgan()`** in `train_group_A.py`: a BVR-saving bug (`NameError`, the file was never opened) caused `CTGAN` to silently disappear from the results in every fold. Fixed.
- **$\mathrm{I_G}$ index formula**: had a factor-of-two error ($/150,/100,/1500$ instead of $/300,/200,/3000$, the standard UNSCEAR/EC form). Fixed in Compute_physical_indices()`.
- **`fig_realnvp_criterion_compare()`** in `plots_results.py`: a hardcoded group label caused a label collision when the main pipeline uses `criterion=mmd2` (not `nll`) as its primary configuration, producing a figure with both series merged under the same key. Fixed the first group's label is now an explicit parameter, with a check
  that prevents the collision from recurring silently.

These fixes are already applied to the files in this directory.


## Citation

If you use this code, please cite:

1. **Physics-Informed Benchmarking of Unconditional Generative Models for Small-Sample, Physically Constrained Tabular Data: A Radioecological Case Study**  
   *Nancy Baygorrea, Otávio Gomes, Leandro Barbosa, Ademir Xavier*  
   [Journal/Conference Name], [2026]  
   [DOI/URL]
