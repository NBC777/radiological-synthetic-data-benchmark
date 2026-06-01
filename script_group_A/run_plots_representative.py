"""
Script para gerar plots usando os RUNS REPRESENTATIVOS de cada modelo.
A seleção é feita pelo critério hierárquico: PCS ≥ μ-σ → MMD² mais próximo da mediana.

Uso:
    python run_plots_representative.py
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

# Adiciona o diretório atual ao path para importar plots_V2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ============================================================
# IMPORTA AS FUNÇÕES DE PLOTAGEM DO SCRIPT ORIGINAL
# ============================================================
from plots_V2 import (
    plot_histogramas_publication,
    plot_violin_publication,
    plot_correlation_diff_publication,
    plot_scatter_balanced_publication,
    plot_pca_publication,
    plot_metrics_grouped_publication,
    plot_pairplot_balanced_publication,
    plot_unscear_publication,
    plot_gpci_pcs,
    plot_pce_bars_log,
    plot_ks_heatmap,
    plot_correlation_scatter,
    save_metrics_publication,
    CONTINUOUS_COLS,
    PALETTE,
    OUTPUT_DIR
)

# ============================================================
# CONFIGURAÇÕES
# ============================================================

FOLDER_DATA = '/home/laasc/NancyB_linux/testes_gan/Data/'
FOLDER_RESULTS = '/home/laasc/NancyB_linux/testes_gan/script_group_A/'
BASE_OUTPUT_DIR = Path(FOLDER_RESULTS) / 'outputs_grupo_A_2'

# ============================================================
# CONFIGURAÇÃO DE ORIGEM DOS DADOS SINTÉTICOS
# ============================================================
# Opção 1: Usar dados de inferência (500 amostras) - RECOMENDADO
INFERENCE_DATA_DIR = BASE_OUTPUT_DIR / 'inference_500'
USE_INFERENCE = True  # True = usar inference_500, False = usar dados de treino


# Diretório de saída para os plots
PLOTS_OUTPUT_DIR = BASE_OUTPUT_DIR / 'PLOTS_REPRESENTATIVE_RUNS'

# Número de amostras (para informação)
N_SAMPLES = 500 if USE_INFERENCE else 33


# ============================================================
# FUNÇÕES DE SELEÇÃO DO REPRESENTATIVE RUN
# ============================================================

def select_representative_run(runs: list, logger=None) -> tuple:
    """
    Seleciona o run representativo usando critério hierárquico:
    1. Filtra runs com PCS ≥ μ_PCS - σ_PCS
    2. Dentre os filtrados, seleciona com MMD² mais próximo da mediana

    Retorna: (run_index, run_dict, stats_dict)
    """
    if not runs:
        raise ValueError("Lista de runs vazia")

    # Valida dados
    valid_runs = []
    for r in runs:
        if r.get('PCS') is not None and r.get('mmd') is not None:
            valid_runs.append(r)

    if len(valid_runs) < 2:
        raise ValueError(f"Apenas {len(valid_runs)} runs válidos")

    pcs_values = np.array([r['PCS'] for r in valid_runs])
    mmd_values = np.array([r['mmd'] for r in valid_runs])

    # Passo 1: Filtro por PCS
    mean_pcs = np.mean(pcs_values)
    std_pcs = np.std(pcs_values)
    pcs_threshold = mean_pcs - std_pcs

    filtered_indices = np.where(pcs_values >= pcs_threshold)[0]
    filtered_runs = [valid_runs[i] for i in filtered_indices]
    filtered_mmd = mmd_values[filtered_indices]

    if len(filtered_runs) == 0:
        filtered_runs = valid_runs
        filtered_mmd = mmd_values

    # Passo 2: Seleção por MMD²
    median_mmd = np.median(filtered_mmd)
    mmd_distances = np.abs(filtered_mmd - median_mmd)
    min_distance = np.min(mmd_distances)

    candidates_idx = np.where(mmd_distances == min_distance)[0]
    candidates = [filtered_runs[i] for i in candidates_idx]

    # Desempate: maior PCS
    best_run = max(candidates, key=lambda x: x['PCS'])

    # Encontra índice original
    original_idx = runs.index(best_run)

    stats = {
        "mean_pcs": mean_pcs,
        "std_pcs": std_pcs,
        "pcs_threshold": pcs_threshold,
        "filtered_runs": len(filtered_runs),
        "median_mmd": median_mmd,
        "method": "hierarchical_pcs_mmd"
    }

    return original_idx, best_run, stats


def select_representative_for_all_models(all_runs: dict) -> dict:
    """Seleciona representative run para cada modelo."""
    representative = {}

    print("\n" + "=" * 70)
    print("  SELECTING REPRESENTATIVE RUNS (PCS + MMD)")
    print("=" * 70)

    for model_name, runs in all_runs.items():
        if not runs:
            print(f" {model_name}: No runs available")
            continue

        try:
            idx, run, stats = select_representative_run(runs)
            representative[model_name] = {
                "run_id": run['run_id'],
                "run_data": run,
                "stats": stats
            }
            print(f" {model_name:10s}: Run {run['run_id']:2d} | "
                  f"PCS={run['PCS']:.4f} | MMD²={run['mmd']:.6f}")
        except Exception as e:
            print(f"{model_name}: {e}")
            representative[model_name] = None

    print("=" * 70)
    return representative


def load_all_metrics(base_dir: Path) -> dict:
    all_runs = {
        "CTGAN": [],
        "TVAE": [],
        "WGAN-GP": []
    }

    for run_dir in sorted(base_dir.glob("run_*")):
        run_id = int(run_dir.name.split("_")[1])
        metrics_path = run_dir / "metricas.csv"

        if not metrics_path.exists():
            continue

        df = pd.read_csv(metrics_path)

        for _, row in df.iterrows():
            model = row['Modelo']

            run_data = {
                'run_id': run_id,
                'model': model,
                'PCS': row.get('PCS', np.nan),
                'mmd': row.get('MMD²', np.nan),
                'GPCI': row.get('GPCI', np.nan),
                'ks_mean': row.get('KS_médio', np.nan),
                'ks_pass_pct': row.get('KS_pass_%', np.nan),
                'w1_mean': row.get('W1_médio', np.nan),
                'frob_corr': row.get('Frob(ΔCorr)', np.nan),
                'r2_corr': row.get('R²(Corr)', np.nan),
                'tstr_r2': row.get('TSTR_R²(IG)', np.nan),
                'tstr_rmse': row.get('TSTR_RMSE(IG)', np.nan),
                'discriminator_auc': row.get('Disc_AUC', np.nan),
                'ratio_RaTh_delta_pct': row.get('Δ(Ra/Th)_%', np.nan),

                # PCE values
                'PCE_Raeq': row.get('PCE_Raeq', np.nan),
                'nPCE_Raeq': row.get('nPCE_Raeq', np.nan),
                'PCE_Theq': row.get('PCE_Theq', np.nan),
                'nPCE_Theq': row.get('nPCE_Theq', np.nan),
                'PCE_Keq': row.get('PCE_Keq', np.nan),
                'nPCE_Keq': row.get('nPCE_Keq', np.nan),
                'PCE_IG': row.get('PCE_IG', np.nan),
                'nPCE_IG': row.get('nPCE_IG', np.nan),
                'PCE_IA': row.get('PCE_IA', np.nan),
                'nPCE_IA': row.get('nPCE_IA', np.nan),
                'PCE_IB': row.get('PCE_IB', np.nan),
                'nPCE_IB': row.get('nPCE_IB', np.nan),

                # ====================================================
                # CORREÇÃO: Carregar KS por variável
                # ====================================================
                'ks': {}
            }

            # Tenta carregar KS para cada variável
            for col in CONTINUOUS_COLS:
                # Tenta diferentes formatos de coluna
                for col_name in [f"KS({col})", f"{col}_KS", f"KS_{col}"]:
                    if col_name in row.index:
                        ks_val = row[col_name]
                        if not np.isnan(ks_val):
                            run_data['ks'][col] = {"D": ks_val, "p": 0.05}
                            break

            # Se não encontrou KS individuais, usa o ks_mean como fallback
            if not run_data['ks'] and not np.isnan(run_data['ks_mean']):
                for col in CONTINUOUS_COLS:
                    run_data['ks'][col] = {"D": run_data['ks_mean'], "p": 0.05}
                print(f"    Run {run_id} ({model}): Using ks_mean={run_data['ks_mean']:.4f} as fallback for heatmap")
            elif run_data['ks']:
                print(f"    Run {run_id} ({model}): Loaded {len(run_data['ks'])} KS values")
            else:
                print(f"    ⚠️ Run {run_id} ({model}): No KS data available")

            all_runs[model].append(run_data)

    return all_runs

def load_all_metrics(base_dir: Path) -> dict:
    """
    Carrega todas as métricas de todas as runs.

    CORRIGIDO: Agora carrega os valores KS do CSV corretamente.
    """
    all_runs = {
        "CTGAN": [],
        "TVAE": [],
        "WGAN-GP": []
    }

    for run_dir in sorted(base_dir.glob("run_*")):
        if not run_dir.is_dir():
            continue

        run_id = int(run_dir.name.split("_")[1])
        metrics_path = run_dir / "metricas.csv"

        if not metrics_path.exists():
            print(f"  Missing metrics: {metrics_path}")
            continue

        df = pd.read_csv(metrics_path)

        for _, row in df.iterrows():
            model = row['Modelo']

            # ============================================================
            # MÉTRICAS PRINCIPAIS
            # ============================================================
            run_data = {
                'run_id': run_id,
                'model': model,
                'PCS': row.get('PCS', np.nan),
                'mmd': row.get('MMD²', np.nan),
                'GPCI': row.get('GPCI', np.nan),

                # Métricas marginais (agregadas)
                'ks_mean': row.get('KS_médio', np.nan),
                'ks_pass_pct': row.get('KS_pass_%', np.nan),
                'w1_mean': row.get('W1_médio', np.nan),

                # Métricas multivariadas
                'frob_corr': row.get('Frob(ΔCorr)', np.nan),
                'r2_corr': row.get('R²(Corr)', np.nan),

                # Métricas físicas
                'tstr_r2': row.get('TSTR_R²(IG)', np.nan),
                'tstr_rmse': row.get('TSTR_RMSE(IG)', np.nan),
                'trts_r2': row.get('TRTS_R²(IG)', np.nan),
                'discriminator_auc': row.get('Disc_AUC', np.nan),
                'ratio_RaTh_delta_pct': row.get('Δ(Ra/Th)_%', np.nan),
                'corr_IG_Raeq_delta': row.get('Δρ(IG,Raeq)', np.nan),

                # PCE para cada índice físico
                'PCE_Raeq': row.get('PCE_Raeq', np.nan),
                'nPCE_Raeq': row.get('nPCE_Raeq', np.nan),
                'PCE_Theq': row.get('PCE_Theq', np.nan),
                'nPCE_Theq': row.get('nPCE_Theq', np.nan),
                'PCE_Keq': row.get('PCE_Keq', np.nan),
                'nPCE_Keq': row.get('nPCE_Keq', np.nan),
                'PCE_IG': row.get('PCE_IG', np.nan),
                'nPCE_IG': row.get('nPCE_IG', np.nan),
                'PCE_IA': row.get('PCE_IA', np.nan),
                'nPCE_IA': row.get('nPCE_IA', np.nan),
                'PCE_IB': row.get('PCE_IB', np.nan),
                'nPCE_IB': row.get('nPCE_IB', np.nan),

                # ========================================================
                # Dicionário KS por variável (CRÍTICO!)
                # ========================================================
                'ks': {}
            }

            # Tenta carregar os valores KS para cada variável
            # O CSV pode ter colunas como 'KS(226Ra)' ou '226Ra_KS' ou 'KS(226Ra)'
            for col in CONTINUOUS_COLS:
                # Tenta diferentes formatos de nome de coluna
                ks_value = None

                # Formato 1: 'KS(226Ra)'
                col_name1 = f"KS({col})"
                if col_name1 in row.index:
                    ks_value = row[col_name1]

                # Formato 2: '226Ra_KS'
                col_name2 = f"{col}_KS"
                if col_name2 in row.index and ks_value is None:
                    ks_value = row[col_name2]

                # Formato 3: 'KS_226Ra'
                col_name3 = f"KS_{col}"
                if col_name3 in row.index and ks_value is None:
                    ks_value = row[col_name3]

                # Se encontrou, adiciona ao dicionário
                if ks_value is not None and not np.isnan(ks_value):
                    run_data['ks'][col] = {"D": ks_value, "p": 0.05}  # p-value aproximado

            # DEBUG: Verifica se os KS foram carregados
            if run_data['ks']:
                print(f" Run {run_id} ({model}): KS values loaded for {len(run_data['ks'])} variables")
            else:
                print(f" Run {run_id} ({model}): No KS values found! Check CSV columns.")

            all_runs[model].append(run_data)

    return all_runs


def load_representative_synthetic_data(
        representative: dict,
        base_dir: Path,
        inference_dir: Path = None,
        use_inference: bool = True
) -> dict:
    """Carrega os dados sintéticos dos runs representativos."""
    synth_dict = {}

    print("\n" + "=" * 70)
    print("  LOADING REPRESENTATIVE RUN DATA")
    if use_inference and inference_dir:
        print(f"  📁 Source: {inference_dir.name}")
    else:
        print(f"  📁 Source: Training data")
    print("=" * 70)

    for model_name, rep_info in representative.items():
        if rep_info is None:
            continue

        run_id = rep_info['run_id']
        run_data = rep_info['run_data']

        df_syn = None
        source = None

        if use_inference and inference_dir:
            # Lista de possíveis nomes de arquivo (sem sufixo também)
            possible_names = [
                f"sintetico_{model_name.lower()}_500amostras.csv",
                f"sintetico_{model_name.lower()}.csv",  # ← SEM o sufixo
                f"sintetico_{model_name.lower().replace('-', '_')}_500amostras.csv",
                f"sintetico_{model_name.lower().replace('-', '_')}.csv",
            ]

            for filename in possible_names:
                csv_path = inference_dir / filename
                if csv_path.exists():
                    df_syn = pd.read_csv(csv_path)
                    source = f"inference ({len(df_syn)} samples) - {filename}"
                    break

            if df_syn is None:
                print(f" {model_name:10s}: Inference file not found in {inference_dir}")
                # Fallback: dados de treino
                csv_path = base_dir / f"run_{run_id:02d}" / f"sintetico_{model_name.lower()}.csv"
                if csv_path.exists():
                    df_syn = pd.read_csv(csv_path)
                    source = f"training (fallback, {len(df_syn)} samples)"
        else:
            csv_path = base_dir / f"run_{run_id:02d}" / f"sintetico_{model_name.lower()}.csv"
            if csv_path.exists():
                df_syn = pd.read_csv(csv_path)
                source = f"training ({len(df_syn)} samples)"

        if df_syn is not None:
            available_cols = [c for c in CONTINUOUS_COLS if c in df_syn.columns]
            df_syn = df_syn[available_cols]
            synth_dict[model_name] = df_syn
            print(f"  {model_name:10s}: {source} | PCS={run_data['PCS']:.4f}")
        else:
            print(f"  {model_name:10s}: No synthetic data found for run {run_id}")

    print("=" * 70)
    return synth_dict


def load_real_data() -> pd.DataFrame:
    """Carrega os dados reais."""
    csv_path = os.path.join(FOLDER_DATA, 'Tabela_clean_radionuclideus.csv')
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Real data not found: {csv_path}")

    df = pd.read_csv(csv_path)

    # Remove colunas categóricas
    categorical_cols = ['Material', 'Samples']
    cols_to_remove = [c for c in categorical_cols if c in df.columns]
    if cols_to_remove:
        df = df.drop(columns=cols_to_remove)

    return df[CONTINUOUS_COLS]


def main():
    """Função principal."""

    print("\n" + "=" * 70)
    print("  REPRESENTATIVE RUN PLOTS GENERATOR")
    print("  Method: Hierarchical (PCS ≥ μ-σ → Closest to median MMD²)")
    print("=" * 70)
    print(f"  Input directory: {BASE_OUTPUT_DIR}")
    print(f"  Output directory: {PLOTS_OUTPUT_DIR}")
    print("=" * 70)

    # Cria diretório de saída
    PLOTS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ============================================================
    # 1. CARREGAR DADOS REAIS
    # ============================================================
    print("\n[STEP 1] Loading real data...")
    df_real = load_real_data()
    print(f"  Real data: {df_real.shape[0]} samples × {df_real.shape[1]} columns")

    # ============================================================
    # 2. CARREGAR MÉTRICAS DE TODAS AS RUNS
    # ============================================================
    print("\n[STEP 2] Loading metrics from all runs...")
    all_runs = load_all_metrics(BASE_OUTPUT_DIR)

    for model, runs in all_runs.items():
        print(f"  {model}: {len(runs)} runs loaded")

    # ============================================================
    # 3. SELECIONAR REPRESENTATIVE RUNS
    # ============================================================
    print("\n[STEP 3] Selecting representative runs...")
    representative = select_representative_for_all_models(all_runs)

    # ============================================================
    # 4. CARREGAR DADOS SINTÉTICOS DOS RUNS REPRESENTATIVOS
    # ============================================================
    print("\n[STEP 4] Loading synthetic data from representative runs...")
    synth_dict = load_representative_synthetic_data(
        representative,
        BASE_OUTPUT_DIR,
        inference_dir=INFERENCE_DATA_DIR if USE_INFERENCE else None,
        use_inference=USE_INFERENCE
    )

    # ============================================================
    # ============================================================
    # 5. GERAR VISUALIZAÇÕES
    # ============================================================
    print("\n[STEP 5] Generating plots with representative runs...")

    # ============================================================
    # CORREÇÃO: Sobrescreve o OUTPUT_DIR do módulo plots_V2
    # ============================================================
    import plots_V2
    plots_V2.OUTPUT_DIR = PLOTS_OUTPUT_DIR  # ← FORÇA O DIRETÓRIO CORRETO
    print(f"  Output directory set to: {plots_V2.OUTPUT_DIR}")

    try:
        # Plots básicos de distribuição
        print("\n  Generating histograms...")
        plot_histogramas_publication(df_real, synth_dict)

        print("\n  Generating violin plots...")
        plot_violin_publication(df_real, synth_dict)

        print("\n  Generating correlation heatmaps...")
        plot_correlation_diff_publication(df_real, synth_dict)

        print("\n  Generating PCA plots...")
        plot_pca_publication(df_real, synth_dict)

        print("\n  Generating physical scatter plots...")
        plot_scatter_balanced_publication(df_real, synth_dict)

        print("\n  Generating UNSCEAR index plots...")
        plot_unscear_publication(df_real, synth_dict)

        print("\n  Generating pairplot...")
        plot_pairplot_balanced_publication(df_real, synth_dict)

        print("\n  Generating correlation scatter...")
        plot_correlation_scatter(df_real, synth_dict)

        # ============================================================
        # CORREÇÃO: Constrói all_results com a chave 'model'
        # ============================================================
        print("\n  Preparing metrics for plots...")
        all_results = []
        for model_name, rep_info in representative.items():
            if rep_info is not None:
                run_data = rep_info['run_data'].copy()
                run_data['model'] = model_name  # ← Adiciona a chave 'model'
                all_results.append(run_data)

        print(f"  Metrics prepared for models: {[r['model'] for r in all_results]}")

        #   DEBBUG de KS:

        print("\n" + "=" * 70)
        print("  DEBUG: KS DATA CHECK")
        print("=" * 70)

        for r in all_results:
            print(f"\nModel: {r.get('model', 'Unknown')}")
            print(f"  ks_mean: {r.get('ks_mean', 'N/A')}")
            print(f"  ks dict: {r.get('ks', {})}")
            if r.get('ks'):
                for var, val in r['ks'].items():
                    print(f"    {var}: D={val.get('D', 'N/A')}")
            else:
                print(f"  ⚠️ No KS data found! Check load_all_metrics function.")


        print("\n  Generating KS heatmap...")
        plot_ks_heatmap(all_results, df_real, synth_dict)

        print("\n  Generating PCE bars...")
        plot_pce_bars_log(all_results)

        print("\n  Generating GPCI/PCS bars...")
        plot_gpci_pcs(all_results)

        print("\n  Generating metrics grouped...")
        plot_metrics_grouped_publication(all_results)

        # Salva tabela de métricas
        save_metrics_publication(all_results)

        print("\n  All plots generated successfully!")

    except Exception as e:
        print(f"\n  [ERROR] Plot generation failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    # ============================================================
    # 6. SALVAR RESUMO DOS RUNS REPRESENTATIVOS
    # ============================================================
    print("\n[STEP 6] Saving representative runs summary...")

    summary = {}
    for model_name, rep_info in representative.items():
        if rep_info is not None:
            summary[model_name] = {
                "run_id": rep_info['run_id'],
                "PCS": rep_info['run_data']['PCS'],
                "MMD²": rep_info['run_data']['mmd'],
                "GPCI": rep_info['run_data']['GPCI'],
                "selection_stats": rep_info['stats']
            }

    summary_path = PLOTS_OUTPUT_DIR / "representative_runs_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  Summary saved to: {summary_path}")

    # ============================================================
    # 7. FINALIZAR
    # ============================================================
    print("\n" + "=" * 70)
    print("  REPRESENTATIVE RUN PLOTS COMPLETED")
    print("=" * 70)
    print(f"  Output directory: {PLOTS_OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()