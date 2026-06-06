"""
Seleção de Runs Representativos para Dados Sintéticos
====================================================

Objetivo: Selecionar o run mais representativo para cada modelo generativo
(CTGAN, TVAE, WGAN-GP) usando critério hierárquico:

1. Filtro de qualidade mínima: PCS ≥ percentil 30 (robusto para n=109)
2. Representatividade: MMD² mais próximo da mediana dos runs filtrados
3. Desempate: maior PCS

Dataset real: 109 amostras de concentrações de radionuclídeos (²²⁶Ra, ²³²Th, ⁴⁰K)
e índices radiológicos (Raeq, IG, IA, IB)

Princípios de reprodutibilidade:
- Seleção é bivariada (PCS + MMD²); demais métricas são para diagnóstico
- Fonte dos dados (inference vs training) é rastreada e consistente
- KS retorna apenas valor D (sem p-value falso)
- Todos os hiperparâmetros são salvos no JSON de saída
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from datetime import datetime

# Adiciona diretório atual ao path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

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
    OUTPUT_DIR as PLOTS_V2_OUTPUT_DIR
)

# ============================================================
# CONFIGURAÇÕES GLOBAIS
# ============================================================

FOLDER_DATA = '/home/laasc/NancyB_linux/testes_gan/Data/'
FOLDER_RESULTS = '/home/laasc/NancyB_linux/testes_gan/script_group_A/'
BASE_OUTPUT_DIR = Path(FOLDER_RESULTS) / 'outputs_grupo_A_2'
INFERENCE_DATA_DIR = BASE_OUTPUT_DIR / 'inference_500'
PLOTS_OUTPUT_DIR = BASE_OUTPUT_DIR / 'PLOTS_REPRESENTATIVE_RUNS'

USE_INFERENCE = True
N_REAL_SAMPLES = 109
PCS_THRESHOLD_PERCENTILE = 30
VALIDATION_Z_THRESHOLD = 2.0
MAX_MISSING_COLUMNS_PCT = 20.0

MODELS = ['CTGAN', 'TVAE', 'WGAN-GP']
REQUIRED_METRICS_COLS = ['PCS', 'MMD²', 'GPCI']
VALIDATION_METRICS = ['GPCI', 'frob_corr', 'tstr_r2', 'ks_pass_pct']
CRITICAL_METRICS = ['tstr_r2', 'trts_r2', 'frob_corr', 'Δ(Ra/Th)_%']


# ============================================================
# FUNÇÕES DE SELEÇÃO DO RUN REPRESENTATIVO
# ============================================================

def select_representative_run(runs: List[dict]) -> Tuple[int, dict, dict]:
    """Seleciona o run representativo usando critério hierárquico robusto."""
    if not runs:
        raise ValueError("Lista de runs vazia")
    
    # Remove runs com métricas inválidas
    valid_runs = []
    n_nan_pcs = 0
    n_nan_mmd = 0
    
    for r in runs:
        pcs_valid = r.get('PCS') is not None and not np.isnan(r.get('PCS'))
        mmd_valid = r.get('mmd') is not None and not np.isnan(r.get('mmd'))
        
        if pcs_valid and mmd_valid:
            valid_runs.append(r)
        else:
            if not pcs_valid:
                n_nan_pcs += 1
            if not mmd_valid:
                n_nan_mmd += 1
    
    if len(valid_runs) < 2:
        raise ValueError(f"Apenas {len(valid_runs)} runs válidos (mínimo 2)")
    
    if n_nan_pcs > 0 or n_nan_mmd > 0:
        print(f"       (Descartados: {n_nan_pcs} com PCS NaN, {n_nan_mmd} com MMD² NaN)")
    
    pcs_values = np.array([r['PCS'] for r in valid_runs])
    mmd_values = np.array([r['mmd'] for r in valid_runs])
    
    assert len(pcs_values) == len(mmd_values), "Inconsistent array lengths"
    
    # PASSO 1: Filtro de qualidade mínima (PCS)
    pcs_threshold = np.percentile(pcs_values, PCS_THRESHOLD_PERCENTILE)
    
    filtered_indices = np.where(pcs_values >= pcs_threshold)[0]
    filtered_runs = [valid_runs[i] for i in filtered_indices]
    filtered_mmd = mmd_values[filtered_indices]
    
    pcs_filter_fallback = False
    if len(filtered_runs) == 0:
        filtered_runs = valid_runs
        filtered_mmd = mmd_values
        pcs_filter_fallback = True
        print(f"Fallback: no run above percentile {PCS_THRESHOLD_PERCENTILE}, using all runs")
    
    # PASSO 2: Representatividade (MMD² mais próximo da mediana)
    median_mmd = np.median(filtered_mmd)
    mmd_distances = np.abs(filtered_mmd - median_mmd)
    min_distance = np.min(mmd_distances)
    
    candidates_idx = np.where(np.isclose(mmd_distances, min_distance, rtol=1e-8, atol=1e-10))[0]
    candidates = [filtered_runs[i] for i in candidates_idx]
    
    # PASSO 3: Desempate (maior PCS)
    best_run = max(candidates, key=lambda x: x['PCS'])
    
    # Encontra índice original usando identificador único
    original_idx = None
    for i, r in enumerate(runs):
        if r['run_id'] == best_run['run_id'] and r['model'] == best_run['model']:
            original_idx = i
            break
    
    if original_idx is None:
        raise ValueError("Could not find best_run in original runs list")
    
    stats = {
        "n_runs_total": len(runs),
        "n_runs_valid": len(valid_runs),
        "n_runs_filtered": len(filtered_runs),
        "n_nan_pcs": n_nan_pcs,
        "n_nan_mmd": n_nan_mmd,
        "pcs_threshold_percentile": PCS_THRESHOLD_PERCENTILE,
        "pcs_threshold": float(pcs_threshold) if not pcs_filter_fallback else None,
        "pcs_filter_fallback": pcs_filter_fallback,
        "pcs_values": pcs_values.tolist(),
        "median_mmd": float(median_mmd),
        "mmd_distances": mmd_distances.tolist(),
        "n_candidates": len(candidates),
        "method": f"hierarchical_pcs_p{PCS_THRESHOLD_PERCENTILE}_mmd_median"
    }
    
    return original_idx, best_run, stats


def validate_representative_run(
    selected_run: dict, 
    all_runs: List[dict],
    validation_metrics: List[str] = None
) -> Tuple[bool, dict]:
    """
    Valida se o run selecionado não é outlier em outras métricas.
    
    Usa Median Absolute Deviation (MAD) para robustez estatística.
    Critério de outlier: |z| > VALIDATION_Z_THRESHOLD (heurística exploratória)
    """
    if validation_metrics is None:
        validation_metrics = VALIDATION_METRICS
    
    validation_results = {}
    
    for metric in validation_metrics:
        values = []
        for r in all_runs:
            val = r.get(metric)
            if val is not None and not np.isnan(val):
                values.append(val)
        
        if len(values) < 2:
            validation_results[metric] = {
                "status": "insufficient_data",
                "n_values": len(values)
            }
            continue
        
        median_val = np.median(values)
        mad_val = np.median(np.abs(np.array(values) - median_val))
        
        selected_val = selected_run.get(metric)
        
        if selected_val is None or np.isnan(selected_val):
            validation_results[metric] = {
                "status": "missing_value",
                "median": float(median_val),
                "warning": f"Missing {metric} for run {selected_run['run_id']}"
            }
            print(f" Validation: missing {metric} for run {selected_run['run_id']}")
            continue
        
        if mad_val > 0:
            z_score = abs(selected_val - median_val) / mad_val
        else:
            z_score = 0.0
        
        is_outlier = z_score > VALIDATION_Z_THRESHOLD
        
        validation_results[metric] = {
            "value": float(selected_val),
            "median": float(median_val),
            "mad": float(mad_val),
            "z_score": float(z_score),
            "is_outlier": is_outlier,
            "status": "ok"
        }
    
    # Verifica se houve validação efetiva
    has_valid_validation = any(v.get('status') == 'ok' for v in validation_results.values())
    
    if not has_valid_validation:
        is_valid = False
        missing_metrics = [m for m in validation_metrics 
                          if validation_results.get(m, {}).get('status') != 'ok']
        validation_results['_global_status'] = 'insufficient_validation_data'
        print(f" Validation: insufficient data for metrics: {missing_metrics}")
    else:
        is_valid = not any(v.get('is_outlier', False) for v in validation_results.values())
        validation_results['_global_status'] = 'validated' if is_valid else 'has_outliers'
    
    return is_valid, validation_results


def select_representative_for_all_models(all_runs: Dict[str, List[dict]]) -> Dict[str, Optional[dict]]:
    """Seleciona o run representativo para cada modelo."""
    representative = {}
    
    print("\n" + "=" * 70)
    print("  SELECTING REPRESENTATIVE RUNS")
    print(f"  Method: PCS ≥ percentile({PCS_THRESHOLD_PERCENTILE}) → Closest to median MMD²")
    print("=" * 70)
    
    for model_name in MODELS:
        runs = all_runs.get(model_name, [])
        
        if not runs:
            print(f" {model_name:10s}: No runs available")
            representative[model_name] = None
            continue
        
        try:
            idx, best_run, stats = select_representative_run(runs)
            is_valid, validation = validate_representative_run(best_run, runs)
            
            representative[model_name] = {
                "run_id": best_run['run_id'],
                "run_data": best_run,
                "selection_stats": stats,
                "validation": validation,
                "is_validated": is_valid
            }
            
            # Formatação condicional da mensagem de log
            if stats.get("pcs_filter_fallback", False):
                pcs_info = f"PCS={best_run['PCS']:.4f} (fallback: no PCS filter)"
            else:
                pcs_info = f"PCS={best_run['PCS']:.4f} (≥{stats['pcs_threshold']:.4f})"
            
            status = "✓" if is_valid else "Cuidado"
            print(f"  {status} {model_name:10s}: Run {best_run['run_id']:2d} | "
                  f"{pcs_info} | MMD²={best_run['mmd']:.6f} (median={stats['median_mmd']:.6f})")
            
            if not is_valid and validation.get('_global_status') == 'has_outliers':
                outliers = [m for m, v in validation.items() 
                           if isinstance(v, dict) and v.get('is_outlier')]
                if outliers:
                    print(f"  Validation: outlier(s) in {outliers} (diagnostic only)")
            
        except Exception as e:
            print(f"{model_name:10s}: {e}")
            representative[model_name] = None
    
    print("=" * 70)
    return representative


# ============================================================
# FUNÇÕES DE CARREGAMENTO DE DADOS
# ============================================================

def load_ks_values_from_row(row: pd.Series) -> Dict[str, dict]:
    """Extrai valores KS por variável de uma linha do CSV."""
    ks_dict = {}
    
    for col in CONTINUOUS_COLS:
        ks_value = None
        for pattern in [f"KS({col})", f"{col}_KS", f"KS_{col}"]:
            if pattern in row.index:
                val = row[pattern]
                if not pd.isna(val):
                    ks_value = float(val)
                    break
        
        if ks_value is not None:
            ks_dict[col] = {"D": ks_value}
    
    return ks_dict


def validate_model_column(df: pd.DataFrame, file_path: Path) -> None:
    """Valida se a coluna 'Modelo' existe no DataFrame."""
    if 'Modelo' not in df.columns:
        raise ValueError(f"Column 'Modelo' not found in {file_path}")


def validate_metrics_columns(df: pd.DataFrame, file_path: Path) -> None:
    """Valida se as colunas obrigatórias existem no DataFrame."""
    missing_cols = [col for col in REQUIRED_METRICS_COLS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Required columns missing in {file_path}: {missing_cols}\n"
            f"Available columns: {list(df.columns)}"
        )


def validate_critical_metrics(df: pd.DataFrame, file_path: Path) -> None:
    """Verifica se métricas críticas estão todas NaN."""
    for metric in CRITICAL_METRICS:
        if metric in df.columns:
            if df[metric].isna().all():
                print(f" Warning in {file_path.name}: metric '{metric}' is all NaN")
        else:
            print(f"   Warning in {file_path.name}: column '{metric}' not found")


def validate_no_duplicate_entries(df: pd.DataFrame, file_path: Path) -> None:
    """Valida que não há entradas duplicadas para o mesmo modelo."""
    if 'Modelo' in df.columns:
        duplicates = df['Modelo'].value_counts()
        duplicates = duplicates[duplicates > 1]
        if not duplicates.empty:
            print(f"   Warning in {file_path.name}: duplicate entries for models: {dict(duplicates)}")


def validate_real_data_columns(df: pd.DataFrame) -> None:
    """Valida se os dados reais têm as colunas contínuas esperadas."""
    available_cols = [c for c in CONTINUOUS_COLS if c in df.columns]
    missing_cols = set(CONTINUOUS_COLS) - set(available_cols)
    
    if missing_cols:
        missing_pct = len(missing_cols) / len(CONTINUOUS_COLS) * 100
        print(f" Real data: missing {len(missing_cols)} columns ({missing_pct:.1f}%)")
        print(f"     Missing: {missing_cols}")
        
        if missing_pct > MAX_MISSING_COLUMNS_PCT:
            raise ValueError(
                f"Real data missing {len(missing_cols)} columns ({missing_pct:.1f}%), "
                f"exceeds threshold of {MAX_MISSING_COLUMNS_PCT}%. "
                f"Missing: {missing_cols}"
            )


def load_all_metrics(base_dir: Path) -> Dict[str, List[dict]]:
    """Carrega métricas de todas as runs de todos os modelos."""
    all_runs = {model: [] for model in MODELS}
    
    print("\n" + "=" * 70)
    print("  LOADING METRICS FROM ALL RUNS")
    print(f"  Required columns: {REQUIRED_METRICS_COLS}")
    print("=" * 70)
    
    for run_dir in sorted(base_dir.glob("run_*")):
        if not run_dir.is_dir():
            continue
        
        run_id = int(run_dir.name.split("_")[1])
        metrics_path = run_dir / "metricas.csv"
        
        if not metrics_path.exists():
            print(f" Run {run_id:02d}: metricas.csv not found")
            continue
        
        df = pd.read_csv(metrics_path)
        
        try:
            validate_model_column(df, metrics_path)
            validate_metrics_columns(df, metrics_path)
            validate_no_duplicate_entries(df, metrics_path)
            validate_critical_metrics(df, metrics_path)
        except ValueError as e:
            print(f" Run {run_id:02d}: {e}")
            continue
        
        print(f" Run {run_id:02d}: {len(df)} model entries")
        
        for _, row in df.iterrows():
            model = row['Modelo']
            if model not in MODELS:
                continue
            
            ks_dict = load_ks_values_from_row(row)
            ks_mean = float(row.get('KS_médio', np.nan)) if not pd.isna(row.get('KS_médio')) else np.nan
            
            run_data = {
                'run_id': run_id,
                'model': model,
                'PCS': float(row['PCS']),
                'mmd': float(row['MMD²']),
                'GPCI': float(row['GPCI']),
                'ks_mean': ks_mean,
                'ks_pass_pct': float(row.get('KS_pass_%', np.nan)) if not pd.isna(row.get('KS_pass_%')) else np.nan,
                'w1_mean': float(row.get('W1_médio', np.nan)) if not pd.isna(row.get('W1_médio')) else np.nan,
                'frob_corr': float(row.get('Frob(ΔCorr)', np.nan)) if not pd.isna(row.get('Frob(ΔCorr)')) else np.nan,
                'r2_corr': float(row.get('R²(Corr)', np.nan)) if not pd.isna(row.get('R²(Corr)')) else np.nan,
                'tstr_r2': float(row.get('TSTR_R²(IG)', np.nan)) if not pd.isna(row.get('TSTR_R²(IG)')) else np.nan,
                'tstr_rmse': float(row.get('TSTR_RMSE(IG)', np.nan)) if not pd.isna(row.get('TSTR_RMSE(IG)')) else np.nan,
                'trts_r2': float(row.get('TRTS_R²(IG)', np.nan)) if not pd.isna(row.get('TRTS_R²(IG)')) else np.nan,
                'discriminator_auc': float(row.get('Disc_AUC', np.nan)) if not pd.isna(row.get('Disc_AUC')) else np.nan,
                'ratio_RaTh_delta_pct': float(row.get('Δ(Ra/Th)_%', np.nan)) if not pd.isna(row.get('Δ(Ra/Th)_%')) else np.nan,
                'corr_IG_Raeq_delta': float(row.get('Δρ(IG,Raeq)', np.nan)) if not pd.isna(row.get('Δρ(IG,Raeq)')) else np.nan,
                'PCE_Raeq': float(row.get('PCE_Raeq', np.nan)) if not pd.isna(row.get('PCE_Raeq')) else np.nan,
                'nPCE_Raeq': float(row.get('nPCE_Raeq', np.nan)) if not pd.isna(row.get('nPCE_Raeq')) else np.nan,
                'PCE_Theq': float(row.get('PCE_Theq', np.nan)) if not pd.isna(row.get('PCE_Theq')) else np.nan,
                'nPCE_Theq': float(row.get('nPCE_Theq', np.nan)) if not pd.isna(row.get('nPCE_Theq')) else np.nan,
                'PCE_Keq': float(row.get('PCE_Keq', np.nan)) if not pd.isna(row.get('PCE_Keq')) else np.nan,
                'nPCE_Keq': float(row.get('nPCE_Keq', np.nan)) if not pd.isna(row.get('nPCE_Keq')) else np.nan,
                'PCE_IG': float(row.get('PCE_IG', np.nan)) if not pd.isna(row.get('PCE_IG')) else np.nan,
                'nPCE_IG': float(row.get('nPCE_IG', np.nan)) if not pd.isna(row.get('nPCE_IG')) else np.nan,
                'PCE_IA': float(row.get('PCE_IA', np.nan)) if not pd.isna(row.get('PCE_IA')) else np.nan,
                'nPCE_IA': float(row.get('nPCE_IA', np.nan)) if not pd.isna(row.get('nPCE_IA')) else np.nan,
                'PCE_IB': float(row.get('PCE_IB', np.nan)) if not pd.isna(row.get('PCE_IB')) else np.nan,
                'nPCE_IB': float(row.get('nPCE_IB', np.nan)) if not pd.isna(row.get('nPCE_IB')) else np.nan,
                'ks': ks_dict
            }
            
            if ks_dict:
                print(f"      {model}: loaded {len(ks_dict)} KS variables (D only)")
            elif not np.isnan(ks_mean):
                print(f"      {model}: no per-variable KS; ks_mean={ks_mean:.4f} (aggregate only)")
            else:
                print(f"  {model}: no KS data available")
            
            all_runs[model].append(run_data)
    
    print("\n" + "-" * 70)
    for model in MODELS:
        n_runs = len(all_runs[model])
        print(f"  {model:10s}: {n_runs} runs loaded")
    print("=" * 70)
    
    return all_runs


def load_real_data() -> pd.DataFrame:
    """Carrega e valida os dados reais de radionuclídeos."""
    csv_path = os.path.join(FOLDER_DATA, 'Tabela_clean_radionuclideus.csv')
    
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Real data not found: {csv_path}")
    
    df = pd.read_csv(csv_path)
    
    categorical_cols = ['Material', 'Samples']
    cols_to_remove = [c for c in categorical_cols if c in df.columns]
    if cols_to_remove:
        df = df.drop(columns=cols_to_remove)
    
    validate_real_data_columns(df)
    available_cols = [c for c in CONTINUOUS_COLS if c in df.columns]
    
    return df[available_cols]


def load_representative_synthetic_data_strict(
    representative: Dict[str, Optional[dict]],
    base_dir: Path,
    inference_dir: Optional[Path] = None,
    use_inference: bool = True,
    require_consistency: bool = True
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, dict]]:
    """Carrega dados sintéticos com rastreabilidade e modo estrito."""
    synth_dict = {}
    source_dict = {}
    missing_models = []
    
    print("\n" + "=" * 70)
    print("  LOADING REPRESENTATIVE RUN SYNTHETIC DATA")
    
    if use_inference and inference_dir:
        print(f" Source: inference (500 samples) - STRICT MODE")
        print(f" Directory: {inference_dir}")
    else:
        print(f" Source: training data")
    print("=" * 70)
    
    for model_name, rep_info in representative.items():
        if rep_info is None:
            continue
        
        run_id = rep_info['run_id']
        df_syn = None
        source_info = None
        
        if use_inference and inference_dir:
            std_filename = f"sintetico_{model_name.lower()}_500amostras.csv"
            csv_path = inference_dir / std_filename
            
            if csv_path.exists():
                df_syn = pd.read_csv(csv_path)
                source_info = {
                    "type": "inference",
                    "n_samples": len(df_syn),
                    "filename": std_filename,
                    "is_fallback": False
                }
            else:
                alt_filename = f"sintetico_{model_name.lower()}.csv"
                alt_path = inference_dir / alt_filename
                if alt_path.exists():
                    df_syn = pd.read_csv(alt_path)
                    source_info = {
                        "type": "inference",
                        "n_samples": len(df_syn),
                        "filename": alt_filename,
                        "is_fallback": True
                    }
                else:
                    missing_models.append(model_name)
                    print(f" {model_name:10s}: Inference file not found: {std_filename}")
                    continue
        
        if df_syn is None and not use_inference:
            train_path = base_dir / f"run_{run_id:02d}" / f"sintetico_{model_name.lower()}.csv"
            if train_path.exists():
                df_syn = pd.read_csv(train_path)
                source_info = {
                    "type": "training",
                    "n_samples": len(df_syn),
                    "filename": train_path.name,
                    "is_fallback": False
                }
            else:
                missing_models.append(model_name)
                print(f" {model_name:10s}: Training file not found: {train_path}")
                continue
        
        if df_syn is not None:
            available_cols = [c for c in CONTINUOUS_COLS if c in df_syn.columns]
            missing_cols = set(CONTINUOUS_COLS) - set(available_cols)
            
            if missing_cols:
                missing_pct = len(missing_cols) / len(CONTINUOUS_COLS) * 100
                print(f" {model_name:10s}: Missing {len(missing_cols)} columns ({missing_pct:.1f}%)")
                if missing_pct <= MAX_MISSING_COLUMNS_PCT:
                    print(f"     Missing: {missing_cols}")
                
                if missing_pct > MAX_MISSING_COLUMNS_PCT:
                    raise ValueError(
                        f"{model_name}: Missing {len(missing_cols)} columns ({missing_pct:.1f}%), "
                        f"exceeds threshold of {MAX_MISSING_COLUMNS_PCT}%. "
                        f"Missing: {missing_cols}"
                    )
            
            df_syn = df_syn[available_cols]
            synth_dict[model_name] = df_syn
            source_dict[model_name] = source_info
            
            pcs_value = rep_info['run_data'].get('PCS', np.nan)
            source_desc = f"{source_info['type']} ({source_info['n_samples']} samples)"
            print(f" {model_name:10s}: {source_desc} | PCS={pcs_value:.4f}")
    
    if require_consistency and use_inference and missing_models:
        raise FileNotFoundError(
            f"STRICT MODE: Missing inference data for models: {missing_models}\n"
            f"To ensure fair comparison between models, please ensure all models have "
            f"inference files (500 samples) or set USE_INFERENCE=False"
        )
    
    print("=" * 70)
    return synth_dict, source_dict


# ============================================================
# FUNÇÕES DE PLOTAGEM E EXPORTAÇÃO
# ============================================================

_original_plots_output_dir = None


def setup_plots_output_dir() -> Path:
    """Cria e configura o diretório de saída para os plots."""
    global _original_plots_output_dir
    
    PLOTS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _original_plots_output_dir = PLOTS_V2_OUTPUT_DIR
    
    import plots_V2
    plots_V2.OUTPUT_DIR = PLOTS_OUTPUT_DIR
    
    return PLOTS_OUTPUT_DIR


def restore_plots_output_dir() -> None:
    """Restaura o OUTPUT_DIR original do módulo plots_V2."""
    import plots_V2
    if _original_plots_output_dir is not None:
        plots_V2.OUTPUT_DIR = _original_plots_output_dir


def save_representative_summary(
    representative: Dict[str, Optional[dict]], 
    source_dict: Dict[str, dict],
    output_dir: Path
) -> None:
    """Salva um resumo JSON dos runs representativos selecionados."""
    # Verifica consistência
    for model_name in representative:
        if representative[model_name] is not None and model_name not in source_dict:
            raise ValueError(
                f"Model {model_name} in representative but not in source_dict"
            )
    
    summary = {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "selection_method": f"hierarchical_pcs_p{PCS_THRESHOLD_PERCENTILE}_mmd_median",
            "pcs_threshold_percentile": PCS_THRESHOLD_PERCENTILE,
            "validation_z_threshold": VALIDATION_Z_THRESHOLD,
            "max_missing_columns_percent": MAX_MISSING_COLUMNS_PCT,
            "n_real_samples": N_REAL_SAMPLES,
            "use_inference": USE_INFERENCE,
            "selection_justification": (
                "Bivariate criterion (PCS + MMD²) for selection; "
                "other metrics are used for diagnostic validation only."
            ),
            "validation_note": (
                "Outlier detection is heuristic (|z| > 2.0 based on MAD). "
                "Runs flagged as is_validated=False are still included in analysis."
            )
        }
    }
    
    for model_name, rep_info in representative.items():
        if rep_info is not None:
            summary[model_name] = {
                "run_id": rep_info['run_id'],
                "data_source": source_dict.get(model_name, {"type": "unknown", "n_samples": None}),
                "PCS": rep_info['run_data']['PCS'],
                "MMD²": rep_info['run_data']['mmd'],
                "GPCI": rep_info['run_data']['GPCI'],
                "ks_pass_pct": rep_info['run_data']['ks_pass_pct'],
                "is_validated": rep_info['is_validated'],
                "validation_results": rep_info['validation'],
                "selection_stats": rep_info['selection_stats']
            }
    
    summary_path = output_dir / "representative_runs_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=float)
    
    print(f" Summary saved to: {summary_path}")


def prepare_metrics_for_plots(representative: Dict[str, Optional[dict]]) -> List[dict]:
    """Prepara a lista de métricas no formato esperado pelas funções de plotagem."""
    all_results = []
    for model_name, rep_info in representative.items():
        if rep_info is not None:
            run_data = rep_info['run_data'].copy()
            run_data['model'] = model_name
            all_results.append(run_data)
    return all_results


def print_final_summary(representative: Dict[str, Optional[dict]], source_dict: Dict[str, dict]) -> None:
    """Imprime resumo final formatado."""
    print("\n" + "=" * 70)
    print(" REPRESENTATIVE RUN SELECTION COMPLETED")
    print("=" * 70)
    print(f"  Output directory: {PLOTS_OUTPUT_DIR}")
    print(f"  Selection method: PCS ≥ p{PCS_THRESHOLD_PERCENTILE} → MMD² median")
    print(f"  Validation threshold: |z| > {VALIDATION_Z_THRESHOLD} (heuristic, diagnostic only)")
    print("\n  Selected runs:")
    
    for model in MODELS:
        rep = representative.get(model)
        if rep:
            source = source_dict.get(model, {})
            source_type = source.get('type', 'unknown')
            n_samples = source.get('n_samples', '?')
            status = "✓" if rep['is_validated'] else "⚠️"
            print(f"    {status} {model:10s}: Run {rep['run_id']:2d} | "
                  f"PCS={rep['run_data']['PCS']:.4f} | "
                  f"MMD²={rep['run_data']['mmd']:.6f} | "
                  f"Source: {source_type} ({n_samples} samples)")
            if not rep['is_validated']:
                print(f"             Note: Validation flagged potential issues (diagnostic only)")
        else:
            print(f"  {model:10s}: No representative run selected")
    
    print("=" * 70)


# ============================================================
# FUNÇÃO PRINCIPAL
# ============================================================

def main():
    """Pipeline principal de seleção e visualização."""
    
    print("\n" + "=" * 70)
    print("  REPRESENTATIVE RUN SELECTION PIPELINE")
    print("  Robust criteria for small dataset (n=109)")
    print("=" * 70)
    print(f"  Input directory: {BASE_OUTPUT_DIR}")
    print(f"  Output directory: {PLOTS_OUTPUT_DIR}")
    print(f"  Use inference data: {USE_INFERENCE}")
    print(f"  PCS threshold: percentile {PCS_THRESHOLD_PERCENTILE}")
    print(f"  Validation z-threshold: {VALIDATION_Z_THRESHOLD} (heuristic)")
    print("=" * 70)
    
    # Setup
    output_dir = setup_plots_output_dir()
    
    try:
        # STEP 1: Carregar dados reais
        print("\n[STEP 1/6] Loading real data...")
        df_real = load_real_data()
        print(f"  Real data: {df_real.shape[0]} samples × {df_real.shape[1]} columns")
        print(f"     Variables: {list(df_real.columns)}")
        
        # STEP 2: Carregar métricas
        print("\n[STEP 2/6] Loading metrics from all runs...")
        all_runs = load_all_metrics(BASE_OUTPUT_DIR)
        
        # STEP 3: Selecionar runs representativos
        print("\n[STEP 3/6] Selecting representative runs...")
        representative = select_representative_for_all_models(all_runs)
        
        # STEP 4: Carregar dados sintéticos
        print("\n[STEP 4/6] Loading synthetic data (strict mode)...")
        inference_dir = INFERENCE_DATA_DIR if USE_INFERENCE else None
        synth_dict, source_dict = load_representative_synthetic_data_strict(
            representative, BASE_OUTPUT_DIR, inference_dir,
            use_inference=USE_INFERENCE, require_consistency=True
        )
        
        # STEP 5: Gerar visualizações
        print("\n[STEP 5/6] Generating plots...")
        
        if not synth_dict:
            print("  No synthetic data loaded. Exiting.")
            return
        
        print("\n  Generating histograms...")
        plot_histogramas_publication(df_real, synth_dict)
        
        print("\n Generating violin plots...")
        plot_violin_publication(df_real, synth_dict)
        
        print("\n  Generating correlation heatmaps...")
        plot_correlation_diff_publication(df_real, synth_dict)
        
        print("\n  Generating PCA plots...")
        plot_pca_publication(df_real, synth_dict)
        
        print("\n  Generating physical scatter plots...")
        plot_scatter_balanced_publication(df_real, synth_dict)
        
        print("\n   Generating UNSCEAR index plots...")
        plot_unscear_publication(df_real, synth_dict)
        
        print("\n  Generating pairplot...")
        plot_pairplot_balanced_publication(df_real, synth_dict)
        
        print("\n Generating correlation scatter...")
        plot_correlation_scatter(df_real, synth_dict)
        
        print("\n   Preparing metrics for plots...")
        all_results = prepare_metrics_for_plots(representative)
        
        print("\n Checking KS data for heatmap:")
        for r in all_results:
            n_ks = len(r.get('ks', {}))
            ks_mean = r.get('ks_mean', np.nan)
            if n_ks > 0:
                print(f"     {r['model']}: {n_ks} KS variables (D only)")
            elif not np.isnan(ks_mean):
                print(f"     {r['model']}: no per-variable KS; using ks_mean={ks_mean:.4f}")
            else:
                print(f"  {r['model']}: no KS data available")
        
        print("\n  📊 Generating KS heatmap...")
        plot_ks_heatmap(all_results, df_real, synth_dict)
        
        print("\n  Generating PCE bars...")
        plot_pce_bars_log(all_results)
        
        print("\n  Generating GPCI/PCS bars...")
        plot_gpci_pcs(all_results)
        
        print("\n  Generating metrics grouped...")
        plot_metrics_grouped_publication(all_results)
        
        print("\n Saving metrics table...")
        save_metrics_publication(all_results)
        
        print("\n  All plots generated successfully!")
        
        # STEP 6: Salvar resumo
        print("\n[STEP 6/6] Saving summary...")
        save_representative_summary(representative, source_dict, output_dir)
        
        print_final_summary(representative, source_dict)
        
    except FileNotFoundError as e:
        print(f"\n  FILE ERROR: {e}")
        print("\n  Possible solutions:")
        print("    1. Generate missing inference files for all models")
        print("    2. Set USE_INFERENCE = False to use training data")
        sys.exit(1)
    except Exception as e:
        print(f"\n  Pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        raise
    finally:
        restore_plots_output_dir()


if __name__ == "__main__":
    main()

