#!/usr/bin/env python
"""
Calcula o Conditioning Premium (CP) após executar Grupo A e Grupo B.
Uso: python compute_conditioning_premium.py --output_dir outputs/
"""

import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path


def load_best_pcs(output_dir, group_name):
    """Carrega o melhor PCS de cada modelo no grupo."""
    pcs_values = []

    if group_name == "A":
        models = ["CTGAN", "TVAE", "WGAN-GP"]
    else:
        models = ["CTGAN", "CopulaGAN", "CTAB-GAN+"]  # Ajuste conforme Grupo B

    for model in models:
        # Procura pelos CSVs de métricas
        csv_pattern = f"*{model.lower()}*/metricas.csv"
        # Ou: output_dir / group_name / run_*/metricas.csv

        # Implementação simplificada - ajuste conforme sua estrutura
        csv_files = list(output_dir.glob(f"**/{model}_*.csv"))
        if csv_files:
            df = pd.read_csv(csv_files[0])
            if "PCS" in df.columns:
                pcs_values.extend(df["PCS"].dropna().values)

    return np.mean(pcs_values) if pcs_values else np.nan


def compute_conditioning_premium(pcs_a, pcs_b):
    """[M-9] CP = (PCS_B - PCS_A) / PCS_A"""
    if np.isnan(pcs_a) or abs(pcs_a) < 1e-9:
        return np.nan
    return (pcs_b - pcs_a) / pcs_a


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=Path, required=True,
                        help="Diretório com outputs do Grupo A e Grupo B")
    parser.add_argument("--pcs_a", type=float, default=None,
                        help="PCS médio do Grupo A (opcional, se não fornecido, carrega dos arquivos)")
    parser.add_argument("--pcs_b", type=float, default=None,
                        help="PCS médio do Grupo B (opcional)")
    args = parser.parse_args()

    if args.pcs_a is None:
        pcs_a = load_best_pcs(args.output_dir / "grupo_A", "A")
        print(f"PCS_Grupo_A (carregado) = {pcs_a:.6f}")
    else:
        pcs_a = args.pcs_a

    if args.pcs_b is None:
        pcs_b = load_best_pcs(args.output_dir / "grupo_B", "B")
        print(f"PCS_Grupo_B (carregado) = {pcs_b:.6f}")
    else:
        pcs_b = args.pcs_b

    cp = compute_conditioning_premium(pcs_a, pcs_b)

    print("\n" + "=" * 60)
    print("[M-9] CONDITIONING PREMIUM")
    print(f"  PCS_Group_A = {pcs_a:.6f}")
    print(f"  PCS_Group_B = {pcs_b:.6f}")
    print(f"  CP = (PCS_B - PCS_A) / PCS_A = {cp:.6f}")
    if cp > 0:
        print(f"  → CP > 0: Condicionamento MELHORA a fidelidade física em {cp * 100:.1f}%")
    elif cp < 0:
        print(f"  → CP < 0: Conditioning penalty — labels prejudicam o modelo em {abs(cp) * 100:.1f}%")
    else:
        print("  → CP ≈ 0: Nenhum ganho do condicionamento")
    print("=" * 60)

    # Salva resultado
    result = {
        "PCS_Group_A": pcs_a,
        "PCS_Group_B": pcs_b,
        "Conditioning_Premium": cp,
        "interpretation": "positive" if cp > 0 else ("negative" if cp < 0 else "neutral")
    }

    output_path = args.output_dir / "conditioning_premium.json"
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nResultado salvo em: {output_path}")


if __name__ == "__main__":
    main()

