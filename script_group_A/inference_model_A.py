"""
Script de Inferência para Modelos Não Condicionais (CTGAN, TVAE, WGAN-GP)

Uso:
    python inference_models.py --model ctgan --n_samples 500
    python inference_models.py --model tvae --n_samples 1000 --output dados_sinteticos.csv
    python inference_models.py --model wgan --n_samples 500 --use_best
    python inference_models.py --model all --n_samples 500
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import joblib
from datetime import datetime
# ============================================================
# CONFIGURAÇÕES
# ============================================================

# Diretórios (ajuste conforme sua estrutura)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# CORRIGIDO: Path correto para os outputs do treinamento
PATH_COMPARE = os.path.join(SCRIPT_DIR, 'outputs_grupo_A_2', 'run_01')
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "inference")

os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_DIR = os.path.join(PATH_COMPARE, "modelos")

# Colunas contínuas (definido UMA única vez)
CONTINUOUS_COLS = ["226Ra", "232Th", "40K", "Raeq", "Theq", "Keq", "IG", "IA", "IB"]

print(f'[INFO] SCRIPT_DIR: {SCRIPT_DIR}')
print(f'[INFO] MODEL_DIR: {MODEL_DIR}')
print(f'[INFO] OUTPUT_DIR: {OUTPUT_DIR}')

# Verifica se o diretório existe
if not os.path.exists(MODEL_DIR):
    print(f"[ERRO] Diretório de modelos não encontrado: {MODEL_DIR}")
    print(f"[INFO] Conteúdo de {SCRIPT_DIR}:")
    for f in os.listdir(SCRIPT_DIR):
        print(f"  - {f}")
    sys.exit(1)

# Lista modelos disponíveis
print(f"[INFO] Modelos encontrados:")
for f in os.listdir(MODEL_DIR):
    if f.endswith('.pkl') or f.endswith('.pt'):
        print(f"  - {f}")


from sdv.single_table import TVAESynthesizer

# ============================================================
# DEFINIÇÃO DAS REDES DO WGAN-GP (mesmas do treinamento)
# ============================================================

class WGenerator(nn.Module):
    """Generator do WGAN-GP"""

    def __init__(self, latent_dim: int, out_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


# ============================================================
# FUNÇÕES DE INFERÊNCIA
# ============================================================

def load_ctgan_model(model_dir: str = MODEL_DIR):
    """
    Carrega o modelo CTGAN treinado.

    Args:
        model_dir: Diretório onde o modelo está salvo

    Returns:
        synth: objeto CTGANSynthesizer carregado
    """
    from sdv.single_table import CTGANSynthesizer

    model_path = os.path.join(model_dir, "ctgan.pkl")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Modelo CTGAN não encontrado: {model_path}")

    print(f"[INFO] Carregando CTGAN: {model_path}")
    synth = CTGANSynthesizer.load(model_path)
    print(f"[INFO] CTGAN carregado com sucesso!")

    return synth


def load_tvae_model(model_dir: str = MODEL_DIR):
    """
    Carrega o modelo TVAE treinado.

    Args:
        model_dir: Diretório onde o modelo está salvo

    Returns:
        synth: objeto TVAESynthesizer carregado
    """
    model_path = os.path.join(model_dir, "tvae.pkl")

    if not os.path.exists(model_path):
        # Tenta outros nomes
        alt_paths = [
            os.path.join(model_dir, "tvae_64.pkl"),
            os.path.join(model_dir, "tvae_128.pkl"),
            os.path.join(model_dir, "tvae_256.pkl"),
        ]
        for alt in alt_paths:
            if os.path.exists(alt):
                model_path = alt
                break
        else:
            raise FileNotFoundError(f"Modelo TVAE não encontrado em: {model_dir}")

    print(f"[INFO] Carregando TVAE: {model_path}")
    synth = TVAESynthesizer.load(model_path)
    print(f"[INFO] TVAE carregado com sucesso!")

    return synth

def load_wgan_model(model_dir: str = MODEL_DIR, use_best: bool = True):
    """
    Carrega o modelo WGAN-GP treinado.

    Args:
        model_dir: Diretório onde o modelo está salvo
        use_best: Se True, carrega o melhor checkpoint
                  Se False, tenta carregar o modelo final

    Returns:
        G: Generator model
        qt: QuantileTransformer
        metadata: dicionário com informações do modelo
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if use_best:
        model_path = os.path.join(model_dir, "wgan_gp_generator_best.pt")
        if not os.path.exists(model_path):
            print(f"[AVISO] Melhor checkpoint não encontrado: {model_path}")
            print(f"[INFO] Tentando modelo final...")
            model_path = os.path.join(model_dir, "wgan_gp_generator.pt")
    else:
        model_path = os.path.join(model_dir, "wgan_gp_generator.pt")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Modelo WGAN-GP não encontrado: {model_path}")

    print(f"[INFO] Carregando WGAN-GP: {model_path}")
    ckpt = torch.load(model_path, map_location="cpu")

    # Carrega QuantileTransformer
    qt_path = os.path.join(model_dir, "wgan_gp_qt.pkl")
    if not os.path.exists(qt_path):
        raise FileNotFoundError(f"QuantileTransformer não encontrado: {qt_path}")

    qt = joblib.load(qt_path)

    # Cria e carrega o Generator
    G = WGenerator(ckpt["latent_dim"], ckpt["data_dim"], ckpt["hidden"])
    G.load_state_dict(ckpt["state_dict"])
    G.to(device)
    G.eval()

    metadata = {
        "latent_dim": ckpt["latent_dim"],
        "hidden": ckpt["hidden"],
        "data_dim": ckpt["data_dim"],
        "best_mmd2_val": ckpt.get("best_mmd2_val", None),
        "best_check": ckpt.get("best_check", None),
        "sni_phi": ckpt.get("sni_phi", None),
        "sni_sigma": ckpt.get("sni_sigma", None),
        "device": device,
    }

    print(f"[INFO] WGAN-GP carregado com sucesso!")
    print(f"  - latent_dim: {metadata['latent_dim']}")
    print(f"  - hidden: {metadata['hidden']}")
    print(f"  - device: {metadata['device']}")
    if metadata['best_mmd2_val']:
        print(f"  - best MMD²_val: {metadata['best_mmd2_val']:.6f}")
    if metadata['sni_sigma']:
        print(f"  - SNI sigma: {metadata['sni_sigma']}")

    return G, qt, metadata

def generate_ctgan(synth, n_samples: int) -> pd.DataFrame:
    """
    Gera amostras sintéticas usando CTGAN.

    Args:
        synth: modelo CTGAN carregado
        n_samples: número de amostras a gerar

    Returns:
        df_syn: DataFrame com dados sintéticos
    """
    print(f"[INFO] Gerando {n_samples} amostras com CTGAN...")
    df_syn = synth.sample(num_rows=n_samples)

    # Garante que as colunas estão na ordem correta
    for col in CONTINUOUS_COLS:
        if col not in df_syn.columns:
            print(f"[AVISO] Coluna {col} não encontrada, adicionando com zeros")
            df_syn[col] = 0.0

    df_syn = df_syn[CONTINUOUS_COLS]

    # Garante valores não negativos (radionuclídeos não podem ser negativos)
    for col in df_syn.columns:
        df_syn[col] = np.clip(df_syn[col], 0, None)

    print(f"[INFO] Geradas {len(df_syn)} amostras")
    return df_syn
def generate_tvae(synth, n_samples: int) -> pd.DataFrame:
    """
    Gera amostras sintéticas usando TVAE.

    Args:
        synth: modelo TVAE carregado
        n_samples: número de amostras a gerar

    Returns:
        df_syn: DataFrame com dados sintéticos
    """
    print(f"[INFO] Gerando {n_samples} amostras com TVAE...")
    df_syn = synth.sample(num_rows=n_samples)

    # Garante que as colunas estão na ordem correta
    for col in CONTINUOUS_COLS:
        if col not in df_syn.columns:
            print(f"[AVISO] Coluna {col} não encontrada, adicionando com zeros")
            df_syn[col] = 0.0

    df_syn = df_syn[CONTINUOUS_COLS]

    # Garante valores não negativos
    for col in df_syn.columns:
        df_syn[col] = np.clip(df_syn[col], 0, None)

    print(f"[INFO] Geradas {len(df_syn)} amostras")
    return df_syn


def generate_wgan(G, qt, metadata, n_samples: int) -> pd.DataFrame:
    """
    Gera amostras sintéticas usando WGAN-GP.

    Args:
        G: Generator model carregado
        qt: QuantileTransformer para reverter normalização
        metadata: dicionário com informações do modelo
        n_samples: número de amostras a gerar

    Returns:
        df_syn: DataFrame com dados sintéticos
    """
    device = metadata["device"]
    latent_dim = metadata["latent_dim"]

    print(f"[INFO] Gerando {n_samples} amostras com WGAN-GP...")

    with torch.no_grad():
        z = torch.randn(n_samples, latent_dim, device=device)
        fake = G(z).cpu().numpy()

    # Reverte normalização
    recovered = qt.inverse_transform(fake)
    df_syn = pd.DataFrame(np.clip(recovered, 0.0, None), columns=CONTINUOUS_COLS)

    print(f"[INFO] Geradas {len(df_syn)} amostras")
    return df_syn

def inference(model_name: str, n_samples: int = 500, output_path: str = None,
              use_best: bool = True, model_dir: str = MODEL_DIR) -> pd.DataFrame:
    """
    Função principal de inferência.

    Args:
        model_name: Nome do modelo ("ctgan", "tvae", "wgan", "all")
        n_samples: Número de amostras a gerar
        output_path: Caminho para salvar o CSV (opcional)
        use_best: Para WGAN-GP, usar o melhor checkpoint (default True)
        model_dir: Diretório dos modelos

    Returns:
        df_syn: DataFrame com dados sintéticos (ou dict para "all")
    """

    print("\n" + "=" * 60)
    print("  INFERÊNCIA - MODELOS NÃO CONDICIONAIS")
    print("=" * 60)
    print(f"  Modelo: {model_name}")
    print(f"  Amostras: {n_samples}")
    print(f"  Data: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60 + "\n")

    # Define diretório de saída padrão se não fornecido
    if output_path is None:
        output_path = os.path.join(OUTPUT_DIR, f"sintetico_{model_name.lower()}_{n_samples}amostras.csv")
    else:
        # Garante que o diretório do output existe
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)

    if model_name.lower() == "ctgan":
        # CTGAN
        try:
            synth = load_ctgan_model(model_dir)
            df_syn = generate_ctgan(synth, n_samples)
        except ImportError as e:
            print(f"[ERRO] {e}")
            return None
        except Exception as e:
            print(f"[ERRO] CTGAN: {e}")
            return None

    elif model_name.lower() == "tvae":
        # TVAE
        try:
            synth = load_tvae_model(model_dir)
            df_syn = generate_tvae(synth, n_samples)
        except ImportError as e:
            print(f"[ERRO] {e}")
            return None
        except Exception as e:
            print(f"[ERRO] TVAE: {e}")
            return None

    elif model_name.lower() == "wgan":
        # WGAN-GP
        try:
            G, qt, metadata = load_wgan_model(model_dir, use_best=use_best)
            df_syn = generate_wgan(G, qt, metadata, n_samples)
        except Exception as e:
            print(f"[ERRO] WGAN-GP: {e}")
            return None

    elif model_name.lower() == "all":
        # Gera com todos os modelos
        results = {}

        try:
            print("\n--- CTGAN ---")
            synth = load_ctgan_model(model_dir)
            results["CTGAN"] = generate_ctgan(synth, n_samples)
        except Exception as e:
            print(f"  [ERRO] CTGAN: {e}")
            results["CTGAN"] = None

        try:
            print("\n--- TVAE ---")
            synth = load_tvae_model(model_dir)
            results["TVAE"] = generate_tvae(synth, n_samples)
        except Exception as e:
            print(f"  [ERRO] TVAE: {e}")
            results["TVAE"] = None

        try:
            print("\n--- WGAN-GP ---")
            G, qt, metadata = load_wgan_model(model_dir, use_best=use_best)
            results["WGAN-GP"] = generate_wgan(G, qt, metadata, n_samples)
        except Exception as e:
            print(f"  [ERRO] WGAN-GP: {e}")
            results["WGAN-GP"] = None

        # Salva cada modelo em um arquivo separado
        for name, df in results.items():
            if df is not None:
                out_file = os.path.join(OUTPUT_DIR, f"sintetico_{name.lower()}_{n_samples}amostras.csv")
                df.to_csv(out_file, index=False)
                print(f"\n[CSV] {name} salvo em: {out_file}")

        return results

    else:
        raise ValueError(f"Modelo desconhecido: {model_name}. Escolha: ctgan, tvae, wgan, all")

    # Salva o CSV (apenas para um único modelo)
    df_syn.to_csv(output_path, index=False)
    print(f"\n[CSV] Dados sintéticos salvos em: {output_path}")

    # Mostra estatísticas básicas
    print("\n Estatísticas das amostras geradas:")
    print(df_syn.describe().round(2))

    return df_syn

# ============================================================
# INTERFACE DE LINHA DE COMANDO
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Inferência com modelos geradores não condicionais (CTGAN, TVAE, WGAN-GP)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
EXEMPLOS:
  # Gerar 500 amostras com CTGAN
  python inference_models.py --model ctgan --n_samples 500

  # Gerar 1000 amostras com TVAE e salvar em arquivo específico
  python inference_models.py --model tvae --n_samples 1000 --output dados_tvae.csv

  # Gerar amostras com WGAN-GP (usando melhor checkpoint)
  python inference_models.py --model wgan --n_samples 500 --use_best

  # Gerar com WGAN-GP (usando modelo final)
  python inference_models.py --model wgan --n_samples 500 --no_best

  # Gerar com todos os modelos
  python inference_models.py --model all --n_samples 500
        """
    )

    parser.add_argument("--model", "-m", type=str, required=True,
                        choices=["ctgan", "tvae", "wgan", "all"],
                        help="Modelo a ser usado para inferência")

    parser.add_argument("--n_samples", "-n", type=int, default=500,
                        help="Número de amostras a gerar (padrão: 500)")

    parser.add_argument("--output", "-o", type=str, default=None,
                        help="Caminho para salvar o CSV (opcional)")

    parser.add_argument("--use_best", action="store_true", default=True,
                        help="Para WGAN-GP: usar melhor checkpoint (padrão: True)")

    parser.add_argument("--no_best", action="store_false", dest="use_best",
                        help="Para WGAN-GP: usar modelo final em vez do melhor checkpoint")

    parser.add_argument("--model_dir", "-d", type=str, default=None,
                        help="Diretório dos modelos (padrão: outputs_grupo_A_2/run_01/modelos)")

    args = parser.parse_args()

    # Configura diretório
    if args.model_dir:
        model_dir = args.model_dir
    else:
        model_dir = MODEL_DIR

    if not os.path.exists(model_dir):
        print(f"[ERRO] Diretório de modelos não encontrado: {model_dir}")
        print(f"[INFO] Execute primeiro o treinamento com --mode train")
        print(f"[INFO] Ou especifique o diretório correto com --model_dir")
        sys.exit(1)

    # Executa inferência
    result = inference(
        model_name=args.model,
        n_samples=args.n_samples,
        output_path=args.output,
        use_best=args.use_best,
        model_dir=model_dir
    )

    if result is not None:
        print("\n Inferência concluída com sucesso!")
    else:
        print("\n Falha na inferência")
        sys.exit(1)


if __name__ == "__main__":
    main()

