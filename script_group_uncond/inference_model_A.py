"""
Script de Inferência para Modelos Não Condicionais (CTGAN, TVAE, WGAN-GP)

Uso:
    # Inferir usando a pasta modelos de uma run específica
    python inference_model_A.py --model_dir ./outputs_group_A_final/run_05/modelos --n_samples 500

    # Inferir apenas CTGAN
    python inference_model_A.py --model_dir ./outputs_group_A_final/run_05/modelos --model ctgan --n_samples 1000

    # Inferir apenas WGAN-GP com modelo final (não best)
    python inference_model_A.py --model_dir ./outputs_group_A_final/run_02/modelos --model wgan --no_best --n_samples 500

    # Inferir todos os modelos e salvar em pasta específica
    python inference_model_A.py --model_dir ./outputs_group_A_final/run_10/modelos --n_samples 500 --output ./meus_dados_sinteticos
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
from typing import Dict, Optional, Tuple
#===
from sklearn.preprocessing import QuantileTransformer

#==
# CONFIGURAÇÕES
#===

CONTINUOUS_COLS = ["226Ra", "232Th", "40K", "Raeq", "Theq", "Keq", "IG", "IA", "IB"]

#==
# IMPORTS OPCIONAIS(SDV)
#=

try:
    from sdv.single_table import CTGANSynthesizer, TVAESynthesizer

    SDV_OK = True
except ImportError:
    SDV_OK = False
    print("[AVISO] SDV não instalado. CTGAN e TVAE não estarão disponíveis.")


#==
# DEFINIÇÃO DAS REDES DO WGAN-GP
#++

class WGenerator(nn.Module):
    """Generator do WGAN-GP - mesma arquitetura do treinamento"""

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


#===
# FUNÇÕES DE CARREGAMENTO
#==

def load_transform_info(model_dir: str) -> dict:
    """
    Carrega informações de transformação (log1p, etc.) do diretório da run.

 default hardcoded usado quando transform_info.pkl não é
    encontrado era log_transform_ra=log_transform_th=False, o que estava
    ERRADO para o pipeline principal de train_group_A.py (que aplica
    log1p em 226Ra/232Th por padrão), NÃO têm transform_info.pkl e cairiam nesse default
    errado, produzindo valores físicos incorretos silenciosamente (sem
    o expm1 inverso). O default agora é True/True (o comportamento real
    do pipeline principal), e um AVISO é emitido quando o fallback é
    usado, para que o usuário perceba e regenere/verifique a run.
    Runs geradas após esta correção SEMPRE têm transform_info.pkl
    escrito por run_wgan_gp(), então este fallback não deveria mais ser
    necessário na prática.
    """
    transform_info = {
        "log_transform_ra": True,
        "log_transform_th": True,
        "n_quantiles_effective": None,
    }

    # Procura transform_info.pkl no diretório da run (pai do modelos)
    run_dir = os.path.dirname(model_dir)
    transform_info_paths = [
        os.path.join(run_dir, "transform_info.pkl"),
        os.path.join(model_dir, "transform_info.pkl"),
    ]

    for path in transform_info_paths:
        if os.path.exists(path):
            print(f"Carregando transform_info de:{path}")
            saved_info = joblib.load(path)
            transform_info.update(saved_info)
            return transform_info

    # Se não encontrou, tenta inferir do run.log
    log_path = os.path.join(run_dir, "run.log")
    if os.path.exists(log_path):
        try:
            with open(log_path, 'r') as f:
                log_content = f.read()
                if "log1p(²²⁶Ra)=ON" in log_content:
                    transform_info["log_transform_ra"] = True
                if "log1p(²³²Th)=ON" in log_content:
                    transform_info["log_transform_th"] = True
        except Exception:
            pass
    else:
        print(f"[AVISO] transform_info.pkl não encontrado em {run_dir} "
             f"(run antiga, anterior à correção). Assumindo o default do "
             f"pipeline principal: log1p(226Ra)=log1p(232Th)=True. Se esta "
             f"run veio da análise de sensibilidade C4 (sem log1p), "
             f"os valores gerados aqui estarão ERRADOS, confirme "
             f"manualmente ou regenere a run com o código atualizado.")

    return transform_info


def load_ctgan_model(model_dir: str):
    """Carrega o modelo CTGAN."""
    if not SDV_OK:
        raise ImportError("SDV não instalado")

    model_path = os.path.join(model_dir, "ctgan.pkl")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"CTGAN não encontrado: {model_path}")

    print(f"Carregando CTGAN: {model_path}")
    return CTGANSynthesizer.load(model_path)


def load_tvae_model(model_dir: str):
    """Carrega o modelo TVAE."""
    if not SDV_OK:
        raise ImportError("SDV não instalado")

    model_path = os.path.join(model_dir, "tvae.pkl")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"TVAE não encontrado: {model_path}")

    print(f"  Carregando TVAE: {model_path}")
    return TVAESynthesizer.load(model_path)


def load_wgan_model(model_dir: str, use_best: bool = True):
    """Carrega o modelo WGAN-GP."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if use_best:
        model_path = os.path.join(model_dir, "wgan_gp_generator_best.pt")
        if not os.path.exists(model_path):
            model_path = os.path.join(model_dir, "wgan_gp_generator.pt")
    else:
        model_path = os.path.join(model_dir, "wgan_gp_generator.pt")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"WGAN-GP não encontrado: {model_path}")

    print(f"  Carregando WGAN-GP: {model_path}")
    ckpt = torch.load(model_path, map_location="cpu")

    # Carrega QuantileTransformer (ou C4Preprocessor, no caso de
    # checkpoints da análise de sensibilidade C4, ver config.yaml
    # sensitivity.c4_wgan_gp). Ambos expõem .inverse_transform(arr) com a
    # mesma assinatura, então o restante do script funciona sem alteração
    # mas o unpickling do C4Preprocessor exige que a CLASSE esteja
    # importável (definida em train_group_A.py), não apenas o objeto.
    qt_path = os.path.join(model_dir, "wgan_gp_qt.pkl")
    if not os.path.exists(qt_path):
        raise FileNotFoundError(f"QuantileTransformer não encontrado: {qt_path}")

    try:
        qt = joblib.load(qt_path)
    except (AttributeError, ModuleNotFoundError) as exc:
        raise RuntimeError(
            f"Falha ao carregar '{qt_path}': {exc}\n"
            f"Se este checkpoint veio da análise de sensibilidade C4 "
            f"(sensitivity.c4_wgan_gp no config.yaml), o pré-processador "
            f"salvo é um C4Preprocessor, cuja classe está definida em "
            f"train_group_A.py, rode inference_model_A.py a partir do "
            f"MESMO diretório de train_group_A.py (ou garanta que ele "
            f"esteja no PYTHONPATH) para que o unpickling funcione."
        ) from exc

    # Cria e carrega o Generator
    G = WGenerator(ckpt["latent_dim"], ckpt["data_dim"], ckpt["hidden"])
    G.load_state_dict(ckpt["state_dict"])
    G.to(device)
    G.eval()

    metadata = {
        "latent_dim": ckpt["latent_dim"],
        "hidden": ckpt["hidden"],
        "data_dim": ckpt["data_dim"],
        "device": device,
    }

    return G, qt, metadata


#==
# FUNÇÕES DE GERAÇÃO
#==

def inverse_transform_wgan(X_norm: np.ndarray, qt: QuantileTransformer,
                           transform_info: dict) -> pd.DataFrame:
    """Aplica transformação inversa completa (QT + log1p inverso)."""
    # Passo 1: Inversão do QuantileTransformer
    X_recovered = qt.inverse_transform(X_norm)

    # Cria DataFrame
    df = pd.DataFrame(X_recovered, columns=CONTINUOUS_COLS)

    # Passo 2: Inversão do log1p se aplicado (²²⁶Ra)
    if transform_info.get('log_transform_ra', False):
        df["226Ra"] = np.expm1(df["226Ra"])

    # Passo 3: Inversão do log1p se aplicado (²³²Th)
    if transform_info.get('log_transform_th', False):
        df["232Th"] = np.expm1(df["232Th"])

    # Passo 4: Clipping para não-negatividade
    df = np.clip(df, 0.0, None)

    return df


def generate_ctgan(synth, n_samples: int) -> pd.DataFrame:
    """Gera amostras sintéticas usando CTGAN."""
    print(f"Gerando {n_samples} amostras com CTGAN...")
    df_syn = synth.sample(num_rows=n_samples)

    for col in CONTINUOUS_COLS:
        if col not in df_syn.columns:
            df_syn[col] = 0.0

    df_syn = df_syn[CONTINUOUS_COLS]

    for col in df_syn.columns:
        df_syn[col] = np.clip(df_syn[col], 0, None)

    return df_syn


def generate_tvae(synth, n_samples: int) -> pd.DataFrame:
    """Gera amostras sintéticas usando TVAE."""
    print(f"Gerando {n_samples} amostras com TVAE.....")
    df_syn = synth.sample(num_rows=n_samples)

    for col in CONTINUOUS_COLS:
        if col not in df_syn.columns:
            df_syn[col] = 0.0

    df_syn = df_syn[CONTINUOUS_COLS]

    for col in df_syn.columns:
        df_syn[col] = np.clip(df_syn[col], 0, None)

    return df_syn


def generate_wgan(G, qt, transform_info, metadata, n_samples: int) -> pd.DataFrame:
    """Gera amostras sintéticas usando WGAN-GP."""
    device = metadata["device"]
    latent_dim = metadata["latent_dim"]

    print(f"Gerando {n_samples} amostras com WGAN-GP...")

    with torch.no_grad():
        z = torch.randn(n_samples, latent_dim, device=device)
        fake = G(z).cpu().numpy()

    return inverse_transform_wgan(fake, qt, transform_info)


#===
# FUNÇÃO PRINCIPAL
#==

def inference_from_path(
        model_dir: str,
        model_name: str = "all",
        n_samples: int = 500,
        use_best: bool = True,
        output_dir: str = None
    ) -> Dict[str, pd.DataFrame]:
    """
    Faz inferência a partir do diretório de modelos fornecido.

    Args:
        model_dir: Caminho para a pasta modelos (ex: ./outputs_group_A_final/run_05/modelos)
        model_name: "ctgan", "tvae", "wgan", ou "all"
        n_samples: Número de amostras a gerar
        use_best: Para WGAN-GP, usar melhor checkpoint
        output_dir: Diretório de saída (opcional)

    Returns:
        Dicionário com DataFrames gerados
    """

    # Verifica se o diretório existe
    if not os.path.exists(model_dir):
        raise FileNotFoundError(f"Diretório não encontrado: {model_dir}")

    # Determina diretório de saída
    if output_dir is None:
        # Extrai número da run do path, se possível
        if "run_" in model_dir:
            import re
            match = re.search(r'run_(\d+)', model_dir)
            if match:
                run_num = match.group(1)
                output_dir = os.path.join(os.path.dirname(model_dir),
                                          f"../inference_{n_samples}amostras_sinteticas/run_{run_num}")
            else:
                output_dir = os.path.join(os.path.dirname(model_dir), f"../inference_{n_samples}amostras_sinteticas")
        else:
            output_dir = os.path.join(os.path.dirname(model_dir), f"inference_{n_samples}amostras_sinteticas")

    os.makedirs(output_dir, exist_ok=True)

    # Carrega informações de transformação
    transform_info = load_transform_info(model_dir)

    print("\n" + "=" * 70)
    print("INFERÊNCIA: MODELOS NÃO CONDICIONAIS(GRUPO A)")
    print("=" * 70)
    print(f"Diretório dos modelos: {model_dir}")
    print(f"Modelo:{model_name}")
    print(f"Amostras:{n_samples}")
    print(f"WGAN usar best: {use_best}")
    print(f"log1p(Ra):{transform_info.get('log_transform_ra', False)}")
    print(f"log1p(Th):{transform_info.get('log_transform_th', False)}")
    print(f"Saída: {output_dir}")
    print("=" * 70 + "\n")

    results = {}

    # CTGAN
    if model_name.lower() in ["ctgan", "all"]:
        if not SDV_OK:
            print("[ERRO] SDV não instalado. CTGAN não disponível.")
        else:
            print("CTGAN")
            try:
                synth = load_ctgan_model(model_dir)
                df = generate_ctgan(synth, n_samples)
                output_file = os.path.join(output_dir, f"sintetico_ctgan_{n_samples}amostras.csv")
                df.to_csv(output_file, index=False)
                print(f"   Salvo: {output_file}\n")
                results["CTGAN"] = df
            except Exception as e:
                print(f"Erro: {e}\n")
                results["CTGAN"] = None

    # TVAE
    if model_name.lower() in ["tvae", "all"]:
        if not SDV_OK:
            print("[ERRO] SDV não instalado. TVAE não disponível.")
        else:
            print("TVAE")
            try:
                synth = load_tvae_model(model_dir)
                df = generate_tvae(synth, n_samples)
                output_file = os.path.join(output_dir, f"sintetico_tvae_{n_samples}amostras.csv")
                df.to_csv(output_file, index=False)
                print(f"Salvo: {output_file}\n")
                results["TVAE"] = df
            except Exception as e:
                print(f"Erro: {e}\n")
                results["TVAE"] = None

    # WGAN-GP
    if model_name.lower() in ["wgan", "wgan-gp", "all"]:
        print("WGAN-GP")
        try:
            G, qt, metadata = load_wgan_model(model_dir, use_best=use_best)
            df = generate_wgan(G, qt, transform_info, metadata, n_samples)
            best_suffix = "_best" if use_best else "_final"
            output_file = os.path.join(output_dir, f"sintetico_wgan{best_suffix}_{n_samples}amostras.csv")
            df.to_csv(output_file, index=False)
            print(f"Salvo: {output_file}\n")
            results["WGAN-GP"] = df
        except Exception as e:
            print(f"Erro: {e}\n")
            results["WGAN-GP"] = None

    # Resumo
    print("=" * 70)
    print("RESUMO")
    print("=" * 70)
    for name, df in results.items():
        status = "GERADO" if df is not None else "FALHA"
        print(f"{name}: {status}")
    print(f"\n Arquivos salvos em: {output_dir}")
    print("=" * 70)

    return results


#==
# INTERFACE DE LINHA DE COMANDO
#==

def main():
    parser = argparse.ArgumentParser(
        description="Inferência a partir do diretório de modelos",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
EXEMPLOS:
  # Inferir usando a pasta modelos de uma run específica
  python inference_from_path.py --model_dir ./outputs_group_A_final/run_05/modelos --n_samples 500

  # Inferir apenas CTGAN
  python inference_from_path.py --model_dir ./outputs_group_A_final/run_05/modelos --model ctgan --n_samples 1000

  # Inferir apenas WGAN-GP com modelo final (não best)
  python inference_from_path.py --model_dir ./outputs_group_A_final/run_02/modelos --model wgan --no_best --n_samples 500

  # Inferir todos os modelos e salvar em pasta específica
  python inference_from_path.py --model_dir ./outputs_group_A_final/run_10/modelos --n_samples 500 --output ./meus_dados_sinteticos
        """
    )

    parser.add_argument("--model_dir", "-d", type=str, required=True,
                        help="Caminho para a pasta modelos (ex: ./outputs_group_A_final/run_05/modelos)")

    parser.add_argument("--model", "-m", type=str, default="all",
                        choices=["all", "ctgan", "tvae", "wgan"],
                        help="Modelo a ser usado (padrão: all)")

    parser.add_argument("--n_samples", "-n", type=int, default=500,
                        help="Número de amostras a gerar (padrão: 500)")

    parser.add_argument("--use_best", action="store_true", default=True,
                        help="Para WGAN-GP: usar melhor checkpoint (padrão: True)")

    parser.add_argument("--no_best", action="store_false", dest="use_best",
                        help="Para WGAN-GP: usar modelo final em vez do melhor checkpoint")

    parser.add_argument("--output", "-o", type=str, default=None,
                        help="Diretório de saída (opcional)")

    args = parser.parse_args()

    # Executa inferência
    inference_from_path(
        model_dir=args.model_dir,
        model_name=args.model,
        n_samples=args.n_samples,
        use_best=args.use_best,
        output_dir=args.output
    )


if __name__ == "__main__":
    main()

#Finished .


