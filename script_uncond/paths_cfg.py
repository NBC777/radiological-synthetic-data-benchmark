"""paths_cfg.py -- resolve TODOS os caminhos de saída a partir do YAML (config_main.yaml).

Os scripts de pós-processamento (generate_results, evaluate_*, compare_designs,
plot_*) usam este módulo para obter os valores padrão de --out_dir etc.; assim o
destino dos resultados é definido em um único lugar: output.root_dir (+ subdirs,
figures_dir) do YAML. Os caminhos relativos do YAML valem a partir da pasta
script_uncond/ (diretório de execução).
"""
from pathlib import Path
import yaml

DEFAULT_CONFIG = Path("config_main.yaml")


def load_paths(config=DEFAULT_CONFIG):
    cfg = yaml.safe_load(open(config, encoding="utf-8"))
    out = cfg["output"]
    root = Path(out["root_dir"])
    sub = out.get("subdirs", {})
    g = lambda k, d: root / sub.get(k, d)
    figs = root / out.get("figures_dir", "figures")
    return {
        "root": root,
        "main": g("main", "main_30folds"),
        "c4": g("c4_wgan_gp", "sensitivity_c4_wgan_gp"),
        "realnvp_nll": g("realnvp_nll", "realnvp_nll_check"),
        "main_3var": g("main_3var", "main_3var_30folds"),
        "comparison_3var": g("comparison_3var", "comparison_3var_vs_9var"),
        "memorization": g("memorization", "main_30folds/memorization"),
        "memorization_baseline": g("memorization_baseline", "main_30folds/memorization_baseline"),
        "trtr_control": g("trtr_control", "main_30folds/trtr_control"),
        "report": g("report", "report"),
        "figures": figs,
        "fig_report": figs / "report",
        "fig_memorization": figs / "memorization",
        "fig_comparison": figs / "comparison_3var",
        "fig_paper": figs / "paper",
    }
