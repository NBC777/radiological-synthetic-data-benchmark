"""verify_outputs.py -- confere se uma reprodução bate com os valores reportados no artigo.

Uso:  python verify_outputs.py [--config config_main.yaml] [--tol 5e-4]
Lê <root_dir>/<subdirs.*>/all_runs_summary.json e compara média e desvio-padrão amostral
(ddof=1) do PCS com os valores do manuscrito. Retorna código 1 se algum valor diferir
além da tolerância. Treinos em GPU diferente podem diferir levemente; use --tol maior se
for o caso e registre a diferença.
"""
import argparse, json, sys
import numpy as np
import paths_cfg

EXPECTED = {   # (pasta, modelo): (média, DP amostral)   -- valores do manuscrito (4 casas)
    ("main", "TVAE"): (0.9191, 0.0319), ("main", "RealNVP"): (0.8857, 0.0776),
    ("main", "WGAN-GP"): (0.8492, 0.0757), ("main", "CTGAN"): (0.7851, 0.0825),
    ("c4", "WGAN-GP"): (0.7839, 0.1387),
    ("realnvp_nll", "RealNVP"): (0.8983, 0.0631),
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_main.yaml")
    ap.add_argument("--tol", type=float, default=5e-4)
    a = ap.parse_args()
    P = paths_cfg.load_paths(a.config)
    bad = 0
    for (key, model), (m0, s0) in EXPECTED.items():
        f = P[key] / "all_runs_summary.json"
        if not f.exists():
            print(f"[pulado] {f} não existe"); continue
        runs = json.load(open(f))[model]
        v = np.array([r["PCS"] for r in runs], float)
        m, s = v.mean(), v.std(ddof=1)
        ok = len(v) == 30 and abs(m - m0) <= a.tol and abs(s - s0) <= a.tol
        bad += (not ok)
        print(f"{'OK ' if ok else 'DIFERE'} {key:12s} {model:8s} n={len(v)} PCS={m:.4f}±{s:.4f} (artigo {m0:.4f}±{s0:.4f})")
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
