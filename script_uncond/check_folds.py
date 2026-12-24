# Verifica se a tabela real + config reproduzem os folds do experimento original.
# Uso: python check_folds.py /tmp/mem_check/memorization_per_fold.csv ../results_uncond/main_30folds/memorization/memorization_per_fold.csv
import sys
import pandas as pd
a = pd.read_csv(sys.argv[1]).sort_values(["model", "run_id"]).reset_index(drop=True)
b = pd.read_csv(sys.argv[2]).sort_values(["model", "run_id"]).reset_index(drop=True)
num = a.select_dtypes("number").columns.intersection(b.select_dtypes("number").columns)
dif = (a[num] - b[num]).abs().max().max()
print("iguais (max dif = %.2e)" % dif if dif < 1e-9 else "DIFERENTES (max dif = %.2e): a tabela ou o config nao sao os do experimento original" % dif)
