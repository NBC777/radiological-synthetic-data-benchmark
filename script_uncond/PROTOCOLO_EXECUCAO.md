# PROTOCOLO_EXECUCAO.md
## Protocolo de execução das 3 runs (principal / sensibilidade C4 / ablation RealNVP)

Este documento existe para que as três execuções sejam **cientificamente
comparáveis entre si** — mesmos 30 folds, mesmo código, mesmo dataset —
e para que nenhuma delas sobrescreva ou contamine as outras por engano.
Siga na ordem. Cada passo tem uma condição de sucesso explícita antes de
seguir para o próximo.

---

## Passo 0 — Pré-condições (fazer uma única vez, antes de qualquer treino)

### 0.1 Registrar o hash do código
Todas as 3 runs **precisam** vir da mesma versão de `train_group_A.py`.
Registre o hash antes de rodar qualquer coisa:

```bash
sha256sum train_group_A.py > CODE_VERSION.sha256
cat CODE_VERSION.sha256
```

Guarde esse arquivo junto dos resultados. Se você editar `train_group_A.py`
por qualquer motivo entre as runs (mesmo uma linha), **pare, recomece do
zero as 3 runs** — comparar resultados de versões de código diferentes
invalida qualquer teste estatístico pareado entre elas.

### 0.2 Registrar o hash do dataset
```bash
sha256sum ../data/Tabela_clean_radionuclideus.csv > DATA_VERSION.sha256
cat DATA_VERSION.sha256
```
As 3 configs (`config_main.yaml`, `config_c4sens.yaml`,
`config_realnvp_nll.yaml`) já apontam para o mesmo `data.local.path` —
isso só confirma que o arquivo em si não mudou entre uma run e outra.

### 0.3 Confirmar que as 3 configs só diferem no que deveriam diferir
```bash
diff config_main.yaml config_c4sens.yaml
diff config_main.yaml config_realnvp_nll.yaml
```
Os comentários (linhas com `#`) diferem entre os arquivos; compare só os valores:
```bash
python3 - <<'PY'
import yaml
def flat(d,p=''):
    o={}
    for k,v in d.items():
        o.update(flat(v,p+k+'.') if isinstance(v,dict) else {p+k:v})
    return o
L={n:flat(yaml.safe_load(open(f'config_{n}.yaml'))) for n in ['main','c4sens','realnvp_nll']}
for n in ['c4sens','realnvp_nll']:
    print('==',n)
    for k in sorted(set(L['main'])|set(L[n])):
        if k.startswith('output.subdirs.') and k!='output.subdirs.main': continue
        if k=='output.figures_dir': continue
        if L['main'].get(k,'<ausente>')!=L[n].get(k,'<ausente>'):
            print(' ',k,'| main:',L['main'].get(k,'<ausente>'),'|',n+':',L[n].get(k,'<ausente>'))
PY
```
**Condição de sucesso** (saída esperada, e só ela):
- `c4sens`: `output.subdirs.main` (`NAO_USAR_sem_flag_run_c4_sensitivity`) e `sensitivity.c4_wgan_gp.enabled` (`true`).
- `realnvp_nll`: `output.subdirs.main` (`realnvp_nll_check`), `experiment.enable_ctgan`,
  `enable_tvae` e `enable_wgan_gp` (`false`) e `early_stopping.realnvp.criterion` (`nll`).

(As chaves `output.subdirs.<outros>` e `output.figures_dir` existem só em
`config_main.yaml`; os scripts de pós-análise leem os caminhos dele.)
Se qualquer outra linha aparecer (`experiment.seed`, `experiment.cv`,
`data.local.path`, hiperparâmetros, etc.), **não prossiga** — algo foi
editado por engano em um dos arquivos.

### 0.4 Checklist específico do `config_realnvp_nll.yaml` (o mais fácil de errar)
Abra o arquivo e confirme visualmente os 5 valores marcados no cabeçalho
dele:
- [ ] `enable_ctgan: false`
- [ ] `enable_tvae: false`
- [ ] `enable_wgan_gp: false`
- [ ] `enable_realnvp: true`
- [ ] `early_stopping.realnvp.criterion: nll`
- [ ] `output.root_dir: ../results_uncond` e `output.subdirs.main: realnvp_nll_check` (**não** `main_30folds` —
      um erro aqui sobrescreve os resultados da Run 1 silenciosamente)

---

## Passo 1 — Run 1: Protocolo principal

```bash
python train_group_A.py --config config_main.yaml
```

**Saída esperada**: `../results_uncond/main_30folds/`, com
`all_runs_summary.json` contendo 4 chaves (`CTGAN`, `TVAE`, `WGAN-GP`,
`RealNVP`), cada uma com 30 entradas.

**Condição de sucesso antes de seguir para o Passo 2**:
```bash
python3 -c "
import json
with open('../results_uncond/main_30folds/all_runs_summary.json') as f:
    d = json.load(f)
for k, v in d.items():
    print(k, len(v), 'folds')
    assert len(v) == 30, f'{k} tem {len(v)} folds, esperado 30'
print('[OK] Run 1 completa: 4 modelos x 30 folds.')
"
```
Se `CTGAN` tiver menos de 30 (ou estiver ausente), **não prossiga** —
volte a checar o hash do código (Passo 0.1); é a assinatura exata do bug
já corrigido (ver README.md, seção Audit notes).

---

## Passo 2 — Run 2: Sensibilidade C4 (WGAN-GP apenas)

Só dispare depois que o Passo 1 tiver passado na condição de sucesso.

```bash
python train_group_A.py --config config_c4sens.yaml --run_c4_sensitivity
```

**Saída esperada**: `../results_uncond/sensitivity_c4_wgan_gp/`, com
`all_runs_summary.json` contendo só a chave `WGAN-GP`, 30 entradas.
(Para as mesmas seeds de fold da Run 1, compare como na verificação extra do Passo 3.)

> **Nota de proteção**: se você rodar `config_c4sens.yaml` **sem** a flag
> `--run_c4_sensitivity` por engano, o pipeline cai no modo de treino
> normal (que treinaria as 4 arquiteturas). Para que isso não sobrescreva
> a Run 1 silenciosamente, `output.subdirs.main` neste arquivo aponta
> para `NAO_USAR_sem_flag_run_c4_sensitivity` em vez de `main_30folds` —
> se você ver essa pasta sendo criada, é o sinal de que esqueceu a flag;
> pare, apague a pasta, e rode o comando correto abaixo.

**Condição de sucesso**:
```bash
python3 -c "
import json
with open('../results_uncond/sensitivity_c4_wgan_gp/all_runs_summary.json') as f:
    d = json.load(f)
assert list(d.keys()) == ['WGAN-GP']
assert len(d['WGAN-GP']) == 30
print('[OK] Run 2 completa: WGAN-GP x 30 folds sob C4.')
"
```

---

## Passo 3 — Run 3: Ablation RealNVP (`criterion=nll`)

Só dispare depois de reconferir o checklist do Passo 0.4 mais uma vez
(é o passo com maior risco de erro silencioso).

```bash
python train_group_A.py --config config_realnvp_nll.yaml
```

**Saída esperada**: `../results_uncond/realnvp_nll_check/`, com
`all_runs_summary.json` com 30 entradas em `RealNVP` (as chaves dos modelos desabilitados
aparecem com lista vazia, o que é esperado).

**Condição de sucesso**:
```bash
python3 -c "
import json
with open('../results_uncond/realnvp_nll_check/all_runs_summary.json') as f:
    d = json.load(f)
assert len(d['RealNVP']) == 30
assert all(len(v) == 0 for k, v in d.items() if k != 'RealNVP'), 'outro modelo foi treinado por engano'

print('[OK] Run 3 completa: RealNVP x 30 folds sob criterion=nll.')
"
```

**Verificação extra, específica desta run** — confirma que os folds são
de fato os mesmos da Run 1 (pré-condição da Seção 1, testável
empiricamente, não só assumida):
```bash
python3 -c "
import json
with open('../results_uncond/main_30folds/all_runs_summary.json') as f:
    main = json.load(f)
with open('../results_uncond/realnvp_nll_check/all_runs_summary.json') as f:
    nll = json.load(f)
seeds_main = sorted(r['seed'] for r in main['RealNVP'])
seeds_nll  = sorted(r['seed'] for r in nll['RealNVP'])
assert seeds_main == seeds_nll, 'As seeds por fold NAO batem -- os folds NAO sao os mesmos!'
print('[OK] Run 1 e Run 3 compartilham exatamente as mesmas 30 seeds de fold.')
"
```
Se essa asserção falhar, **os resultados de Run 1 e Run 3 não são
comparáveis par-a-par** — algo nas pré-condições do Passo 0 foi violado
(dataset diferente, ordem de linhas diferente, ou `experiment.seed`
divergente).

---

## Passo 4 — Só depois das 3 runs passarem: análise integrada e Run 4 (3 variáveis)

Com as 3 condições de sucesso confirmadas, siga o `README.md` (seções "Reproduction"):
memorização/proximidade (DCR), baseline real-real, controle TRTR, braço de 3 variáveis,
`generate_results.py` e as figuras do artigo. Confira os valores com `python verify_outputs.py`.

---

## Resumo de execução (ordem obrigatória, sem atalhos)

```
Passo 0 (uma vez) → Passo 1 (Run 1) → checar sucesso →
Passo 2 (Run 2) → checar sucesso →
Passo 3 (Run 3, checklist extra) → checar sucesso + checar seeds →
Passo 4 (análise integrada: ver README.md)
```

As Runs 2 e 3 **não dependem tecnicamente uma da outra** (poderiam rodar
em paralelo entre si, se a máquina suportar), mas ambas dependem da Run 1
já ter confirmado que o dataset/código estão corretos — por isso a Run 1
vem sempre primeiro, isolada, com sua condição de sucesso checada antes
de comprometer tempo de GPU nas outras duas.
