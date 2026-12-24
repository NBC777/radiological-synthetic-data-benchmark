#!/usr/bin/env bash
# organize_project.sh -- reorganiza o projeto "unconditional" (Artigo 1A).
#
# USO (a partir da pasta que contém a pasta antiga e a pasta script_uncond/ corrigida):
#     bash organize_project.sh [--dry-run] <PASTA_ANTIGA> [<PASTA_DESTINO>]
#   PASTA_ANTIGA  : a pasta original (ex.: script_group_uncond) com outputs_experimento2/ e os .py antigos
#   PASTA_DESTINO : raiz do repositório (padrão: pasta atual). Deve conter script_uncond/ (pacote corrigido).
#
# O que faz (nada é apagado, exceto os arquivos *Zone.Identifier* e as pastas __pycache__):
#   1. apaga todos os arquivos *Zone.Identifier* (Windows/WSL) em todas as subpastas;
#   2. apaga pastas __pycache__;
#   3. cria data/, results_uncond/ e script_uncond/{extras,results_extra};
#   4. move os resultados do experimento do artigo para results_uncond/;
#   5. move figuras para results_uncond/figures/ e tabelas para results_uncond/report/;
#   6. move o que NÃO é do experimento do artigo (teste de 3 folds) para script_uncond/results_extra/;
#   7. guarda os arquivos antigos que sobrarem em script_uncond/extras/originais_antes_da_reorganizacao/.
# Use --dry-run primeiro: mostra o que seria feito sem alterar nada.
set -euo pipefail

DRY=0
if [[ "${1:-}" == "--dry-run" ]]; then DRY=1; shift; fi
OLD="${1:?informe a pasta antiga, ex.: script_group_uncond}"
DEST="${2:-.}"
[[ -d "$OLD" ]] || { echo "Pasta antiga não encontrada: $OLD"; exit 1; }
[[ -d "$DEST/script_uncond" ]] || { echo "Não encontrei $DEST/script_uncond (descompacte o pacote corrigido em $DEST)."; exit 1; }
OLD="$(cd "$OLD" && pwd)"; DEST="$(cd "$DEST" && pwd)"

run() { if (( DRY )); then echo "[dry-run] $*"; else "$@"; fi; }
mvx() { # mvx origem destino : move se a origem existir e o destino ainda não existir
  if [[ -e "$1" ]]; then
    if [[ -e "$2" ]]; then echo "  (já existe, mantido) $2"; else run mkdir -p "$(dirname "$2")"; run mv "$1" "$2"; echo "  $(basename "$1") -> ${2#"$DEST"/}"; fi
  fi
}

echo "== 1. Apagando *Zone.Identifier* (':Zone.Identifier', '#Uf03aZone.Identifier', ...)"
for root in "$OLD" "$DEST"; do
  n=$(find "$root" -name '*Zone.Identifier*' | wc -l)
  echo "  $root: $n arquivo(s)"
  if (( ! DRY )); then find "$root" -name '*Zone.Identifier*' -type f -delete; fi
done

echo "== 2. Apagando __pycache__"
if (( DRY )); then find "$OLD" "$DEST" -name '__pycache__' -type d
else find "$OLD" "$DEST" -name '__pycache__' -type d -prune -exec rm -rf {} +; fi

echo "== 3. Criando pastas"
run mkdir -p "$DEST/data" "$DEST/results_uncond/report" "$DEST/results_uncond/figures/report" \
             "$DEST/results_uncond/figures/memorization/main_30folds" "$DEST/results_uncond/figures/paper" \
             "$DEST/script_uncond/extras" "$DEST/script_uncond/results_extra"

OUT="$OLD/outputs_experimento2"
echo "== 4. Resultados do experimento do artigo -> results_uncond/"
for d in main_30folds sensitivity_c4_wgan_gp realnvp_nll_check main_3var_30folds comparison_3var_vs_9var; do
  mvx "$OUT/$d" "$DEST/results_uncond/$d"
done

echo "== 5. Figuras -> results_uncond/figures ; tabelas -> results_uncond/report"
if [[ -d "$OUT/relatorio" ]]; then
  for f in "$OUT"/relatorio/*; do
    b="$(basename "$f")"
    case "$b" in
      *Zone.Identifier*) continue ;;
      fig4_diagrama_diferenca_critica_PCS.png) mvx "$f" "$DEST/results_uncond/figures/report/fig4_legacy_cd_diagram_PCS.png" ;;
      *.png|*.pdf|*.svg) mvx "$f" "$DEST/results_uncond/figures/report/$b" ;;
      *) mvx "$f" "$DEST/results_uncond/report/$b" ;;
    esac
  done
fi
if (( ! DRY )); then
  rmdir "$OUT/relatorio" 2>/dev/null || true
  for f in "$DEST"/results_uncond/main_30folds/memorization/*.png "$DEST"/results_uncond/main_30folds/memorization/*.pdf; do
    [[ -e "$f" ]] && mvx "$f" "$DEST/results_uncond/figures/memorization/main_30folds/$(basename "$f")"
  done
fi

echo "== 6. Fora do experimento do artigo -> script_uncond/results_extra"
mvx "$OUT/main_3var_teste_3folds" "$DEST/script_uncond/results_extra/main_3var_teste_3folds"

echo "== 7. Dados"
CSV="$(find "$OLD" "$DEST" -name 'Tabela_clean_radionuclideus.csv' -not -path "$DEST/data/*" | head -1 || true)"
if [[ -n "$CSV" ]]; then mvx "$CSV" "$DEST/data/Tabela_clean_radionuclideus.csv"
else echo "  ATENÇÃO: Tabela_clean_radionuclideus.csv não foi encontrada; copie-a para $DEST/data/ (README, Seção 2)."; fi

echo "== 8. Arquivos antigos que sobraram -> script_uncond/extras/originais_antes_da_reorganizacao"
KEEP="$DEST/script_uncond/extras/originais_antes_da_reorganizacao"
shopt -s dotglob nullglob
for f in "$OLD"/*; do
  b="$(basename "$f")"
  [[ "$b" == "outputs_experimento2" || "$b" == *Zone.Identifier* ]] && continue
  mvx "$f" "$KEEP/$b"
done
shopt -u dotglob nullglob

echo "== 9. Resumo"
if (( DRY )); then echo "(dry-run: nada foi alterado)"; else
  rmdir "$OUT" 2>/dev/null || echo "  restou conteúdo em $OUT (confira antes de apagar)"
  rmdir "$OLD" 2>/dev/null || true
  find "$DEST/results_uncond" -maxdepth 2 -type d -not -name "run_*" | sort
  echo "Zone.Identifier restantes: $(find "$DEST" -name '*Zone.Identifier*' | wc -l)"
fi
echo "Pronto. Próximo passo: cd $DEST/script_uncond && python verify_outputs.py"
