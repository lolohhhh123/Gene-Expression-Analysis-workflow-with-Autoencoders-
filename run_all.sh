#!/usr/bin/env bash
# run_all.sh - reproduce the analyses reported in the manuscript
#
#   bash run_all.sh smoke   # short run on one dataset, about five minutes
#   bash run_all.sh all     # full run
#
# Paths are read from the environment so that the script works from any checkout:
#   MATRICES   directory of per-dataset expression matrices   (default: normalized_symbols)
#   MICE       directory of mouse ageing matrices             (default: mice_aging_norm)
#   DEVICE     cuda or cpu                                    (default: auto-detected)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

MATRICES="${MATRICES:-normalized_symbols}"
MICE="${MICE:-mice_aging_norm}"
PATHWAY="${PATHWAY:-data/hsa05010.csv}"
DEVICE="${DEVICE:-}"
if [ -z "$DEVICE" ]; then
  if python3 -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
    DEVICE=cuda
  else
    DEVICE=cpu
  fi
fi
echo "matrices=$MATRICES  mice=$MICE  device=$DEVICE"

mkdir -p results logs
RUN="python3 daelin_revision.py"

if [ "${1:-all}" = "smoke" ]; then
  $RUN retrain       --input "$MATRICES" --out processed_smoke --smoke --device "$DEVICE" 2>&1 | tee logs/retrain_smoke.log
  $RUN cls           --processed processed_smoke --out results/01_smoke 2>&1 | tee logs/cls_smoke.log
  exit 0
fi

# 1. identifiers
[ -d "$MATRICES" ] || { echo "missing $MATRICES"; exit 1; }
if [ -d mice_aging ]; then
  $RUN normalize_mouse --input mice_aging --out "$MICE" \
       --gpl_cache gpl_cache.alias.tsv --human_ref "$MATRICES" 2>&1 | tee logs/normalize_mouse.log
fi

# 2. per-dataset models
$RUN retrain --input "$MATRICES" --out processed_clean --device "$DEVICE" 2>&1 | tee logs/retrain.log
if [ -d "$MICE" ]; then
  $RUN retrain_mouse --input "$MICE" --out processed_mice --device "$DEVICE" 2>&1 | tee logs/retrain_mouse.log
fi

# 3. signed contrast and its controls
$RUN cls         --processed processed_clean --out results/01_cls 2>&1 | tee logs/cls.log
$RUN permutation --input "$MATRICES" --out results/03_perm --device "$DEVICE" 2>&1 | tee logs/permutation.log
$RUN cv          --input "$MATRICES" --out results/10_cv --device "$DEVICE" 2>&1 | tee logs/cv.log

# 4. ablation and its figures
$RUN ablation        --input "$MATRICES" --out results/02_ablation --device "$DEVICE" 2>&1 | tee logs/ablation.log
$RUN ablation_report --input results/02_ablation --out results/02_report 2>&1 | tee logs/ablation_report.log
$RUN multiseed       --input "$MATRICES" --out results/04_multiseed --device "$DEVICE" 2>&1 | tee logs/multiseed.log

# 5. aggregation and meta-analysis
$RUN rra         --input results/02_ablation/per_dataset --out results/09_rra 2>&1 | tee logs/rra.log
$RUN meta        --input results/09_rra --out results/06_meta 2>&1 | tee logs/meta.log
$RUN stouffer    --processed processed_clean --out results/14_stouffer 2>&1 | tee logs/stouffer.log
$RUN sign_test   --processed processed_clean --out results/12_sign 2>&1 | tee logs/sign.log
$RUN codirection --processed processed_clean --out results/11_codirection 2>&1 | tee logs/codirection.log
$RUN composition --processed processed_clean --out results/15_composition --fdr by 2>&1 | tee logs/composition.log

# 6. external validation and enrichment
$RUN external  --ranking results/09_rra/rra_ranking.csv --out results/17_external 2>&1 | tee logs/external.log
$RUN gsea      --ranking results/09_rra/rra_ranking.csv --out results/21_gsea \
     --gene_sets KEGG_2021_Human,GO_Biological_Process_2023 --perm 1000 2>&1 | tee logs/gsea.log
if [ -f "$PATHWAY" ]; then
  $RUN ppi_kegg  --mode kegg --ranking results/09_rra/rra_ranking.csv --topk 500 \
       --out results/23_kegg --ad_pathway "$PATHWAY" 2>&1 | tee logs/kegg.log
else
  echo "[skip] KEGG stage: $PATHWAY not found (see data/README.md)"
fi
$RUN ppi_kegg  --mode ppi  --ranking results/09_rra/rra_ranking.csv --topk 500 \
     --out results/23_ppi 2>&1 | tee logs/ppi.log

# 7. stability and conventional baselines
$RUN lodo_null      --dae results/02_ablation/per_dataset --out results/27_lodo --perms 500 2>&1 | tee logs/lodo.log
$RUN baselines      --input "$MATRICES" --out results/24_baselines 2>&1 | tee logs/baselines.log
$RUN compare_methods --dae results/02_ablation/per_dataset \
     --baselines results/24_baselines --out results/25_comparison 2>&1 | tee logs/compare.log

echo "done; results in results/"
