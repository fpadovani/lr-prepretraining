#!/bin/bash
# NL training for one language, both model sizes (04_train.sh): shuff-dyck,
# Dp (bfdiso) and baseline runs; seeds already on the Hub are skipped.
# The PPT checkpoints must already exist (03_prepretrain.sh / 03_prepretrain_all.sh).
#
# Usage:
#   bash scripts_clean_colossus/shuff-dyck/04_train_lang.sh <lang_code>
# Env: passed through to 04_train.sh (NL, SEEDS, CUDA_VISIBLE_DEVICES)
#
# Examples:
#   bash scripts_clean_colossus/shuff-dyck/04_train_lang.sh isl_latn
#   NL=dp bash scripts_clean_colossus/shuff-dyck/04_train_lang.sh dan_latn

set -euo pipefail

LANG_CODE="${1:-}"
if [[ -z "$LANG_CODE" ]]; then
    echo "Usage: $0 <lang_code>  (e.g. isl_latn, dan_latn, rus_cyrl)"
    exit 1
fi

SCRIPT_DIR="scripts_clean_colossus/shuff-dyck"

LANG_HYPHEN="${LANG_CODE//_/-}"

step() { echo ""; echo "════════════════════════════════════════════════════════"; echo " $* [$LANG_HYPHEN]"; echo "════════════════════════════════════════════════════════"; echo ""; }

for SIZE in 10 100; do
    step "NL training — ${LANG_HYPHEN}-${SIZE}mb"
    bash "$SCRIPT_DIR/04_train.sh" "goldfish-models/${LANG_CODE}_${SIZE}mb"
done

echo ""
echo "[$LANG_HYPHEN] Done."
