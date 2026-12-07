#!/bin/bash
# Generic pipeline for one language: PPT → NL training → evaluation.
#
# Usage:
#   bash scripts_clean_colossus/lang_run.sh <lang_code> [wandb_project]
#
# Examples:
#   bash scripts_clean_colossus/lang_run.sh isl_latn new_tokenizers
#   bash scripts_clean_colossus/lang_run.sh dan_latn

set -euo pipefail

LANG_CODE="${1:-}"
if [[ -z "$LANG_CODE" ]]; then
    echo "Usage: $0 <lang_code>  (e.g. isl_latn, dan_latn, rus_cyrl)"
    exit 1
fi

WANDB_PROJECT="${2:-new_tokenizers}"
SEED="${3:-3407}"
SCRIPT_DIR="scripts_clean_colossus/shuff-dyck"

LANG_HYPHEN="${LANG_CODE//_/-}"

step() { echo ""; echo "════════════════════════════════════════════════════════"; echo " $* [$LANG_HYPHEN]"; echo "════════════════════════════════════════════════════════"; echo ""; }


step "Step 3/6: NL training — ${LANG_HYPHEN}-10mb"
bash "$SCRIPT_DIR/04_train.sh" "goldfish-models/${LANG_CODE}_10mb" "$WANDB_PROJECT"

step "Step 4/6: NL training — ${LANG_HYPHEN}-100mb"
bash "$SCRIPT_DIR/04_train.sh" "goldfish-models/${LANG_CODE}_100mb" "$WANDB_PROJECT"

echo ""
