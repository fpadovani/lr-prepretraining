#!/bin/bash
# NL-training-only pipeline for one language, continuing from PACKED in-domain
# (Dp) PPT checkpoints named "-packed-bfd_seed{N}" (checkpoint-500), pushed
# under francesca9805 by 03_prepretrain_packed_dp.sh. Does NOT run pretraining
# — those PPT checkpoints must already exist for all four size combos before
# running this.
#
# 04_train_packed_dp.sh defaults to looking for PPT checkpoints under
# fpadovani (PPT_NAMESPACE); the current "-packed-bfd_seed{N}" ones live under
# francesca9805 instead, hence the export below.
#
# Usage:
#   bash scripts_clean_colossus/shuff-dyck/lang_run_packed_dp.sh <lang_code> [wandb_project]
#
# Examples:
#   bash scripts_clean_colossus/shuff-dyck/lang_run_packed_dp.sh eng_latn packing_test

set -euo pipefail

LANG_CODE="${1:-}"
if [[ -z "$LANG_CODE" ]]; then
    echo "Usage: $0 <lang_code>  (e.g. eng_latn)"
    exit 1
fi

WANDB_PROJECT="${2:-new_tokenizers}"
SCRIPT_DIR="scripts_clean_colossus/shuff-dyck"

export PPT_NAMESPACE="${PPT_NAMESPACE:-francesca9805}"

LANG_HYPHEN="${LANG_CODE//_/-}"

step() { echo ""; echo "════════════════════════════════════════════════════════"; echo " $* [$LANG_HYPHEN]"; echo "════════════════════════════════════════════════════════"; echo ""; }

step "Packed Dp PPT (seeds 10, 3407, 455) — ${LANG_HYPHEN}-10mb (data: 10mb)"
bash "$SCRIPT_DIR/04_train_packed_wrapped.sh" "goldfish-models/${LANG_CODE}_10mb" "$WANDB_PROJECT"

echo ""
echo "[$LANG_HYPHEN] Done."
