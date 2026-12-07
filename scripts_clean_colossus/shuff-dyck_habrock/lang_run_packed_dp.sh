#!/bin/bash
# NL-training-only pipeline for one language, continuing from PACKED in-domain
# (Dp) PPT checkpoints (checkpoint-500) pushed under francesca9805. Does NOT
# run pretraining — the PPT checkpoints of the chosen packing variant must
# already exist for all four size combos and all seeds before running this.
#
# The packing variant (bfd | wrapped | bfdiso) selects which PPT checkpoints
# are loaded and how the NL runs are named; see 04_train_packed_dp.sh:
#   bfd     -> PPT "-packed-bfd_seed{N}",     NL "-packed-ckpt500"
#   wrapped -> PPT "-packed-wrapped_seed{N}", NL "-packed-wrapped-ckpt500"
#   bfdiso  -> PPT "-packed-bfdiso_seed{N}",  NL "-packed-bfdiso-ckpt500"
#
# Environment overrides:
#   SIZES="100 10"        model sizes to run (default: both, 100mb first)
#   SEEDS="10 3407 455"   seeds to run (default: all three)
#
# 04_train_packed_dp.sh defaults to looking for PPT checkpoints under
# fpadovani (PPT_NAMESPACE); the packed ones live under francesca9805,
# hence the export below.
#
# Usage:
#   bash scripts_clean_colossus/shuff-dyck/lang_run_packed_dp.sh <lang_code> [wandb_project] [bfd|wrapped|bfdiso]
#
# Examples:
#   bash scripts_clean_colossus/shuff-dyck/lang_run_packed_dp.sh eng_latn new-tokenizers bfdiso
#   SIZES="10" bash scripts_clean_colossus/shuff-dyck/lang_run_packed_dp.sh eng_latn new-tokenizers bfdiso

set -euo pipefail

LANG_CODE="${1:-}"
if [[ -z "$LANG_CODE" ]]; then
    echo "Usage: $0 <lang_code> [wandb_project] [bfd|wrapped|bfdiso]  (e.g. eng_latn new-tokenizers bfdiso)"
    exit 1
fi

WANDB_PROJECT="${2:-new-tokenizers}"
PACKING_VARIANT="${3:-bfd}"
SCRIPT_DIR="scripts_clean_colossus/shuff-dyck"
read -r -a SIZES <<< "${SIZES:-100 10}"

export PPT_NAMESPACE="${PPT_NAMESPACE:-francesca9805}"

LANG_HYPHEN="${LANG_CODE//_/-}"

step() { echo ""; echo "════════════════════════════════════════════════════════"; echo " $* [$LANG_HYPHEN]"; echo "════════════════════════════════════════════════════════"; echo ""; }

for SIZE in "${SIZES[@]}"; do
    step "Packed (${PACKING_VARIANT}) Dp PPT, seeds ${SEEDS:-10 3407 455} — ${LANG_HYPHEN}-${SIZE}mb model (same- + cross-size data)"
    bash "$SCRIPT_DIR/04_train_packed_dp.sh" "goldfish-models/${LANG_CODE}_${SIZE}mb" "$WANDB_PROJECT" "$PACKING_VARIANT"
done

echo ""
echo "[$LANG_HYPHEN] Done."
