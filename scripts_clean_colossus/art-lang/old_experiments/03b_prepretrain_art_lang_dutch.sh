#!/bin/bash
# PPT on Dutch artificial language — sanity-check track, all lexical-frequency conditions.
#
# Run name deliberately embeds the exact Hub dataset name (no derived/abbreviated
# aliasing) so there is never any ambiguity about which corpus a checkpoint came from.
#
# 6 datasets (produced by 02_tokenize_artificial_lang.sh --dutch-sanity), 3 seeds each:
#   ppt-nld_uniform-100mb              ← fpadovani/nld_uniform
#   ppt-nld_zipf-100mb                 ← fpadovani/nld_zipf
#   ppt-nld_zipf_fix_zijn-100mb        ← fpadovani/nld_zipf_fix_zijn
#   ppt-nld_heavy_uniform-100mb        ← fpadovani/nld_heavy_uniform
#   ppt-nld_heavy_zipf-100mb           ← fpadovani/nld_heavy_zipf
#   ppt-nld_heavy_zipf_fix_zijn-100mb  ← fpadovani/nld_heavy_zipf_fix_zijn
#
# Architecture: goldfish-models/nld_latn_100mb config, reinit=True (all weights random;
# embeddings resized to the Dutch tokenizer's vocab).
# 4000 steps, checkpoint pushed every 500. train.py appends _seed{S} per seed.
#
# Hub repos produced:
#   fpadovani/ppt-<dataset>-100mb_seed{3407,455,10}   (checkpoint-500 … 4000)
#
# Usage:
#   bash scripts_clean_colossus/art-lang/03b_prepretrain_art_lang_dutch.sh [wandb_project]

set -euo pipefail

# Credentials come from secrets.env (repo root, not in git)
[[ -f secrets.env ]] && { set -a; source secrets.env; set +a; }
export HF_TOKEN="${HF_TOKEN:-${HF_TOKEN_FPADOVANI:-}}"
export WANDB_API_KEY="${WANDB_API_KEY:-${WANDB_API_KEY_SHARED:-}}"

ARCH_TEMPLATE="goldfish-models/nld_latn_100mb"
ART_LANG_TOK="fpadovani/artificial-lang-tokenizer-dutch"
WANDB_PROJECT="${1:-white_cotterell}"

SEEDS="[3407, 455, 10]"
MAX_STEPS=4000
SAVE_STEPS=500
LR="5e-4"
WARMUP_STEPS=1000
GRAD_ACCUM=2
BSZ=16
GPU="${GPU:-0}"
PYTHON="${PYTHON:-.venv/bin/python}"

DATASETS=(
    "nld_uniform"
    "nld_zipf"
    "nld_zipf_fix_zijn"
    "nld_heavy_uniform"
    "nld_heavy_zipf"
    "nld_heavy_zipf_fix_zijn"
)

SEED_LIST=$(echo "$SEEDS" | tr -d '[] ' | tr ',' ' ')
TOTAL=${#DATASETS[@]}

echo "Arch template : $ARCH_TEMPLATE"
echo "Tokenizer     : $ART_LANG_TOK"
echo "W&B project   : $WANDB_PROJECT"
echo "Seeds         : $SEED_LIST"
echo "Steps         : $MAX_STEPS  (save every $SAVE_STEPS)"
echo "Datasets      : $TOTAL  (x3 seeds = $(( TOTAL * 3 )) training runs)"
echo ""

ppt_run() {
    local RUN_NAME="$1" DATA="$2" STEP="$3"

    echo "──────────────────────────────────────────────"
    echo "[${STEP}/${TOTAL}] $RUN_NAME  ← $DATA"
    CUDA_VISIBLE_DEVICES=${GPU} "$PYTHON" train.py \
        --model_name      "$ARCH_TEMPLATE" \
        --tokenizer_name  "$ART_LANG_TOK" \
        --data_dir        "$DATA" \
        --output_dir      "./output/${RUN_NAME}" \
        --hub_model_id    "fpadovani/${RUN_NAME}" \
        --reinit          True \
        --bsz             "$BSZ" \
        --lr              "$LR" \
        --warmup_steps    "$WARMUP_STEPS" \
        --gradient_accumulation_steps "$GRAD_ACCUM" \
        --max_steps       "$MAX_STEPS" \
        --save_steps      "$SAVE_STEPS" \
        --wandb_project   "$WANDB_PROJECT" \
        --wandb_run_name  "$RUN_NAME" \
        --seeds           "$SEEDS"
    rm -rf "./output/${RUN_NAME}"*
    echo ""
}

step=0
for ds in "${DATASETS[@]}"; do
    step=$(( step + 1 ))
    ppt_run "ppt-${ds}-100mb" "fpadovani/${ds}" "$step"
done

echo "Done. Checkpoints on Hub (checkpoint-500 … 4000):"
for ds in "${DATASETS[@]}"; do
    for _s in $SEED_LIST; do
        echo "  fpadovani/ppt-${ds}-100mb_seed${_s}"
    done
done
