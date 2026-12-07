#!/bin/bash
# PPT on artificial languages — "white_cotterell" experiment set, seed77 grammar variant.
#
# Same grammar as the main english_100mb artificial language, but the lexicon/sentence
# sample was regenerated with a different seed (77), for both frequency distributions.
# 2 dataset variants x 5 seeds (89, 657, 231, 12, 5), 4000 steps each, checkpoint every
# 500 steps. English only — no seed77 data exists for nld/jpn.
#
# Dataset variants (data_dir → tokenizer):
#   uniform-newlex-77 : fpadovani/artificial-lang-newlexicon-seed77-english-before → fpadovani/artificial-lang-tokenizer-new-lexicon (vocab 1379)
#   zipf-newlex-77    : fpadovani/al-seed77-english-before                         → fpadovani/artificial-lang-tokenizer-new-lexicon (vocab 1379)
#
# Architecture: goldfish-models/eng_latn_100mb config, reinit=True (all weights random;
# embeddings resized to the tokenizer's vocab).
#
# Hub repos produced (seed appended by train.py):
#   fpadovani/ppt-wc-uniform-newlex-77-eng-100mb_seed{S}
#   fpadovani/ppt-wc-zipf-newlex-77-eng-100mb_seed{S}
#
# Usage:
#   bash scripts_clean_colossus/art-lang/03b_prepretrain_art_lang_77.sh [wandb_project]
#     wandb_project : default "white_cotterell"

set -euo pipefail

# Credentials come from secrets.env (repo root, not in git)
[[ -f secrets.env ]] && { set -a; source secrets.env; set +a; }
export HF_TOKEN="${HF_TOKEN:-${HF_TOKEN_FPADOVANI:-}}"
export WANDB_API_KEY="${WANDB_API_KEY:-${WANDB_API_KEY_SHARED:-}}"

ARCH_TEMPLATE="goldfish-models/eng_latn_100mb"
TOK_NEWLEX="fpadovani/artificial-lang-tokenizer-new-lexicon"

WANDB_PROJECT="${1:-white_cotterell}"

SEEDS="[3407, 455, 10, 89, 657, 231, 12, 5, 99, 13]"
MAX_STEPS=4000
SAVE_STEPS=500
LR="5e-4"
WARMUP_STEPS=1000
GRAD_ACCUM=2
BSZ=16
GPU="${GPU:-0}"
PYTHON="${PYTHON:-.venv/bin/python}"

VARIANTS=("uniform-newlex-77" "zipf-newlex-77")

data_for() {
    case "$1" in
        uniform-newlex-77) echo "fpadovani/artificial-lang-newlexicon-seed77-english-before" ;;
        zipf-newlex-77)    echo "fpadovani/al-seed77-english-before" ;;
    esac
}

TOTAL=${#VARIANTS[@]}
echo "Arch template : $ARCH_TEMPLATE"
echo "W&B project   : $WANDB_PROJECT"
echo "Seeds         : $SEEDS"
echo "Steps         : $MAX_STEPS  (save every $SAVE_STEPS)"
echo "Models        : $TOTAL  (x5 seeds = $(( TOTAL * 5 )) training runs)"
echo ""

ppt_run() {
    local RUN_NAME="$1" DATA="$2" TOK="$3" STEP="$4"

    echo "──────────────────────────────────────────────"
    echo "[${STEP}/${TOTAL}] $RUN_NAME"
    echo "  data      : $DATA"
    echo "  tokenizer : $TOK"

    CUDA_VISIBLE_DEVICES=${GPU} "$PYTHON" train.py \
        --model_name      "$ARCH_TEMPLATE" \
        --tokenizer_name  "$TOK" \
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
for variant in "${VARIANTS[@]}"; do
    data=$(data_for "$variant")
    run_name="ppt-wc-${variant%-77}-77-eng-100mb"
    step=$(( step + 1 ))
    ppt_run "$run_name" "$data" "$TOK_NEWLEX" "$step"
done

SEED_LIST=$(echo "$SEEDS" | tr -d '[]' | tr ',' ' ')
echo "Done. Checkpoints on Hub (checkpoint-500 … 4000):"
for variant in "${VARIANTS[@]}"; do
    run_name="ppt-wc-${variant%-77}-77-eng-100mb"
    for s in $SEED_LIST; do
        echo "  fpadovani/${run_name}_seed${s}"
    done
done
