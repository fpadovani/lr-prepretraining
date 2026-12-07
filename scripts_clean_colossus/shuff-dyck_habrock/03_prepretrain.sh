#!/bin/bash
# Pre-pretraining for a given language/size: 4 runs.
#   1. shuff-dyck same-size  (tokenized with model-size tokenizer)
#   2. shuff-dyck cross-size (tokenized with cross-size tokenizer)
#   3. Dp same-size  (data tokenized with model-size tokenizer)
#   4. Dp cross-size (data tokenized with the other-size tokenizer)
#
# Hub naming convention:
#   PPT checkpoints : fpadovani/{lang}-{model}mb-ppt-shuff-dyck
#                     fpadovani/{lang}-{model}mb-ppt-shuff-dyck-{cross-size}mb
#                     fpadovani/{lang}-{model}mb-ppt-Dp-{data_size}mb
#
# Usage:
#   bash scripts_clean/03_prepretrain.sh <tokenizer> [wandb_project]
#
# Examples:
#   bash scripts_clean/03_prepretrain.sh goldfish-models/eng_latn_10mb
#   bash scripts_clean/03_prepretrain.sh goldfish-models/eng_latn_100mb my_project

set -euo pipefail

# Credentials come from secrets.env (repo root, not in git)
[[ -f secrets.env ]] && { set -a; source secrets.env; set +a; }
export HF_TOKEN="${HF_TOKEN:-${HF_TOKEN_FPADOVANI:-}}"
export WANDB_API_KEY="${WANDB_API_KEY:-${WANDB_API_KEY_SHARED:-}}"

TOKENIZER="${1:-}"
if [[ -z "$TOKENIZER" ]]; then
    echo "Usage: $0 <tokenizer>  (e.g. goldfish-models/eng_latn_10mb)"
    exit 1
fi

# ── Derive language code and size ─────────────────────────────────────────────
BASE="${TOKENIZER#goldfish-models/}"   # eng_latn_10mb
SIZE_MB="${BASE##*_}"                  # 10mb
SIZE="${SIZE_MB%mb}"                   # 10
LANG="${BASE%_${SIZE_MB}}"            # eng_latn
LANG_HYPHEN="${LANG//_/-}"            # eng-latn

# Cross size: 10 <-> 100
if [[ "$SIZE" == "10" ]]; then
    CROSS_SIZE="100"
else
    CROSS_SIZE="10"
fi

# ── Language name (used in Dp repo names) ─────────────────────────────────────
case "$LANG" in
    eng_latn) LANG_NAME="english"    ;;
    tur_latn) LANG_NAME="turkish"    ;;
    isl_latn) LANG_NAME="icelandic"  ;;
    nld_latn) LANG_NAME="dutch"      ;;
    zho_hans) LANG_NAME="chinese"    ;;
    jpn_jpan) LANG_NAME="japanese"   ;;
    dan_latn) LANG_NAME="danish"     ;;
    ita_latn) LANG_NAME="italian"    ;;
    rus_cyrl) LANG_NAME="russian"    ;;
    hin_deva) LANG_NAME="hindi"      ;;
    urd_arab) LANG_NAME="urdu"       ;;
    ind_latn) LANG_NAME="indonesian" ;;
    eus_latn) LANG_NAME="basque"     ;;
    swa_latn) LANG_NAME="swahili"    ;;
    heb_hebr) LANG_NAME="hebrew"     ;;
    swe_latn) LANG_NAME="swedish"    ;;
    tam_taml) LANG_NAME="tamil"      ;;
    arb_arab) LANG_NAME="arabic"     ;;
    nor_latn) LANG_NAME="norwegian"  ;;
    *) echo "Unknown language code: $LANG"; exit 1 ;;
esac

WANDB_PROJECT="${2:-new_tokenizers}"

# ── Tokenized datasets (produced by 02_tokenize.sh) ──────────────────────────
DYCK_DATA="fpadovani/shuff-dyck-${LANG_HYPHEN}-${SIZE}mb"
DYCK_CROSS_DATA="fpadovani/shuff-dyck-${LANG_HYPHEN}-${CROSS_SIZE}mb"
DP_SAME_DATA="fpadovani/goldfish-Dp-${LANG_NAME}-${SIZE}mb-tokenized"
DP_CROSS_DATA="fpadovani/goldfish-Dp-${LANG_NAME}-${CROSS_SIZE}mb-tokenized"

LR="5e-4"
WARMUP_STEPS=1000
GRAD_ACCUM=2
SEEDS="[3407,455,10]"
PYTHON="${PYTHON:-.venv/bin/python}"

# Tokenizers: same-size and cross-size (data and model tokenizer must always match)
TOK_SAME="fpadovani/goldfish-tokenizer-${LANG_HYPHEN}-${SIZE}mb"
TOK_CROSS="fpadovani/goldfish-tokenizer-${LANG_HYPHEN}-${CROSS_SIZE}mb"

echo "Language      : $LANG_NAME  ($LANG_HYPHEN)"
echo "Model size    : ${SIZE}mb   Cross size: ${CROSS_SIZE}mb"
echo "Shuff-dyck    : $DYCK_DATA"
echo "Shuff-dyck x  : $DYCK_CROSS_DATA"
echo "Dp same       : $DP_SAME_DATA"
echo "Dp cross      : $DP_CROSS_DATA"
echo ""

ppt_run() {
    local RUN_NAME="$1"
    local DATA="$2"
    local TOK="$3"
    local STEP="$4"
    local TOTAL="$5"

    echo "[${STEP}/${TOTAL}] $RUN_NAME"
    CUDA_VISIBLE_DEVICES=0 "$PYTHON" train.py \
        --model_name      "$TOKENIZER" \
        --tokenizer_name  "$TOK" \
        --data_dir        "$DATA" \
        --output_dir      "./output/${RUN_NAME}" \
        --hub_model_id    "fpadovani/${RUN_NAME}" \
        --reinit          True \
        --bsz             16 \
        --lr              "$LR" \
        --warmup_steps    "$WARMUP_STEPS" \
        --gradient_accumulation_steps "$GRAD_ACCUM" \
        --max_steps       4000 \
        --save_steps      500 \
        --wandb_project   "$WANDB_PROJECT" \
        --wandb_run_name  "$RUN_NAME" \
        --seeds           "$SEEDS"
    rm -rf "./output/${RUN_NAME}"
    echo ""
}

# ── Run 1: shuff-dyck same-size ───────────────────────────────────────────────
ppt_run "${LANG_HYPHEN}-${SIZE}mb-ppt-shuff-dyck-${SIZE}mb" "$DYCK_DATA" "$TOK_SAME" 1 4

# ── Run 2: shuff-dyck cross-size ──────────────────────────────────────────────
ppt_run "${LANG_HYPHEN}-${SIZE}mb-ppt-shuff-dyck-${CROSS_SIZE}mb" "$DYCK_CROSS_DATA" "$TOK_CROSS" 2 4

