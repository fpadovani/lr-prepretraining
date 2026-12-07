#!/bin/bash
# Evaluate the 6 NL-trained models produced by 04_train.sh.
#
# Runs (4 PPT + 2 baselines):
#   1. {lang}-{model}mb-after-ppt-shuff-dyck-{model}mb-ckpt500_seed{N}  → dataset: model-size
#   2. {lang}-{model}mb-after-ppt-shuff-dyck-{cross}mb-ckpt500_seed{N}  → dataset: cross-size
#   3. {lang}-{model}mb-after-ppt-Dp-{model}mb-ckpt500_seed{N}          → dataset: model-size
#   4. {lang}-{model}mb-after-ppt-Dp-{cross}mb-ckpt500_seed{N}          → dataset: cross-size
#   5. {lang}-{model}mb-hu_seed{N}                                       → dataset: model-size
#   6. {lang}-{model}mb-model-{cross}mb-data-hu_seed{N}                  → dataset: cross-size
#
# The evaluation dataset (lang config) is determined by the data size used
# during NL training — the second size token in the model name.
#
# Results are saved to ./results/new_tokenizers/<model-name>/
#
# Usage:
#   bash scripts_clean/05_evaluation.sh <tokenizer>
#
# Examples:
#   bash scripts_clean/05_evaluation.sh goldfish-models/eng_latn_10mb

set -euo pipefail

source .venv/bin/activate

# Keep HF cache in a dedicated eval directory so it stays separate from
# training caches and can be cleaned after each model without side effects.
export HF_HOME="${HF_HOME:-/home/p318482/.cache/huggingface_eval}"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
mkdir -p "$HF_HOME"

TOKENIZER="${1:-}"
if [[ -z "$TOKENIZER" ]]; then
    echo "Usage: $0 <tokenizer> [wandb_project] [seed]  (e.g. goldfish-models/eng_latn_10mb '' 3407)"
    exit 1
fi

BASE="${TOKENIZER#goldfish-models/}"   # eng_latn_10mb
SIZE_MB="${BASE##*_}"                  # 10mb
SIZE="${SIZE_MB%mb}"                   # 10
LANG="${BASE%_${SIZE_MB}}"            # eng_latn
LANG_HYPHEN="${LANG//_/-}"            # eng-latn

if [[ "$SIZE" == "10" ]]; then
    CROSS_SIZE="100"
else
    CROSS_SIZE="10"
fi

SEED="${3:-3407}"
SEED_SUFFIX="_seed${SEED}"

RESULTS_BASE="./results/new_tokenizers/${SEED}"

# Map (lang code, data size) -> LANG_CONFIG key used by eval_checkpoint.py
lang_name_for() {
    local DATA_SIZE="$1"
    case "$LANG" in
        eng_latn) [[ "$DATA_SIZE" == "100" ]] && echo "english_100mb"    || echo "english"    ;;
        tur_latn) [[ "$DATA_SIZE" == "100" ]] && echo "turkish_100mb"    || echo "turkish"    ;;
        isl_latn) [[ "$DATA_SIZE" == "100" ]] && echo "icelandic_100mb"  || echo "icelandic"  ;;
        nld_latn) [[ "$DATA_SIZE" == "100" ]] && echo "dutch_100mb"      || echo "dutch"      ;;
        zho_hans) [[ "$DATA_SIZE" == "100" ]] && echo "chinese_100mb"    || echo "chinese"    ;;
        jpn_jpan) [[ "$DATA_SIZE" == "100" ]] && echo "japanese_100mb"   || echo "japanese"   ;;
        dan_latn) [[ "$DATA_SIZE" == "100" ]] && echo "danish_100mb"     || echo "danish"     ;;
        ita_latn) [[ "$DATA_SIZE" == "100" ]] && echo "italian_100mb"    || echo "italian"    ;;
        rus_cyrl) [[ "$DATA_SIZE" == "100" ]] && echo "russian_100mb"    || echo "russian"    ;;
        hin_deva) [[ "$DATA_SIZE" == "100" ]] && echo "hindi_100mb"      || echo "hindi"      ;;
        urd_arab) [[ "$DATA_SIZE" == "100" ]] && echo "urdu_100mb"       || echo "urdu"       ;;
        ind_latn) [[ "$DATA_SIZE" == "100" ]] && echo "indonesian_100mb" || echo "indonesian" ;;
        eus_latn) [[ "$DATA_SIZE" == "100" ]] && echo "basque_100mb"     || echo "basque"     ;;
        swa_latn) [[ "$DATA_SIZE" == "100" ]] && echo "swahili_100mb"    || echo "swahili"    ;;
        swe_latn) [[ "$DATA_SIZE" == "100" ]] && echo "swedish_100mb"    || echo "swedish"    ;;
        heb_hebr) [[ "$DATA_SIZE" == "100" ]] && echo "hebrew_100mb"     || echo "hebrew"     ;;
        tam_taml) [[ "$DATA_SIZE" == "100" ]] && echo "tamil_100mb"      || echo "tamil"      ;;
        arb_arab) [[ "$DATA_SIZE" == "100" ]] && echo "arabic_100mb"     || echo "arabic"     ;;
        nor_latn) [[ "$DATA_SIZE" == "100" ]] && echo "norwegian_100mb"  || echo "norwegian"  ;;
        *) echo "Unknown language code: $LANG" >&2; exit 1 ;;
    esac
}

repo_exists() {
    python -c "
from huggingface_hub import HfApi
try:
    HfApi().repo_info('$1')
    print('yes')
except Exception:
    print('no')
" 2>/dev/null
}

run_eval() {
    local REPO="$1"
    local LANG_NAME="$2"
    local SUBFOLDER="$3"
    local DATA_SIZE="$4"          # 10 or 100 — determines step_multiple
    local OUT_DIR="${RESULTS_BASE}/${LANG_HYPHEN}-${SIZE}mb/${SUBFOLDER}"

    # Match step_multiple to the save_steps used during training:
    #   10mb models save every 500 steps, 100mb every 3000 steps
    local STEP_MULT
    [[ "$DATA_SIZE" == "100" ]] && STEP_MULT=3000 || STEP_MULT=500

    if [[ "$(repo_exists "$REPO")" != "yes" ]]; then
        echo "=== Skipping $REPO (not found on Hub) ==="
        echo ""
        return 0
    fi

    echo "=== $REPO  [lang=$LANG_NAME, step_mult=$STEP_MULT] -> $OUT_DIR ==="
    python eval_checkpoint.py eval_all \
        --model_dir       "$REPO" \
        --lang            "$LANG_NAME" \
        --base_output_dir "$OUT_DIR" \
        --bsz             32 \
        --step_multiple   "$STEP_MULT" \
        --do_benchmark    True \
        --do_multiblimp   False \
        --do_posh         False

    echo ""
}

echo "Model tokenizer : $TOKENIZER  (${SIZE}mb)"
echo "Cross size      : ${CROSS_SIZE}mb"
echo "Results dir     : ${RESULTS_BASE}/${LANG_HYPHEN}-${SIZE}mb/"
echo ""

# ── PPT runs ──────────────────────────────────────────────────────────────────
run_eval \
    "fpadovani/${LANG_HYPHEN}-${SIZE}mb-after-ppt-shuff-dyck-${SIZE}mb-ckpt500${SEED_SUFFIX}" \
    "$(lang_name_for "$SIZE")" \
    "after-shuff-dyck-${SIZE}mb" "$SIZE"

run_eval \
    "fpadovani/${LANG_HYPHEN}-${SIZE}mb-after-ppt-shuff-dyck-${CROSS_SIZE}mb-ckpt500${SEED_SUFFIX}" \
    "$(lang_name_for "$CROSS_SIZE")" \
    "after-shuff-dyck-${CROSS_SIZE}mb" "$CROSS_SIZE"

run_eval \
    "fpadovani/${LANG_HYPHEN}-${SIZE}mb-after-ppt-Dp-${SIZE}mb-ckpt500${SEED_SUFFIX}" \
    "$(lang_name_for "$SIZE")" \
    "after-in-domain-${SIZE}mb" "$SIZE"

run_eval \
    "fpadovani/${LANG_HYPHEN}-${SIZE}mb-after-ppt-Dp-${CROSS_SIZE}mb-ckpt500${SEED_SUFFIX}" \
    "$(lang_name_for "$CROSS_SIZE")" \
    "after-in-domain-${CROSS_SIZE}mb" "$CROSS_SIZE"

# ── Baselines ─────────────────────────────────────────────────────────────────
run_eval \
    "fpadovani/${LANG_HYPHEN}-${SIZE}mb-${SIZE}mb${SEED_SUFFIX}" \
    "$(lang_name_for "$SIZE")" \
    "baseline-${SIZE}mb" "$SIZE"

run_eval \
    "fpadovani/${LANG_HYPHEN}-${SIZE}mb-${CROSS_SIZE}mb${SEED_SUFFIX}" \
    "$(lang_name_for "$CROSS_SIZE")" \
    "baseline-${CROSS_SIZE}mb" "$CROSS_SIZE"