#!/bin/bash
# Tokenize natural language (train/valid + Dp) and shuff-dyck data for a given tokenizer.
#
# Usage:
#   bash scripts_clean_colossus/shuff-dyck/02_tokenize.sh <tokenizer>
#
# Examples:
#   bash scripts_clean_colossus/shuff-dyck/02_tokenize.sh goldfish-models/eng_latn_10mb
#   bash scripts_clean_colossus/shuff-dyck/02_tokenize.sh goldfish-models/tur_latn_10mb

set -euo pipefail

TOKENIZER="${1:-}"
if [[ -z "$TOKENIZER" ]]; then
    echo "Usage: $0 <tokenizer>  (e.g. goldfish-models/eng_latn_10mb)"
    exit 1
fi

# Derive language code and size from tokenizer name (e.g. goldfish-models/eng_latn_10mb)
BASE="${TOKENIZER#goldfish-models/}"   # eng_latn_10mb
SIZE_MB="${BASE##*_}"                  # 10mb
SIZE="${SIZE_MB%mb}"                   # 10
LANG="${BASE%_${SIZE_MB}}"            # eng_latn
LANG_HYPHEN="${LANG//_/-}"            # eng-latn (hyphens for HF repo names)

# Map language code -> lowercase English name (used in Dp repo names)
case "$LANG" in
    eng_latn) LANG_NAME="english"   ;;
    tur_latn) LANG_NAME="turkish"   ;;
    isl_latn) LANG_NAME="icelandic" ;;
    nld_latn) LANG_NAME="dutch"     ;;
    zho_hans) LANG_NAME="chinese"   ;;
    jpn_jpan) LANG_NAME="japanese"  ;;
    dan_latn) LANG_NAME="danish"    ;;
    ita_latn) LANG_NAME="italian"   ;;
    rus_cyrl) LANG_NAME="russian"   ;;
    hin_deva) LANG_NAME="hindi"     ;;
    urd_arab) LANG_NAME="urdu"      ;;
    ind_latn) LANG_NAME="indonesian";;
    eus_latn) LANG_NAME="basque"    ;;
    tam_taml) LANG_NAME="tamil"     ;;
    swa_latn) LANG_NAME="swahili"   ;;
    heb_hebr) LANG_NAME="hebrew"    ;;
    swe_latn) LANG_NAME="swedish"   ;;
    arb_arab) LANG_NAME="arabic"    ;;
    nor_latn) LANG_NAME="norwegian" ;;
    *) echo "Unknown language code: $LANG"; exit 1 ;;
esac

NL_DATASET="fpadovani/goldfish-${LANG_HYPHEN}-${SIZE}mb"
DP_DATASET="fpadovani/goldfish-Dp-${LANG_NAME}-${SIZE}mb"
DYCK_DATASET="data/shuff_dyck_512/dyck_sequences_cross_serial_64_0.51.txt"

# Tokenizer trained in-house — separate from the goldfish model weights
HF_TOKENIZER="fpadovani/goldfish-tokenizer-${LANG_HYPHEN}-${SIZE}mb"

echo "Tokenizer : $HF_TOKENIZER"
echo "Language  : $LANG  |  Size: ${SIZE}mb"
echo ""

# Step 1 — tokenize natural language train/valid split
echo "[1/3] Tokenizing $NL_DATASET ..."
python -m src.utils cache_data \
    --dataset_name "$NL_DATASET" \
    --out_dir "${NL_DATASET}-tokenized" \
    --tokenizer_name "$HF_TOKENIZER" \
    --push_to_hub True

# Step 2 — tokenize Dp in-domain split (15% of train)
echo "[2/3] Tokenizing $DP_DATASET ..."
python -m src.utils cache_data \
    --dataset_name "$DP_DATASET" \
    --out_dir "${DP_DATASET}-tokenized" \
    --tokenizer_name "$HF_TOKENIZER" \
    --max_train_pct 15 \
    --push_to_hub True

# Step 3 — tokenize shuff-dyck with this language's tokenizer
echo "[3/3] Tokenizing shuff-dyck ..."
python -m src.utils cache_data \
    --dataset_name "$DYCK_DATASET" \
    --out_dir "fpadovani/shuff-dyck-${LANG_HYPHEN}-${SIZE}mb" \
    --tokenizer_name "$HF_TOKENIZER" \
    --push_to_hub True