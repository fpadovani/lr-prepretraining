#!/bin/bash
# Download goldfish train/valid data and Dp (in-domain) data for a given language and size.
#
# Usage:
#   bash scripts_clean_colossus/shuff-dyck/01_download_data_from_fishfood.sh <language> <train_mb> <valid_mb> [dp_mb]
#
# Arguments:
#   language  : English | Turkish | Icelandic | Dutch | Chinese | Japanese |
#               Danish | Italian | Russian | Hindi | Urdu | Hebrew | Indonesian |
#               Basque | Tamil | Arabic | Norwegian | Swahili | Swedish
#   train_mb  : MB of training data  (e.g. 10 or 100)
#   valid_mb  : MB of validation data (e.g. 1 or 10)
#   dp_mb     : MB of in-domain Dp data (default: 1000)
#
# Total data downloaded = train_mb + valid_mb + dp_mb
#
# Examples:
#   bash scripts_clean_colossus/shuff-dyck/01_download_data_from_fishfood.sh English 10 1
#   bash scripts_clean_colossus/shuff-dyck/01_download_data_from_fishfood.sh English 10 1 1000
#   bash scripts_clean_colossus/shuff-dyck/01_download_data_from_fishfood.sh English 100 10 1000
#
# Pushing to the Hub needs a write token: HF_TOKEN_FPADOVANI from secrets.env (repo root, not in
# git) if that file exists, otherwise an HF_TOKEN already set or a `huggingface-cli login`.

set -euo pipefail

# Run from the repo root (python -m src.* and secrets.env are resolved from there)
cd "$(dirname "$0")/../.."

# Load secrets.env if present, without echoing it; keep any HF_TOKEN already set otherwise
if [[ -f secrets.env ]]; then
    set -a; source secrets.env; set +a
fi
if [[ -n "${HF_TOKEN_FPADOVANI:-}" ]]; then
    export HF_TOKEN="$HF_TOKEN_FPADOVANI"
fi

LANGUAGE="${1:-}"
TRAIN_MB="${2:-}"
VALID_MB="${3:-}"
DP_SIZE_MB="${4:-1000}"

if [[ -z "$LANGUAGE" || -z "$TRAIN_MB" || -z "$VALID_MB" ]]; then
    echo "Usage: $0 <language> <train_mb> <valid_mb> [dp_size_mb]"
    exit 1
fi

# Map language name -> fish-food code
case "$LANGUAGE" in
    English)    LANG="eng_latn"; LANG_NAME="english"    ;;
    Turkish)    LANG="tur_latn"; LANG_NAME="turkish"    ;;
    Icelandic)  LANG="isl_latn"; LANG_NAME="icelandic"  ;;
    Dutch)      LANG="nld_latn"; LANG_NAME="dutch"      ;;
    Chinese)    LANG="zho_hans"; LANG_NAME="chinese"    ;;
    Japanese)   LANG="jpn_jpan"; LANG_NAME="japanese"   ;;
    Danish)     LANG="dan_latn"; LANG_NAME="danish"     ;;
    Italian)    LANG="ita_latn"; LANG_NAME="italian"    ;;
    Russian)    LANG="rus_cyrl"; LANG_NAME="russian"    ;;
    Hindi)      LANG="hin_deva"; LANG_NAME="hindi"      ;;
    Urdu)       LANG="urd_arab"; LANG_NAME="urdu"       ;;
    Hebrew)     LANG="heb_hebr"; LANG_NAME="hebrew"     ;;
    Indonesian) LANG="ind_latn"; LANG_NAME="indonesian" ;;
    Basque)     LANG="eus_latn"; LANG_NAME="basque"     ;;
    Tamil)      LANG="tam_taml"; LANG_NAME="tamil"      ;;
    Arabic)      LANG="arb_arab"; LANG_NAME="arabic"      ;;
    Norwegian)    LANG="nor_latn"; LANG_NAME="norwegian"    ;;
    Swahili)    LANG="swa_latn"; LANG_NAME="swahili"    ;;
    Swedish)    LANG="swe_latn"; LANG_NAME="swedish"    ;;
    *)
        echo "Unknown language: $LANGUAGE"
        echo "Choose from: English Turkish Icelandic Dutch Chinese Japanese Danish Italian Russian Hindi Urdu Hebrew Indonesian Basque Tamil Arabic Norwegian Swahili Swedish"
        exit 1 ;;
esac

SKIP_MB=$(python3 -c "print($TRAIN_MB + $VALID_MB)")

echo "Language : $LANGUAGE ($LANG)"
echo "Train    : ${TRAIN_MB} mb | Valid: ${VALID_MB} mb | Skip for Dp: ${SKIP_MB} mb"
echo "Dp size  : ${DP_SIZE_MB} mb"
echo ""

# Step 1 — small train/validation split
python -m src.download_goldfish_data \
    --lang "$LANG" \
    --train_mb "$TRAIN_MB" \
    --valid_mb "$VALID_MB"

# Step 2 — large in-domain Dp split
# Output name: goldfish-Dp-<lang_name>-<train_mb>mb  (e.g. goldfish-Dp-chinese-10mb)
python -m src.download_goldfish_Dp_data \
    --lang "$LANG" \
    --skip_mb "$SKIP_MB" \
    --target_mb "$DP_SIZE_MB" \
    --output_repo "fpadovani/goldfish-Dp-${LANG_NAME}-${TRAIN_MB}mb"
