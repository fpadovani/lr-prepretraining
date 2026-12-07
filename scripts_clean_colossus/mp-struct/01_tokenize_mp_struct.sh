#!/bin/bash
# Tokenize an MP-STRUCT pre-pretraining corpus with the Goldfish tokenizer of each language and push it
# to the Hub. PPT_VARIANT picks the corpus (generate them first, see "Pre-pretraining data" in the README):
#
#   PPT_VARIANT      input file                                      languages          Hub dataset
#   mp-struct        data/mp_struct/mp_struct_ids_600000_512.txt      all 19             <account>/mp-struct-<lang>-<size>mb
#   mp-struct-core   data/mp_struct_core/mp_struct_core_ids.txt       all 19             <account>/mp-struct-core-<lang>-<size>mb
#   mp-struct-bcc    data/bcc/bcc_<english|dutch|chinese>_ids.txt     eng, nld, zho      <account>/mp-struct-bcc-<lang>-<size>mb
#
# Each corpus has 600,000 rows of space-separated symbol ids; every id is one Goldfish token in all 19
# tokenizers, and cache_data truncates to 512 ([CLS] + 510 ids + [SEP]), as for shuff-dyck
# (500 PPT steps x 32 rows x 512 = 8,192,000 tokens).
#
# New datasets are pushed to francesca9805 (fpadovani's Hub storage is full); a dataset already on the
# Hub under either account is skipped (the original mp-struct ones are on fpadovani, 02_prepretrain_mp_struct.sh
# looks in both). The HF cache (several GB per language) is removed after each language.
#
# Usage (from the repo root):
#   PPT_VARIANT=mp-struct      bash scripts_clean_colossus/mp-struct/01_tokenize_mp_struct.sh [lang_code ...]
#   PPT_VARIANT=mp-struct-core bash scripts_clean_colossus/mp-struct/01_tokenize_mp_struct.sh
#   PPT_VARIANT=mp-struct-bcc  bash scripts_clean_colossus/mp-struct/01_tokenize_mp_struct.sh   # eng, nld, zho
#     lang_code : e.g. eng_latn tur_latn (default: all languages of the variant)
#   SIZES="10 100" ...   # tokenizer sizes (default: 100)
#   DRY_RUN=1 ...        # list what would be done

set -euo pipefail

source .venv/bin/activate
[[ -f secrets.env ]] && { set -a; source secrets.env; set +a; }
export HF_TOKEN="$HF_TOKEN_FRANCESCA"   # new datasets go to francesca9805

PPT_VARIANT="${PPT_VARIANT:-mp-struct}"
DRY_RUN="${DRY_RUN:-0}"
read -ra SIZES <<< "${SIZES:-100}"

ALL_19=(eng_latn tur_latn dan_latn nld_latn isl_latn rus_cyrl jpn_jpan zho_hans ita_latn swe_latn
        hin_deva ind_latn eus_latn heb_hebr swa_latn urd_arab tam_taml arb_arab nor_latn)
case "$PPT_VARIANT" in
    mp-struct)      DEFAULT_LANGS=("${ALL_19[@]}") ;;
    mp-struct-core) DEFAULT_LANGS=("${ALL_19[@]}") ;;
    mp-struct-bcc)  DEFAULT_LANGS=(eng_latn nld_latn zho_hans) ;;
    *) echo "Unknown PPT_VARIANT: $PPT_VARIANT (expected mp-struct, mp-struct-core or mp-struct-bcc)" >&2; exit 1 ;;
esac
if [[ $# -gt 0 ]]; then LANGUAGES=("$@"); else LANGUAGES=("${DEFAULT_LANGS[@]}"); fi

# data_file <lang>: the corpus of $PPT_VARIANT for this language
data_file() {
    case "$PPT_VARIANT" in
        mp-struct)      echo "data/mp_struct/mp_struct_ids_600000_512.txt" ;;
        mp-struct-core) echo "data/mp_struct_core/mp_struct_core_ids.txt" ;;
        mp-struct-bcc)
            case "$1" in
                eng_latn) echo "data/bcc/bcc_english_ids.txt" ;;
                nld_latn) echo "data/bcc/bcc_dutch_ids.txt"   ;;
                zho_hans) echo "data/bcc/bcc_chinese_ids.txt" ;;
                *) echo "MP-STRUCT-BCC exists only for eng_latn, nld_latn, zho_hans (got $1)" >&2; return 1 ;;
            esac ;;
    esac
}

# Own cache folder on /scratch, removed at the end (and after every language)
if [[ -z "${HF_HOME:-}" ]]; then
    export HF_HOME="/scratch/p318482/hf_cache_${PPT_VARIANT}_$$"
    trap 'echo "Removing cache folder $HF_HOME ..."; rm -rf "$HF_HOME"' EXIT
fi
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TMPDIR="${HF_HOME}/tmp"
export TMP="$TMPDIR" TEMP="$TMPDIR"
mkdir -p "$HF_HOME" "$TMPDIR"

dataset_exists() {
    python -c "
from huggingface_hub import HfApi
try:
    HfApi().dataset_info('$1'); print('yes')
except Exception:
    print('no')
" 2>/dev/null
}

echo "PPT variant: $PPT_VARIANT   languages: ${LANGUAGES[*]}   sizes: ${SIZES[*]}mb"

for LANG in "${LANGUAGES[@]}"; do
    LANG_HYPHEN="${LANG//_/-}"
    DATA_FILE=$(data_file "$LANG")
    for SIZE in "${SIZES[@]}"; do
        NAME="${PPT_VARIANT}-${LANG_HYPHEN}-${SIZE}mb"
        OUT="francesca9805/${NAME}"
        TOK="fpadovani/goldfish-tokenizer-${LANG_HYPHEN}-${SIZE}mb"
        echo ""
        if [[ "$(dataset_exists "$OUT")" == "yes" || "$(dataset_exists "fpadovani/${NAME}")" == "yes" ]]; then
            echo "=== ${NAME} already on the Hub (francesca9805 or fpadovani), skipping ==="
            continue
        fi
        echo "=== $DATA_FILE -> $OUT  (tokenizer $TOK) ==="
        if [[ ! -f "$DATA_FILE" ]]; then
            echo "Data file not found: $DATA_FILE (generate it first, see the README)" >&2
            exit 1
        fi
        [[ "$DRY_RUN" == "1" ]] && continue

        python -m src.utils cache_data \
            --dataset_name   "$DATA_FILE" \
            --out_dir        "$OUT" \
            --tokenizer_name "$TOK" \
            --push_to_hub    True

        echo "Clearing HF cache ..."
        rm -rf "${HF_HOME:?}/datasets" "${HF_HOME:?}/hub" "${HF_HOME:?}/tmp"/* || true
    done
done

echo ""
echo "Done: ${PPT_VARIANT} tokenization (${LANGUAGES[*]}; sizes ${SIZES[*]}mb)"
