#!/bin/bash
# Tokenize the 600k-row artificial-language corpora (one *.txt per language x word order,
# generated in fpadovani/artificial-languages-generation) with the new-lexicon word-level
# tokenizer and push them to the Hub (francesca9805):
#
#   mode                          input folder (artificial_languages/...)   Hub dataset
#   --new-lexicon-uniform-600k    target_samples_newlex_uniform_600k/        francesca9805/art-lang-uniform-<language>-<wo>
#   --new-lexicon-zipf-600k       target_samples_newlex_zipf_1_600k/         francesca9805/art-lang-zipfian-<language>-<wo>
#   --new-lexicon-loglinear-600k  target_samples_newlex_log_linear_600k/     francesca9805/art-lang-loglinear-<language>-<wo>
#
#   e.g. English_complBefore_01110101.txt -> francesca9805/art-lang-uniform-english-before
#
# Usage (from the repo root; one or more modes, default all three):
#   bash scripts_clean_colossus/art-lang/02_tokenize_artificial_lang.sh
#   bash scripts_clean_colossus/art-lang/02_tokenize_artificial_lang.sh --new-lexicon-loglinear-600k

set -euo pipefail

# Credentials come from secrets.env (repo root, not in git); datasets are pushed to francesca9805
[[ -f secrets.env ]] && { set -a; source secrets.env; set +a; }
export HF_TOKEN="${HF_TOKEN_FRANCESCA:-${HF_TOKEN:-}}"

# Same tokenizer as the PPT runs (03b_prepretrain_art_lang.sh); vocab 1379
TOKENIZER="fpadovani/artificial-lang-tokenizer-new-lexicon"

MODES=("$@")
[[ ${#MODES[@]} -eq 0 ]] && MODES=(--new-lexicon-uniform-600k --new-lexicon-zipf-600k --new-lexicon-loglinear-600k)

for MODE in "${MODES[@]}"; do
    case "$MODE" in
        --new-lexicon-uniform-600k)   DIR="artificial_languages/target_samples_newlex_uniform_600k";    PREFIX="francesca9805/art-lang-uniform"   ;;
        --new-lexicon-zipf-600k)      DIR="artificial_languages/target_samples_newlex_zipf_1_600k";     PREFIX="francesca9805/art-lang-zipfian"   ;;
        --new-lexicon-loglinear-600k) DIR="artificial_languages/target_samples_newlex_log_linear_600k"; PREFIX="francesca9805/art-lang-loglinear" ;;
        *) echo "Unknown mode: $MODE (expected --new-lexicon-{uniform,zipf,loglinear}-600k)" >&2; exit 1 ;;
    esac
    if ! compgen -G "$DIR/*.txt" >/dev/null; then
        echo "No *.txt files in $DIR" >&2; exit 1
    fi

    echo "══ $MODE: $DIR -> ${PREFIX}-<language>-<wo>  (tokenizer $TOKENIZER) ══"
    for txt_file in "$DIR"/*.txt; do
        base=$(basename "$txt_file" .txt)                                   # English_complBefore_01110101
        lang=$(echo "${base%%_*}" | tr '[:upper:]' '[:lower:]')              # english
        wo=$(echo "$base" | cut -d_ -f2 | sed 's/compl//' | tr '[:upper:]' '[:lower:]')   # before
        hub_repo="${PREFIX}-${lang}-${wo}"

        echo "── $txt_file -> $hub_repo"
        python -m src.utils cache_data \
            --dataset_name   "$txt_file" \
            --out_dir        "$hub_repo" \
            --tokenizer_name "$TOKENIZER" \
            --push_to_hub    True
    done
done

echo "All files tokenized and pushed to the Hub."
