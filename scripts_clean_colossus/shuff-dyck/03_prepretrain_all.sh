#!/bin/bash
# Runs 03_prepretrain.sh for all 19 languages x both model sizes (finished seeds are skipped).
# The HF cache is cleared after every language.
#
# Usage:
#   bash scripts_clean_colossus/shuff-dyck/03_prepretrain_all.sh [lang_code ...]   # default: all 19
# Env: as 03_prepretrain.sh (PPT, SEEDS, WANDB_PROJECT, CUDA_VISIBLE_DEVICES), SIZES="10 100"
#   e.g. PPT=dp bash scripts_clean_colossus/shuff-dyck/03_prepretrain_all.sh tur_latn

set -euo pipefail

source .venv/bin/activate
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface_ppt}"
mkdir -p "$HF_HOME" logs

ALL=(eng_latn tur_latn dan_latn nld_latn isl_latn rus_cyrl jpn_jpan zho_hans ita_latn swe_latn
     hin_deva ind_latn eus_latn heb_hebr swa_latn urd_arab tam_taml arb_arab nor_latn)
if [[ $# -gt 0 ]]; then LANGUAGES=("$@"); else LANGUAGES=("${ALL[@]}"); fi
read -ra SIZES <<< "${SIZES:-10 100}"

for LANG in "${LANGUAGES[@]}"; do
    for SIZE in "${SIZES[@]}"; do
        echo ""; echo "████ PPT ${LANG} ${SIZE}mb ████"
        bash scripts_clean_colossus/shuff-dyck/03_prepretrain.sh "goldfish-models/${LANG}_${SIZE}mb"
    done
    rm -rf "${HF_HOME}/datasets" "${HF_HOME}/hub"
done

echo ""; echo "All pre-pretraining runs complete."
