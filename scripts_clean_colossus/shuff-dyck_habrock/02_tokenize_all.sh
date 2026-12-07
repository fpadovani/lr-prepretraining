#!/bin/bash
#SBATCH --job-name=tokenize_all
#SBATCH --output=logs/tokenize_all_%j.out
#SBATCH --error=logs/tokenize_all_%j.err
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus-per-node=rtx_pro_6000:1


# Tokenize NL + Dp + shuff-dyck for all 19 languages x 2 sizes.
# HF cache is cleared after every language to avoid filling disk.
#
# Usage:
#   sbatch scripts_clean_colossus/shuff-dyck/02_tokenize_all.sh
#   bash   scripts_clean_colossus/shuff-dyck/02_tokenize_all.sh

set -euo pipefail

mkdir -p logs

module load Python/3.11.5-GCCcore-13.2.0 2>/dev/null || true

[[ -f secrets.env ]] && source secrets.env
export HF_TOKEN="$HF_TOKEN_FPADOVANI"

source .venv/bin/activate

HF_CACHE="${HF_HOME:-$HOME/.cache/huggingface}"

# Keep Python's tempfile off the tiny system /tmp — scratch under the HF cache.
export TMPDIR="$HF_CACHE/tmp"
export TMP="$TMPDIR" TEMP="$TMPDIR"
mkdir -p "$TMPDIR"

LANGUAGES=(
    eng_latn tur_latn dan_latn nld_latn
    isl_latn rus_cyrl jpn_jpan zho_hans
    ita_latn swe_latn hin_deva ind_latn
    eus_latn heb_hebr swa_latn urd_arab
    tam_taml arb_arab nor_latn
)

SIZES=(10mb 100mb)

lang_count=0

for LANG in "${LANGUAGES[@]}"; do
    for SIZE in "${SIZES[@]}"; do
        echo "════════════════════════════════"
        echo "  ${LANG}  ${SIZE}"
        echo "════════════════════════════════"
        bash scripts_clean_colossus/shuff-dyck/02_tokenize.sh "goldfish-models/${LANG}_${SIZE%mb}"
    done

    echo ""
    echo "==== Clearing HF cache ===="
    rm -rf "${HF_CACHE:?}"
    echo "==== Cache cleared ===="
    echo ""
done

echo "All languages tokenized."