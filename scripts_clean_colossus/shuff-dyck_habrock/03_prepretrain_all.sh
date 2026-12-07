#!/bin/bash
#SBATCH --job-name=prepretrain_all
#SBATCH --output=logs/prepretrain_all_%j.out
#SBATCH --error=logs/prepretrain_all_%j.err
#SBATCH --time=96:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1

# Run pre-pretraining (3 runs each) for all 16 languages x 2 sizes.
#
# Usage:
#   sbatch scripts_clean/03_prepretrain_all.sh
#   bash   scripts_clean/03_prepretrain_all.sh

set -euo pipefail

mkdir -p logs

module load Python/3.11.5-GCCcore-13.2.0 2>/dev/null || true

# Credentials come from secrets.env (repo root, not in git)
[[ -f secrets.env ]] && { set -a; source secrets.env; set +a; }
export HF_TOKEN="${HF_TOKEN_FPADOVANI:-}"
export WANDB_API_KEY="${WANDB_API_KEY_SHARED:-}"

source .venv/bin/activate

LANGUAGES=(
    eng_latn tur_latn dan_latn nld_latn
    isl_latn rus_cyrl jpn_jpan zho_hans
    ita_latn swe_latn hin_deva ind_latn
    eus_latn heb_hebr swa_latn urd_arab
)

SIZES=(10mb 100mb)

for LANG in "${LANGUAGES[@]}"; do
    for SIZE in "${SIZES[@]}"; do
        echo "════════════════════════════════════════════"
        echo "  Pre-pretraining  ${LANG}  ${SIZE}"
        echo "════════════════════════════════════════════"
        bash scripts_clean/03_prepretrain.sh "goldfish-models/${LANG}_${SIZE%mb}"
        echo ""
    done
done

echo "All pre-pretraining runs complete."