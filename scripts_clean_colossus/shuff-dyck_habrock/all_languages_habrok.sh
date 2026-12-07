#!/bin/bash
#SBATCH --job-name=all_lang_pipeline
#SBATCH --output=logs/all_languages_%j.out
#SBATCH --error=logs/all_languages_%j.err
#SBATCH --time=00:10:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --account=users
#SBATCH --gpus-per-node=rtx_pro_6000:1

# Runs the full pipeline (PPT → NL training → evaluation) for all languages
# with confirmed tokenizers, excluding English and Turkish (run separately).
#
# Languages included (14):
#   isl_latn  dan_latn  nld_latn  ita_latn  zho_hans
#   jpn_jpan  rus_cyrl  hin_deva  urd_arab
#   ind_latn  eus_latn  swa_latn  heb_hebr  swe_latn
#
# Submit with:
#   sbatch scripts_clean_colossus/all_languages_habrok.sh

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

mkdir -p logs

module purge
module load Python/3.11.5-GCCcore-13.2.0
module load CUDA/12.4.0

# Credentials come from secrets.env (repo root, not in git)
[[ -f secrets.env ]] && { set -a; source secrets.env; set +a; }
export HF_TOKEN="${HF_TOKEN_FPADOVANI:-}"
export WANDB_API_KEY="${WANDB_API_KEY_SHARED:-}"
export HF_HOME=/scratch/p318482/hf_cache
export HF_DATASETS_CACHE=/scratch/p318482/hf_cache/datasets

source .venv/bin/activate

LANGUAGES=(
nor_latn
)

for LANG in "${LANGUAGES[@]}"; do
    echo ""
    echo "████████████████████████████████████████████████████████"
    echo "  Starting language: $LANG"
    echo "████████████████████████████████████████████████████████"
    echo ""
    bash scripts_clean_colossus/shuff-dyck/lang_run.sh "$LANG" "new_tokenizers"
done

echo ""
echo "All languages completed."