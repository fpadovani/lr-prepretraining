#!/bin/bash
#SBATCH --job-name=all_lang_packed_dp
#SBATCH --output=logs/all_languages_packed_%j.out
#SBATCH --error=logs/all_languages_packed_%j.err
#SBATCH --time=10:50:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --account=users
#SBATCH --gpus-per-node=rtx_pro_6000:1


set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

mkdir -p logs

PACKING_VARIANT="${1:-bfd}"
export SIZES="${2:-100 10}"

export HF_HOME=/scratch/p318482/hf_cache
export HF_DATASETS_CACHE=/scratch/p318482/hf_cache/datasets
# Keep Python's tempfile off the tiny system /tmp — scratch under the HF cache.
export TMPDIR="$HF_HOME/tmp"
export TMP="$TMPDIR" TEMP="$TMPDIR"
mkdir -p "$TMPDIR"

LANGUAGES=(
nor_latn
)

echo "Packing variant: $PACKING_VARIANT   model sizes: $SIZES   seeds: ${SEEDS:-10 3407 455}"

for LANG in "${LANGUAGES[@]}"; do
    echo ""
    echo "████████████████████████████████████████████████████████"
    echo "  Starting language: $LANG"
    echo "████████████████████████████████████████████████████████"
    echo ""
    bash scripts_clean_colossus/shuff-dyck/lang_run_packed_dp.sh "$LANG" "new-tokenizers" "$PACKING_VARIANT"
done

echo ""
echo "All languages completed."
