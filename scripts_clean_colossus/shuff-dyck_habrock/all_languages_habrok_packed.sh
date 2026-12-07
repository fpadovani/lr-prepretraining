#!/bin/bash
#SBATCH --job-name=all_lang_packed_dp
#SBATCH --output=logs/all_languages_packed_%j.out
#SBATCH --error=logs/all_languages_packed_%j.err
#SBATCH --time=10:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --account=users
#SBATCH --gpus-per-node=rtx_pro_6000:1

# Runs the packed in-domain (Dp) NL-training-only pipeline (lang_run_packed_dp.sh)
# for all languages listed below. Unlike all_languages_habrok.sh, this does NOT
# run pretraining — it assumes the packed Dp-PPT checkpoints (checkpoint-500,
# pushed to francesca9805) of the chosen packing variant already exist for each
# language, for all 4 architecture x data-size combinations and all seeds.
#
# Arguments (passed through by sbatch):
#   $1  packing variant: bfd | wrapped | bfdiso   (default: bfd)
#   $2  model sizes to run, quoted: "100 10" | "100" | "10"   (default: "100 10")
# Seeds: set SEEDS in the environment, e.g. SEEDS="10 455" sbatch ... (default: 10 3407 455)
#
# NL training itself is NOT packed, so it needs neither flash attention nor
# train.py's --isolate_packed; only the bfdiso PPT runs did.
#
# 04_train_packed_dp.sh runs python via the host .venv directly (PYTHON=
# .venv/bin/python), NOT an Apptainer container.
#
# Submit with (one job per model size keeps each job well inside 24h):
#   sbatch scripts_clean_colossus/shuff-dyck/all_languages_habrok_packed.sh bfdiso "100"
#   sbatch scripts_clean_colossus/shuff-dyck/all_languages_habrok_packed.sh bfdiso "10"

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
