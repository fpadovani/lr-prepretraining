#!/bin/bash
#SBATCH --job-name=ppt_wc
#SBATCH --output=logs/ppt_wc_%j.out
#SBATCH --error=logs/ppt_wc_%j.err
#SBATCH --time=2-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --account=users
#SBATCH --gpus-per-node=rtx_pro_6000:1

# Usage:
#   sbatch scripts_clean_colossus/art-lang/03b_prepretrain_art_lang_slurm.sh [wandb_project] [lang_filter]
#
# "white_cotterell" PPT set: 19 languages (22 lang x word-order pairs, since
# swa/zho/eus each train both orders) x 2 dataset variants x 3 seeds, 4000
# steps each, WITH bfd packing. Pushed to francesca9805 (see
# 03b_prepretrain_art_lang.sh's HUB_ACCOUNT).
# Pass a lang_filter (any of: eng nld jpn swe dan swa zho eus isl tur ind urd
# hin ita rus heb nor arb tam) as the 2nd arg to split the work across jobs —
# submit one sbatch call per language to run them in parallel instead of one
# long serial job.

WANDB_PROJECT="${1:-new-tokenizers}"
LANG_FILTER="${2:-all}"

mkdir -p logs

module load Python/3.11.5-GCCcore-13.2.0
module load CUDA/12.6.0

[[ -f secrets.env ]] && source secrets.env
export WANDB_API_KEY="$WANDB_API_KEY_SHARED"
export HF_HOME=/scratch/p318482/hf_cache
export HF_DATASETS_CACHE=/scratch/p318482/hf_cache/datasets
# Keep Python's tempfile off the tiny system /tmp — scratch under the HF cache.
export TMPDIR="$HF_HOME/tmp"
export TMP="$TMPDIR" TEMP="$TMPDIR"
mkdir -p "$TMPDIR"
export HF_TOKEN="$HF_TOKEN_FRANCESCA"

source .venv/bin/activate

bash scripts_clean_colossus/art-lang/03b_prepretrain_art_lang.sh "$WANDB_PROJECT" "$LANG_FILTER"
