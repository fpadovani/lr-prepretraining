#!/bin/bash
#SBATCH --job-name=train_art_lang_dutch
#SBATCH --output=logs/train_art_lang_dutch_%j.out
#SBATCH --error=logs/train_art_lang_dutch_%j.err
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --account=users
#SBATCH --gpus-per-node=rtx_pro_6000:1

# NL training (Dutch) after Dutch artificial-language PPT — 18 runs (6 lexical/case
# conditions x 3 seeds, each matched PPT-seed -> NL-seed). See
# 04b_train_art_lang_dutch.sh for the full breakdown. Requires the
# 03b_prepretrain_art_lang_dutch.sh PPT checkpoints to already be on the Hub before
# submitting.
#
# Usage:
#   sbatch scripts_clean_colossus/art-lang/04b_train_art_lang_dutch_slurm.sh [wandb_project]
#
# Examples:
#   sbatch scripts_clean_colossus/art-lang/04b_train_art_lang_dutch_slurm.sh
#   sbatch scripts_clean_colossus/art-lang/04b_train_art_lang_dutch_slurm.sh white_cotterell

WANDB_PROJECT="${1:-white_cotterell}"

mkdir -p logs

module load Python/3.11.5-GCCcore-13.2.0
module load CUDA/12.6.0

# Credentials come from secrets.env (repo root, not in git)
[[ -f secrets.env ]] && { set -a; source secrets.env; set +a; }
export WANDB_API_KEY="${WANDB_API_KEY_SHARED:-}"
export HF_HOME=/scratch/p318482/hf_cache
export HF_DATASETS_CACHE=/scratch/p318482/hf_cache/datasets
# Keep Python's tempfile off the tiny system /tmp — scratch under the HF cache.
export TMPDIR="$HF_HOME/tmp"
export TMP="$TMPDIR" TEMP="$TMPDIR"
mkdir -p "$TMPDIR"
export HF_TOKEN="${HF_TOKEN_FPADOVANI:-}"

source .venv/bin/activate

bash scripts_clean_colossus/art-lang/04b_train_art_lang_dutch.sh "$WANDB_PROJECT"
