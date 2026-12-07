#!/bin/bash
#SBATCH --job-name=ppt_art_lang_dutch
#SBATCH --output=logs/ppt_art_lang_dutch_%j.out
#SBATCH --error=logs/ppt_art_lang_dutch_%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --account=users
#SBATCH --gpus-per-node=rtx_pro_6000:1

# Usage:
#   sbatch scripts_clean_colossus/03b_prepretrain_art_lang_dutch_slurm.sh [wandb_project]
#
# Dutch artificial-language PPT — sanity check for Dutch NL target.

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

bash scripts_clean_colossus/art-lang/03b_prepretrain_art_lang_dutch.sh "$WANDB_PROJECT"
