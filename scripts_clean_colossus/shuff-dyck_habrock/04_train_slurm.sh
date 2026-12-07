#!/bin/bash
#SBATCH --job-name=train_nl
#SBATCH --output=logs/train_nl_%j.out
#SBATCH --error=logs/train_nl_%j.err
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --account=users
#SBATCH --gpus-per-node=rtx_pro_6000:1

# Usage:
#   sbatch scripts_clean/04_train_slurm.sh <tokenizer> [wandb_project]
#
# Examples:
#   sbatch scripts_clean/04_train_slurm.sh goldfish-models/eng_latn_10mb
#   sbatch scripts_clean/04_train_slurm.sh goldfish-models/eng_latn_10mb my_project
#
# Runs 9 sequential training jobs (baseline + 4 shuff-dyck ckpts + 4 Dp ckpts).
# Adjust --time if needed: ~3-5h per run → ~30-45h total.

TOKENIZER="${1:-}"
if [[ -z "$TOKENIZER" ]]; then
    echo "Usage: sbatch $0 <tokenizer> [wandb_project]  (e.g. goldfish-models/eng_latn_10mb)"
    exit 1
fi
WANDB_PROJECT="${2:-}"
echo "TOKENIZER=$TOKENIZER"
echo "WANDB_PROJECT=$WANDB_PROJECT"

mkdir -p logs

module load Python/3.11.5-GCCcore-13.2.0
module load CUDA/12.6.0

# Credentials come from secrets.env (repo root, not in git)
[[ -f secrets.env ]] && { set -a; source secrets.env; set +a; }
export WANDB_API_KEY="${WANDB_API_KEY_SHARED:-}"
export HF_HOME=/scratch/p318482/hf_cache
export HF_DATASETS_CACHE=/scratch/p318482/hf_cache/datasets
export HF_TOKEN="${HF_TOKEN_FPADOVANI:-}"

source .venv/bin/activate

bash scripts_clean/04_train.sh "$TOKENIZER" "$WANDB_PROJECT"
