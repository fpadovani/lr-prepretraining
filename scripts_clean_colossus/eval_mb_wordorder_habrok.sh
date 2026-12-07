#!/bin/bash
#SBATCH --job-name=eval_mb_wordorder
#SBATCH --output=logs/eval_mb_wordorder_%A_%a.out
#SBATCH --error=logs/eval_mb_wordorder_%A_%a.err
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --account=users
#SBATCH --gpus-per-node=rtx_pro_6000:1
#SBATCH --array=1-4

# SLURM job array for eval_mb_wordorder.sh: task i runs part i of N (N = number of array tasks).
# Finished files are skipped, so a task that hits the time limit can simply be resubmitted.
#
#   sbatch scripts_clean_colossus/eval_mb_wordorder_habrok.sh
#   sbatch --export=ALL,LANGS="rus swe tur" scripts_clean_colossus/eval_mb_wordorder_habrok.sh
#   sbatch --export=ALL,NPARTS=4 --array=2 scripts_clean_colossus/eval_mb_wordorder_habrok.sh   # only part 2 of 4

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

PART="${SLURM_ARRAY_TASK_ID:-1}"
NPARTS="${NPARTS:-${SLURM_ARRAY_TASK_COUNT:-1}}"
export HF_HOME="/scratch/p318482/hf_cache_eval_wo_${SLURM_JOB_ID}"
trap 'rm -rf "$HF_HOME"' EXIT

echo "Part ${PART}/${NPARTS}   job: ${SLURM_JOB_ID}   node: $(hostname)"
bash scripts_clean_colossus/eval_mb_wordorder.sh "$PART" "$NPARTS"
