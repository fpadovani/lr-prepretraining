#!/bin/bash
#SBATCH --job-name=eval_nl
#SBATCH --output=logs/eval_nl_%j.out
#SBATCH --error=logs/eval_nl_%j.err
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --account=users
#SBATCH --gpus-per-node=a100:1

# SLURM wrapper for 05_evaluation.sh: evaluates the NL models trained by
# 04_train.sh for the given language(s) (positional args; default: all 19).
# SEEDS and CONDS (and any other env var 05_evaluation.sh reads -- MODEL_SIZES,
# DATA_SIZES, STEP_MULTIPLE, REDUCTION, MULTIBLIMP_ONLY, BATCH_SIZE, DRY_RUN)
# are passed straight through from the submitting shell's environment.
#
# Both scripts only compute results that are missing, so a job that hits the
# time limit can simply be resubmitted with the same command.
#
# Submit with (from the repo root):
#   sbatch scripts_clean_colossus/shuff-dyck_new/05_evaluation_slurm.sh urd_arab
#   SEEDS="10" CONDS="baseline dyck" sbatch scripts_clean_colossus/shuff-dyck_new/05_evaluation_slurm.sh urd_arab
#   SEEDS="10" sbatch scripts_clean_colossus/shuff-dyck_new/05_evaluation_slurm.sh tam_taml arb_arab
#   DRY_RUN=1 sbatch scripts_clean_colossus/shuff-dyck_new/05_evaluation_slurm.sh nor_latn
#
# If setting the variables right before `sbatch` doesn't seem to reach the
# job, pass them explicitly instead, which always works regardless of shell:
#   sbatch --export=ALL,SEEDS=10,CONDS="baseline dyck" scripts_clean_colossus/shuff-dyck_new/05_evaluation_slurm.sh urd_arab

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

# Per-job cache on /scratch (not the home quota), removed when the job ends.
export HF_HOME="/scratch/p318482/hf_cache_eval_${SLURM_JOB_ID}"
trap 'echo "Removing cache folder $HF_HOME ..."; rm -rf "$HF_HOME"' EXIT

echo "Languages: ${*:-all 19}   conditions: ${CONDS:-baseline dyck dp}   seeds: ${SEEDS:-10 455 3407}   job: ${SLURM_JOB_ID}   node: $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

bash scripts_clean_colossus/shuff-dyck_new/05_evaluation.sh "$@"
