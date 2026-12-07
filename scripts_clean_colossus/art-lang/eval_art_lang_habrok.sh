#!/bin/bash
#SBATCH --job-name=eval_art_lang
#SBATCH --output=logs/eval_art_lang_%j.out
#SBATCH --error=logs/eval_art_lang_%j.err
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --account=users
#SBATCH --gpus-per-node=rtx_pro_6000:1

# SLURM wrapper for eval_art_lang.sh on Habrok: evaluates the art-lang NL
# models (francesca9805/<lang>-100mb-after-wc-...-ckpt500-packed-bfdiso_seed<N>)
# of one language (or all, without argument). Results go to
#   ./results/art_lang_final/<seed>/<lang>-100mb/after-wc-...-packed-bfdiso/
# in the Habrok copy of the repo; copy them back to colossus afterwards.
#
# Already evaluated checkpoints are skipped, so a job that hits the 24h limit
# can simply be resubmitted.
#
# Submit with (from the repo root on Habrok):
#   sbatch scripts_clean_colossus/art-lang/eval_art_lang_habrok.sh ita_latn
#   for L in ita_latn tur_latn nld_latn; do sbatch scripts_clean_colossus/art-lang/eval_art_lang_habrok.sh $L; done
#   STEP_MULTIPLE=12000 sbatch scripts_clean_colossus/art-lang/eval_art_lang_habrok.sh zho_hans   # new checkpoints every 12000 steps + last

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

# Per-job cache on /scratch (not the home quota), removed when the job ends.
export HF_HOME="/scratch/p318482/hf_cache_eval_${SLURM_JOB_ID}"
trap 'echo "Removing cache folder $HF_HOME ..."; rm -rf "$HF_HOME"' EXIT

echo "Language: ${1:-all}   job: ${SLURM_JOB_ID}   node: $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
bash scripts_clean_colossus/art-lang/eval_art_lang.sh "${1:-all}"
