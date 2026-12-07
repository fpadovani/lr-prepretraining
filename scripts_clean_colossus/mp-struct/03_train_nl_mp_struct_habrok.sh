#!/bin/bash
#SBATCH --job-name=nl_mp_struct
#SBATCH --output=logs/nl_mp_struct_%j.out
#SBATCH --error=logs/nl_mp_struct_%j.err
#SBATCH --time=10:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --account=users
#SBATCH --gpus-per-node=rtx_pro_6000:1

# SLURM wrapper for 03_train_nl_mp_struct.sh: 10-epoch NL training of the
# 100mb models on 100mb data after MP-STRUCT PPT (PPT_VARIANT: mp-struct, default;
# mp-struct-core; mp-struct-bcc), for the languages given as arguments
# (default: all languages of the variant), seeds 10 / 455 / 3407.
#
# One 100mb/100mb run is ~100-120k steps, so submit one job per language (or
# a few languages) to stay inside the 24h limit. Finished runs are skipped,
# so a job that hits the limit can simply be resubmitted.
#
# Submit with:
#   sbatch scripts_clean_colossus/mp-struct/03_train_nl_mp_struct_habrok.sh eng_latn
#   for L in eng_latn tur_latn dan_latn; do sbatch scripts_clean_colossus/mp-struct/03_train_nl_mp_struct_habrok.sh $L; done
#   PPT_VARIANT=mp-struct-core sbatch scripts_clean_colossus/mp-struct/03_train_nl_mp_struct_habrok.sh eng_latn
#   PPT_VARIANT=mp-struct-bcc sbatch scripts_clean_colossus/mp-struct/03_train_nl_mp_struct_habrok.sh zho_hans
#   SEEDS="10" sbatch scripts_clean_colossus/mp-struct/03_train_nl_mp_struct_habrok.sh eng_latn

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

export HF_HOME=/scratch/p318482/hf_cache
export HF_DATASETS_CACHE=/scratch/p318482/hf_cache/datasets
# Keep Python's tempfile off the tiny system /tmp — scratch under the HF cache.
export TMPDIR="$HF_HOME/tmp"
export TMP="$TMPDIR" TEMP="$TMPDIR"
mkdir -p "$TMPDIR"

echo "PPT variant: ${PPT_VARIANT:-mp-struct}   languages: ${*:-all}   seeds: ${SEEDS:-10 455 3407}"
bash scripts_clean_colossus/mp-struct/03_train_nl_mp_struct.sh "$@"
