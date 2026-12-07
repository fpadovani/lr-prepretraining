#!/bin/bash
#SBATCH --job-name=all_lang_pipeline
#SBATCH --output=logs/all_languages_%j.out
#SBATCH --error=logs/all_languages_%j.err
#SBATCH --time=16:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=rtx_pro_6000:1


# Runs NL training (04_train_lang.sh, i.e. 04_train.sh for both model sizes)
# for every language given (default: all 19), serially within this one SLURM
# job. Runs already on the Hub are skipped, so only missing ones are trained.
# The PPT checkpoints must already exist (03_prepretrain_all.sh).
#
# Hub accounts / W&B projects are set per condition inside 04_train.sh
# (all output -> francesca9805; fpadovani's public storage quota is
# exhausted. shuff-dyck + baseline: W&B "new_tokenizers"; bfdiso Dp:
# W&B "new-tokenizers").
#
# Submit with:
#   sbatch scripts_clean_colossus/shuff-dyck/04_train_all_habrok.sh                    # all 19
#   sbatch scripts_clean_colossus/shuff-dyck/04_train_all_habrok.sh dan_latn swe_latn  # a subset
#   NL=dp sbatch scripts_clean_colossus/shuff-dyck/04_train_all_habrok.sh dan_latn     # only Dp NL runs

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

mkdir -p logs

module purge
module load Python/3.11.5-GCCcore-13.2.0
module load CUDA/12.4.0

[[ -f secrets.env ]] && source secrets.env
export WANDB_API_KEY="$WANDB_API_KEY_SHARED"
export HF_HOME=/scratch/p318482/hf_cache
export HF_DATASETS_CACHE=/scratch/p318482/hf_cache/datasets
# Keep Python's tempfile off the tiny system /tmp — scratch under the HF cache.
export TMPDIR="$HF_HOME/tmp"
export TMP="$TMPDIR" TEMP="$TMPDIR"
mkdir -p "$TMPDIR"

source .venv/bin/activate

ALL=(eng_latn tur_latn dan_latn nld_latn isl_latn rus_cyrl jpn_jpan zho_hans ita_latn swe_latn
     hin_deva ind_latn eus_latn heb_hebr swa_latn urd_arab tam_taml arb_arab nor_latn)
if [[ $# -gt 0 ]]; then LANGUAGES=("$@"); else LANGUAGES=("${ALL[@]}"); fi

for LANG in "${LANGUAGES[@]}"; do
    echo ""
    echo "████████████████████████████████████████████████████████"
    echo "  Starting language: $LANG"
    echo "████████████████████████████████████████████████████████"
    echo ""
    bash scripts_clean_colossus/shuff-dyck/04_train_lang.sh "$LANG"
done

echo ""
echo "All languages completed."
