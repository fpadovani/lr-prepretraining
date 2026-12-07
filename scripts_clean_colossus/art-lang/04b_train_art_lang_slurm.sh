#!/bin/bash
#SBATCH --job-name=train_art_lang
#SBATCH --output=logs/train_art_lang_%j.out
#SBATCH --error=logs/train_art_lang_%j.err
#SBATCH --time=4:50:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=34G
#SBATCH --account=users
#SBATCH --gpus-per-node=rtx_pro_6000:1

# NL training after "wc" artificial-language PPT (uniform-newlex only for now),
# one language per submission -- 1 run per seed (3 total) for single-word-order
# languages, 2 per seed (6 total) for swa/zho/eus (both word orders pretrained).
# See 04b_train_art_lang.sh for the full breakdown. Requires the current
# 03b_prepretrain_art_lang.sh's "ppt-wc-*-packed-bfd_seed{S}" PPT checkpoints
# (under francesca9805) to already be on the Hub for this language before
# submitting -- 04b_train_art_lang.sh skips (not errors) any PPT source it
# can't find, so submitting early just runs fewer than the full set.
#
# Usage:
#   sbatch scripts_clean_colossus/art-lang/04b_train_art_lang_slurm.sh <tokenizer> [wandb_project]
#
# Examples:
#   sbatch scripts_clean_colossus/art-lang/04b_train_art_lang_slurm.sh goldfish-models/nor_latn_100mb
#   sbatch scripts_clean_colossus/art-lang/04b_train_art_lang_slurm.sh goldfish-models/swa_latn_100mb
#   sbatch scripts_clean_colossus/art-lang/04b_train_art_lang_slurm.sh goldfish-models/eng_latn_100mb new-tokenizers
#
# Cross-language sanity check (NL language != artificial-language PPT language):
# give the PPT language as the 3rd argument. Runs are then named
# <lang>-100mb-after-wc-from-<ppt_lang>-..., separate from the normal runs:
#   sbatch --time=2-00:00:00 scripts_clean_colossus/art-lang/04b_train_art_lang_slurm.sh goldfish-models/eng_latn_100mb new-tokenizers jpn
#   sbatch --time=2-00:00:00 scripts_clean_colossus/art-lang/04b_train_art_lang_slurm.sh goldfish-models/jpn_jpan_100mb new-tokenizers eng
#
# Env (passed through by sbatch): CONDITIONS (default uniform-newlex), SEEDS
# (default 3407), FORCE=1 to retrain a run that is already complete on the Hub
# (otherwise skipped, so finished models are never overwritten).

TOKENIZER="${1:-}"
if [[ -z "$TOKENIZER" ]]; then
    echo "Usage: sbatch $0 <tokenizer> [wandb_project]  (e.g. goldfish-models/nld_latn_100mb)"
    exit 1
fi
WANDB_PROJECT="${2:-new-tokenizers}"
PPT_LANG_ARG="${3:-}"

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
# 04b_train_art_lang.sh forces its own francesca9805 HF_TOKEN unconditionally
# (it only ever pushes there), so nothing needs to be exported here -- left
# unset rather than set to a token that would just get overridden anyway.

source .venv/bin/activate

bash scripts_clean_colossus/art-lang/04b_train_art_lang.sh "$TOKENIZER" "$WANDB_PROJECT" $PPT_LANG_ARG
