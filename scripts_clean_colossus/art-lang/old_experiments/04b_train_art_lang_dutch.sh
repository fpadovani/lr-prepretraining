#!/bin/bash
# NL training (Dutch) after Dutch artificial-language PPT, produced by
# 03b_prepretrain_art_lang_dutch.sh — 6 lexical-frequency/case conditions x 3 seeds
# = 18 runs. Each starts from checkpoint-500 of fpadovani/ppt-<dataset>-100mb_seed{S}
# and continues on Dutch NL data, matching PPT seed -> NL seed (a seed-3407 NL run
# always starts from the seed-3407 PPT checkpoint, never a different seed). Embeddings
# are re-initialized to match the Dutch NL tokenizer (reinit_embeddings=True).
#
# 6 PPT datasets (same names as in 03b_prepretrain_art_lang_dutch.sh):
#   nld_uniform
#   nld_zipf
#   nld_zipf_fix_zijn
#   nld_heavy_uniform
#   nld_heavy_zipf
#   nld_heavy_zipf_fix_zijn
#
# Each seed is a SEPARATE train.py call (--seeds "[S]", one element) because every seed
# needs its own distinct PPT source checkpoint — train.py can only load one --model_name
# per call. The seed is therefore embedded directly in the run name below rather than
# relying on train.py's automatic _seed suffix, which only fires when --seeds has 2+
# elements (see train.py's `multi_seed = len(seed_list) > 1`); with a single-element list
# multi_seed is False and no suffix would be added, so separate calls without an explicit
# suffix would collide on the same Hub repo. (Same pattern as 04b_train_art_lang.sh.)
#
# Hub repos produced:
#   fpadovani/nld-100mb-after-<dataset>-ckpt500_seed{3407,10,455}
#
# Usage:
#   bash scripts_clean_colossus/art-lang/04b_train_art_lang_dutch.sh [wandb_project]

set -euo pipefail

# Credentials come from secrets.env (repo root, not in git)
[[ -f secrets.env ]] && { set -a; source secrets.env; set +a; }
export HF_TOKEN="${HF_TOKEN:-${HF_TOKEN_FPADOVANI:-}}"
export WANDB_API_KEY="${WANDB_API_KEY:-${WANDB_API_KEY_SHARED:-}}"

WANDB_PROJECT="${1:-white_cotterell}"

DATASETS=(
    nld_uniform
    nld_zipf
    nld_zipf_fix_zijn
    nld_heavy_uniform
    nld_heavy_zipf
    nld_heavy_zipf_fix_zijn
)
SEEDS=(3407 10 455)

LR="5e-4"
WARMUP_STEPS=1000
GRAD_ACCUM=2
SAVE_STEPS=3000
GPU="${GPU:-0}"
PYTHON="${PYTHON:-.venv/bin/python}"
PPT_SUBFOLDER="checkpoint-500"

# NL dataset and tokenizer (same-size: model and data share the same tokenizer)
NL_DATA="fpadovani/goldfish-nld-latn-100mb-tokenized"
NL_TOK="fpadovani/goldfish-tokenizer-nld-latn-100mb"

TOTAL_RUNS=$(( ${#DATASETS[@]} * ${#SEEDS[@]} ))

echo "NL data      : $NL_DATA"
echo "NL tokenizer : $NL_TOK"
echo "Datasets     : ${DATASETS[*]}"
echo "Seeds        : ${SEEDS[*]}"
echo "W&B project  : $WANDB_PROJECT"
echo "Total runs   : $TOTAL_RUNS"
echo ""

# Compute total steps: 10 epochs over the training set, effective batch size 32
TOTAL_STEPS=$("$PYTHON" - <<EOF
from datasets import load_dataset
n = len(load_dataset("$NL_DATA")["train"])
print((n // 32) * 10)
EOF
)
echo "Total steps : $TOTAL_STEPS  (10 epochs, batch 32)"
echo ""

repo_exists() {
    python -c "
from huggingface_hub import HfApi
try:
    HfApi().repo_info('$1')
    print('yes')
except Exception:
    print('no')
" 2>/dev/null
}

train_run() {
    local RUN_NAME="$1"
    local PPT_MODEL="$2"
    local SEED="$3"
    local STEP="$4"

    if [[ "$(repo_exists "$PPT_MODEL")" != "yes" ]]; then
        echo "=== [${STEP}/${TOTAL_RUNS}] Skipping $RUN_NAME — PPT source $PPT_MODEL not found on Hub ==="
        echo ""
        return 0
    fi

    echo "=== [${STEP}/${TOTAL_RUNS}] $RUN_NAME  <- ${PPT_MODEL}/${PPT_SUBFOLDER}  (seed ${SEED}) ==="
    CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" train.py \
        --model_name      "$PPT_MODEL" \
        --subfolder       "$PPT_SUBFOLDER" \
        --tokenizer_name  "$NL_TOK" \
        --data_dir        "$NL_DATA" \
        --output_dir      "./output/${RUN_NAME}" \
        --hub_model_id    "fpadovani/${RUN_NAME}" \
        --reinit          False \
        --reinit_embeddings True \
        --bsz             16 \
        --lr              "$LR" \
        --warmup_steps    "$WARMUP_STEPS" \
        --gradient_accumulation_steps "$GRAD_ACCUM" \
        --max_steps       "$TOTAL_STEPS" \
        --save_steps      "$SAVE_STEPS" \
        --use_flash_attention False \
        --wandb_project   "$WANDB_PROJECT" \
        --wandb_run_name  "$RUN_NAME" \
        --seeds           "[${SEED}]"
    rm -rf "./output/${RUN_NAME}"*
    echo ""
}

step=0
for ds in "${DATASETS[@]}"; do
    for s in "${SEEDS[@]}"; do
        step=$(( step + 1 ))
        RUN_NAME="nld-100mb-after-${ds}-ckpt500_seed${s}"
        PPT_MODEL="fpadovani/ppt-${ds}-100mb_seed${s}"
        train_run "$RUN_NAME" "$PPT_MODEL" "$s" "$step"
    done
done

echo "Done. Hub repos:"
for ds in "${DATASETS[@]}"; do
    for s in "${SEEDS[@]}"; do
        echo "  fpadovani/nld-100mb-after-${ds}-ckpt500_seed${s}"
    done
done
