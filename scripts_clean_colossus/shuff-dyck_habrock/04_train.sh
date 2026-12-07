#!/bin/bash
# NL training: 6 runs per model, WITH packing active (bfd strategy: sequences
# are bin-packed into max_seq_length blocks, never split mid-sentence).
#   PPT runs (start from checkpoint-500):
#   1. same-size NL data  +  same-size shuff-dyck PPT
#   2. cross-size NL data +  cross-size shuff-dyck PPT
#   3. same-size NL data  +  same-size Dp PPT
#   4. cross-size NL data +  cross-size Dp PPT
#   Baselines (reinit=True, no PPT checkpoint):
#   5. same-size NL data  (random init)
#   6. cross-size NL data (random init)
#
# "same-size" means NL data was tokenized with the model's own tokenizer;
# "cross-size" means NL data was tokenized with the other-size tokenizer.
# PPT checkpoints are loaded from HuggingFace Hub (subfolder checkpoint-500) —
# these are the existing, non-packed PPT checkpoints; only this NL-training
# stage packs its data.
#
# Packing removes most of the padding these (short, per-sentence) NL rows
# carry, so total steps for "10 epochs" are computed on the POST-packing row
# count, not the raw row count (packing shrinks row count ~5-7x). Run names
# get a "-packed" suffix so these don't overwrite the earlier non-packed runs
# on the Hub.
#
# Hub run naming:
#   PPT:      {lang}-{model}mb-after-ppt-{type}-{ppt_data}mb-packed-ckpt500_seed{N}
#   baseline: {lang}-{model}mb-{size}mb-packed / {lang}-{model}mb-{cross}mb-packed
#
# Usage:
#   bash scripts_clean/04_train.sh <tokenizer> [wandb_project]
#
# Examples:
#   bash scripts_clean/04_train.sh goldfish-models/eng_latn_10mb
#   bash scripts_clean/04_train.sh goldfish-models/eng_latn_100mb ppt_english

set -euo pipefail

# Credentials come from secrets.env (repo root, not in git)
[[ -f secrets.env ]] && { set -a; source secrets.env; set +a; }
export HF_TOKEN="${HF_TOKEN:-${HF_TOKEN_FRANCESCA:-}}"
export WANDB_API_KEY="${WANDB_API_KEY:-${WANDB_API_KEY_SHARED:-}}"

TOKENIZER="${1:-}"
if [[ -z "$TOKENIZER" ]]; then
    echo "Usage: $0 <tokenizer>  (e.g. goldfish-models/eng_latn_10mb)"
    exit 1
fi

# ── Derive names ──────────────────────────────────────────────────────────────
BASE="${TOKENIZER#goldfish-models/}"   # eng_latn_10mb
SIZE_MB="${BASE##*_}"                  # 10mb
SIZE="${SIZE_MB%mb}"                   # 10
LANG="${BASE%_${SIZE_MB}}"            # eng_latn
LANG_HYPHEN="${LANG//_/-}"            # eng-latn

if [[ "$SIZE" == "10" ]]; then
    CROSS_SIZE="100"
else
    CROSS_SIZE="10"
fi

WANDB_PROJECT="${2:-packing_languages}"
SEEDS_LIST="10 455"   # each seed's NL run loads that SAME seed's PPT checkpoint (see run loop below)

# Trained checkpoints are pushed under this account (must match HF_TOKEN's
# write scope). PPT source checkpoints below stay under fpadovani — those are
# public repos, read-only here, unaffected by which account HF_TOKEN belongs to.
HUB_NAMESPACE="francesca9805"

# ── Tokenizers ────────────────────────────────────────────────────────────────
TOK_SAME="fpadovani/goldfish-tokenizer-${LANG_HYPHEN}-${SIZE}mb"
TOK_CROSS="fpadovani/goldfish-tokenizer-${LANG_HYPHEN}-${CROSS_SIZE}mb"

# ── NL datasets (pre-tokenized, on Hub) ───────────────────────────────────────
NL_SAME="fpadovani/goldfish-${LANG_HYPHEN}-${SIZE}mb-tokenized"
NL_CROSS="fpadovani/goldfish-${LANG_HYPHEN}-${CROSS_SIZE}mb-tokenized"

# ── PPT Hub model IDs (checkpoint-500 subfolder) ─────────────────────────────
# PPT_* are recomputed per seed inside the run loop below (each seed has its
# own PPT checkpoint on the Hub) rather than fixed to a single seed up front.
PPT_SUBFOLDER="checkpoint-500"

# ── Shared hyperparameters ────────────────────────────────────────────────────
LR="5e-4"
WARMUP_STEPS=1000
GRAD_ACCUM=2
MAX_SEQ_LEN=512
PACKING_STRATEGY="bfd"

CONTAINER_IMG="/scratch/p318482/containers/pytorch-2.5.1-cu121.sif"
FLASH_ATTN_SITE="/scratch/p318482/flash_attn_site"
run_python() {
    
    apptainer exec --nv --bind /scratch:/scratch,/home3:/home3 \
        --env "PYTHONPATH=$FLASH_ATTN_SITE" \
        --env "HF_HUB_DISABLE_XET=1" \
        "$CONTAINER_IMG" python3 "$@"
}


TARGET_CHECKPOINTS=10

pack_steps_for() {
    local DATASET="$1"
    run_python - <<EOF
from datasets import load_dataset
from trl.data_utils import pack_dataset

ds = load_dataset("$DATASET")["train"]

packed = pack_dataset(ds, seq_length=$MAX_SEQ_LEN, strategy="$PACKING_STRATEGY")
new_steps = (len(packed) // 32) * 10

new_save_steps = max(50, round(new_steps / $TARGET_CHECKPOINTS / 50) * 50)
print(f"{new_steps} {new_save_steps}")
EOF
}

echo "Model tokenizer   : $TOKENIZER  (${SIZE}mb)"
echo "Cross size        : ${CROSS_SIZE}mb"
echo ""
echo "NL same-size      : $NL_SAME"
echo "NL cross-size     : $NL_CROSS"
echo ""
echo "Seeds             : $SEEDS_LIST  (PPT checkpoint subfolder: $PPT_SUBFOLDER)"
echo "Packing           : $PACKING_STRATEGY (max_length=$MAX_SEQ_LEN) — steps recomputed on packed row counts"
echo ""

read -r STEPS_SAME SAVE_SAME <<< "$(pack_steps_for "$NL_SAME")"
read -r STEPS_CROSS SAVE_CROSS <<< "$(pack_steps_for "$NL_CROSS")"

echo "Steps same-size   : $STEPS_SAME  (10 epochs of packed data, batch 32, save every $SAVE_SAME)"
echo "Steps cross-size  : $STEPS_CROSS  (10 epochs of packed data, batch 32, save every $SAVE_CROSS)"
echo ""

# ── Helper ────────────────────────────────────────────────────────────────────
train_run() {
    local RUN_NAME="$1"
    local NL_DATA="$2"
    local TOK="$3"
    local PPT_MODEL="$4"
    local TOTAL_STEPS="$5"
    local SAVE_STEPS="$6"
    local STEP_N="$7"
    local SEED="$8"

    echo "[${STEP_N}/6] $RUN_NAME  (seed ${SEED}, ppt=${PPT_MODEL})"
    CUDA_VISIBLE_DEVICES=0 run_python train.py \
        --model_name      "$PPT_MODEL" \
        --tokenizer_name  "$TOK" \
        --subfolder       "$PPT_SUBFOLDER" \
        --data_dir        "$NL_DATA" \
        --output_dir      "./output/${RUN_NAME}" \
        --hub_model_id    "${HUB_NAMESPACE}/${RUN_NAME}" \
        --reinit          False \
        --bsz             16 \
        --lr              "$LR" \
        --warmup_steps    "$WARMUP_STEPS" \
        --max_steps       "$TOTAL_STEPS" \
        --save_steps      "$SAVE_STEPS" \
        --eval_steps      "$SAVE_STEPS" \
        --packing         True \
        --packing_strategy "$PACKING_STRATEGY" \
        --use_flash_attention False \
        --max_seq_length  "$MAX_SEQ_LEN" \
        --wandb_project   "$WANDB_PROJECT" \
        --wandb_run_name  "$RUN_NAME" \
        --seeds           "[${SEED}]"
    rm -rf "./output/${RUN_NAME}"
    echo ""
}

baseline_run() {
    local RUN_NAME="$1"
    local NL_DATA="$2"
    local TOK="$3"
    local TOTAL_STEPS="$4"
    local SAVE_STEPS="$5"
    local STEP_N="$6"
    local SEED="$7"

    echo "[${STEP_N}/6] $RUN_NAME  (baseline, reinit, seed ${SEED})"
    CUDA_VISIBLE_DEVICES=0 run_python train.py \
        --model_name      "$TOKENIZER" \
        --tokenizer_name  "$TOK" \
        --data_dir        "$NL_DATA" \
        --output_dir      "./output/${RUN_NAME}" \
        --hub_model_id    "${HUB_NAMESPACE}/${RUN_NAME}" \
        --reinit          True \
        --bsz             16 \
        --lr              "$LR" \
        --warmup_steps    "$WARMUP_STEPS" \
        --max_steps       "$TOTAL_STEPS" \
        --save_steps      "$SAVE_STEPS" \
        --eval_steps      "$SAVE_STEPS" \
        --packing         True \
        --packing_strategy "$PACKING_STRATEGY" \
        --max_seq_length  "$MAX_SEQ_LEN" \
        --wandb_project   "$WANDB_PROJECT" \
        --wandb_run_name  "$RUN_NAME" \
        --seeds           "[${SEED}]"
    rm -rf "./output/${RUN_NAME}"
    echo ""
}




for SEED in $SEEDS_LIST; do
    echo "══ Seed ${SEED} ════════════════════════════════════════════════"

    PPT_SUFFIX="_seed${SEED}"
    PPT_DYCK_SAME="fpadovani/${LANG_HYPHEN}-${SIZE}mb-ppt-shuff-dyck-${SIZE}mb${PPT_SUFFIX}"
    PPT_DYCK_CROSS="fpadovani/${LANG_HYPHEN}-${SIZE}mb-ppt-shuff-dyck-${CROSS_SIZE}mb${PPT_SUFFIX}"
    # -packednew (not the older -packed_seed3407 repos, which predate a
    # working container/flash-attn setup and include some visibly broken
    # variants) — produced by 03_prepretrain_packed_dp.sh, steps 1-2 of
    # lang_run_packing.sh, immediately before this script runs. Pushed under
    # francesca9805 (see 03_prepretrain_packed_dp.sh's HUB_NAMESPACE), not
    # fpadovani — HUB_NAMESPACE here covers the NL-training output repos only,
    # so this needs its own namespace to match where the PPT step actually put it.
    PPT_DP_SAME="francesca9805/${LANG_HYPHEN}-${SIZE}mb-ppt-Dp-${SIZE}mb-packednew${PPT_SUFFIX}"
    PPT_DP_CROSS="francesca9805/${LANG_HYPHEN}-${SIZE}mb-ppt-Dp-${CROSS_SIZE}mb-packednew${PPT_SUFFIX}"

    # ── Run 1: same-size NL + same-size shuff-dyck PPT ───────────────────────
    train_run \
        "${LANG_HYPHEN}-${SIZE}mb-after-ppt-shuff-dyck-${SIZE}mb-packed-ckpt500" \
        "$NL_SAME" "$TOK_SAME" "$PPT_DYCK_SAME" \
        "$STEPS_SAME" "$SAVE_SAME" 1 "$SEED"

    # ── Run 2: cross-size NL + cross-size shuff-dyck PPT ──────────────────────
    train_run \
        "${LANG_HYPHEN}-${SIZE}mb-after-ppt-shuff-dyck-${CROSS_SIZE}mb-packed-ckpt500" \
        "$NL_CROSS" "$TOK_CROSS" "$PPT_DYCK_CROSS" \
        "$STEPS_CROSS" "$SAVE_CROSS" 2 "$SEED"

        # ── Run 5: same-size NL, no PPT (baseline) ────────────────────────────────
    baseline_run \
        "${LANG_HYPHEN}-${SIZE}mb-${SIZE}mb-packed" \
        "$NL_SAME" "$TOK_SAME" \
        "$STEPS_SAME" "$SAVE_SAME" 5 "$SEED"

    # ── Run 6: cross-size NL, no PPT (baseline) ───────────────────────────────
    baseline_run \
        "${LANG_HYPHEN}-${SIZE}mb-${CROSS_SIZE}mb-packed" \
        "$NL_CROSS" "$TOK_CROSS" \
        "$STEPS_CROSS" "$SAVE_CROSS" 6 "$SEED"

done