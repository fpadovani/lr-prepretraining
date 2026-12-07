#!/bin/bash
# NL training for one language and model size: 6 runs per seed.
#   PPT runs (start from the PPT model's checkpoint-500):
#   1. same-size NL data  +  same-size shuff-dyck PPT
#   2. cross-size NL data +  cross-size shuff-dyck PPT
#   3. same-size NL data  +  same-size Dp PPT (bfdiso)
#   4. cross-size NL data +  cross-size Dp PPT (bfdiso)
#   Baselines (reinit=True, no PPT checkpoint):
#   5. same-size NL data  (random init)
#   6. cross-size NL data (random init)
#
# "same-size" means NL data was tokenized with the model's own tokenizer;
# "cross-size" means NL data was tokenized with the other-size tokenizer.
# Every run trains 10 epochs (effective batch 32); NL training is not packed,
# so it uses sdpa attention: --use_flash_attention False (train.py's default is
# True, and flash attention on padded batches was found to leak future tokens
# with colossus' torch 2.5.1 / flash-attn 2.8.3).
#
# Run names (W&B project "new_tokenizers" for shuff-dyck + baseline, "new-tokenizers" for Dp):
#   shuff-dyck  {lang}-{model}mb-after-ppt-shuff-dyck-{d}mb-ckpt500_seed{N}
#   baseline    {lang}-{model}mb-{d}mb_seed{N}
#   Dp (bfdiso) {lang}-{model}mb-after-ppt-Dp-{d}mb-packed-bfdiso-ckpt500_seed{N}
#               (from the bfdiso Dp PPT of 03_prepretrain.sh: francesca9805/...-ppt-Dp-{d}mb-packed-bfdiso_seed{N})
# New runs are pushed to francesca9805 (fpadovani's storage quota is exhausted). Most existing
# shuff-dyck and baseline runs are on fpadovani, so the skip check below looks in both accounts.
# train.py appends "_seed{N}" itself, so run names below carry no seed.
#
# Checkpoints every 3000 steps on 100mb NL data and every 500 on 10mb NL data,
# except for these languages (all conditions), by NL data size:
#   swa_latn: 100mb every 12000, 10mb every 1000
#   tam_taml: 100mb every 4000,  10mb every 500
#   nor_latn: 100mb every 10000, 10mb every 3000
#   arb_arab: 100mb every 4000,  10mb every 1000
#
# A seed is skipped when its repo, on fpadovani or francesca9805, already has the final
# checkpoint (checkpoint-<total steps>), so reruns only train what is missing.
#
# Usage:
#   bash scripts_clean_colossus/shuff-dyck/04_train.sh goldfish-models/<lang>_<size>mb
# Env: NL="dyck dp baseline" (default all three), SEEDS="455 10 3407" (or "[455, 10, 3407]"),
#      CUDA_VISIBLE_DEVICES
#   e.g. NL=dp bash scripts_clean_colossus/shuff-dyck/04_train.sh goldfish-models/dan_latn_10mb

set -euo pipefail

[[ -f secrets.env ]] && source secrets.env
export WANDB_API_KEY="${WANDB_API_KEY:-$WANDB_API_KEY_SHARED}"
# Per-run HF caches (downloaded datasets + models): deleted after every model and when the script ends.
HF_RUN="${HF_HOME:-$HOME/.cache/huggingface}/run_$$"
export HF_HUB_CACHE="$HF_RUN/hub" HF_DATASETS_CACHE="$HF_RUN/datasets" HF_XET_CACHE="$HF_RUN/xet"
clean_cache() { rm -rf "$HF_RUN"; }
trap clean_cache EXIT

TOKENIZER="${1:?Usage: $0 goldfish-models/<lang>_<size>mb}"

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

read -ra NL <<< "${NL:-dyck dp baseline}"
# Each seed's NL run loads that SAME seed's PPT checkpoint. Accepts "455 10 3407"
# or 03_prepretrain.sh's "[455, 10, 3407]" format.
SEEDS_LIST=$(echo "${SEEDS:-455, 10, 3407}" | tr -d '[],')

# ── Hub accounts and W&B projects per condition ──────────────────────────────
FP_ACCOUNT="fpadovani";     FP_TOKEN="$HF_TOKEN_FPADOVANI"; FP_WANDB="new_tokenizers"
FR_ACCOUNT="francesca9805"; FR_TOKEN="$HF_TOKEN_FRANCESCA"; FR_WANDB="new-tokenizers"

# ── Tokenizers ────────────────────────────────────────────────────────────────
TOK_SAME="fpadovani/goldfish-tokenizer-${LANG_HYPHEN}-${SIZE}mb"
TOK_CROSS="fpadovani/goldfish-tokenizer-${LANG_HYPHEN}-${CROSS_SIZE}mb"

# ── NL datasets (pre-tokenized, on Hub) ───────────────────────────────────────
NL_SAME="fpadovani/goldfish-${LANG_HYPHEN}-${SIZE}mb-tokenized"
NL_CROSS="fpadovani/goldfish-${LANG_HYPHEN}-${CROSS_SIZE}mb-tokenized"

PPT_SUBFOLDER="checkpoint-500"

# ── Shared hyperparameters ────────────────────────────────────────────────────
LR="5e-4"
WARMUP_STEPS=1000
GRAD_ACCUM=2
PYTHON="${PYTHON:-.venv/bin/python}"

# ── Total steps for 10 epochs (effective batch size = bsz * grad_accum = 32) ─
steps_for() {
    local DATASET="$1"
    "$PYTHON" - <<EOF
from datasets import load_dataset
n = len(load_dataset("$DATASET")["train"])
print((n // 32) * 10)
EOF
}

# save_steps_for <data size> <condition>: checkpoint interval for this language's NL data
save_steps_for() {
    case "$LANG:$1" in
        swa_latn:100) echo 12000; return ;;  swa_latn:10) echo 1000; return ;;
        tam_taml:100) echo 4000;  return ;;  tam_taml:10) echo 500;  return ;;
        nor_latn:100) echo 10000; return ;;  nor_latn:10) echo 3000; return ;;
        arb_arab:100) echo 4000;  return ;;  arb_arab:10) echo 1000; return ;;
    esac
    if [[ "$1" == "100" ]]; then echo 3000; else echo 500; fi
}

# done_on_hub <run name with seed> <final step>: the account (fpadovani or francesca9805) whose
# <account>/<run name> has checkpoint-<final step>, or "" if neither has it. Older runs were
# pushed to fpadovani, newer ones to francesca9805, so both are checked.
done_on_hub() {
    TOK_FP="$FP_TOKEN" TOK_FR="$FR_TOKEN" "$PYTHON" - "$1" "$2" <<'EOF'
import os, sys
from huggingface_hub import HfApi
name, step = sys.argv[1], sys.argv[2]
for account, var in (("fpadovani", "TOK_FP"), ("francesca9805", "TOK_FR")):
    try:
        files = HfApi(token=os.environ.get(var) or None).list_repo_files(f"{account}/{name}")
    except Exception:
        continue
    if any(f.startswith(f"checkpoint-{step}/") for f in files):
        print(account)
        break
EOF
}

echo "Model tokenizer   : $TOKENIZER  (${SIZE}mb)"
echo "Cross size        : ${CROSS_SIZE}mb"
echo ""
echo "NL same-size      : $NL_SAME"
echo "NL cross-size     : $NL_CROSS"
echo ""
echo "Conditions        : ${NL[*]}"
echo "Seeds             : $SEEDS_LIST  (PPT checkpoint subfolder: $PPT_SUBFOLDER)"
echo ""

STEPS_SAME=$(steps_for "$NL_SAME")
STEPS_CROSS=$(steps_for "$NL_CROSS")

echo "Steps same-size   : $STEPS_SAME  (10 epochs, batch 32)"
echo "Steps cross-size  : $STEPS_CROSS  (10 epochs, batch 32)"
echo ""

# ── Helper ────────────────────────────────────────────────────────────────────
# train_run <run name> <condition> <NL data> <tokenizer> <total steps> <data size> <step n> <seed> [PPT model]
#   No PPT model -> baseline (random init from the goldfish architecture).
train_run() {
    local RUN_NAME="$1" COND="$2" NL_DATA="$3" TOK="$4" TOTAL_STEPS="$5" DATA_SIZE="$6" STEP_N="$7" SEED="$8"
    local PPT_MODEL="${9:-}"
    local ACCOUNT TOKEN WANDB SAVE_STEPS
    # Output always goes to francesca9805 (fpadovani's public storage quota is
    # exhausted) -- only the W&B project still follows the original
    # per-condition split. Reads (tokenizer, NL data, shuff-dyck PPT source,
    # just below in the "dyck)" case) stay on fpadovani; those are read-only
    # and don't consume write/storage quota.
    ACCOUNT="$FR_ACCOUNT"; TOKEN="$FR_TOKEN"
    if [[ "$COND" == "dp" ]]; then
        WANDB="$FR_WANDB"
    else
        WANDB="$FP_WANDB"
    fi
    SAVE_STEPS=$(save_steps_for "$DATA_SIZE" "$COND")

    local DONE_ON
    DONE_ON=$(done_on_hub "${RUN_NAME}_seed${SEED}" "$TOTAL_STEPS")
    if [[ -n "$DONE_ON" ]]; then
        echo "[${STEP_N}/6] ${DONE_ON}/${RUN_NAME}_seed${SEED} has checkpoint-${TOTAL_STEPS}, skipping"
        return
    fi

    local MODEL_ARGS
    if [[ -n "$PPT_MODEL" ]]; then
        echo "[${STEP_N}/6] ${ACCOUNT}/${RUN_NAME}  (seed ${SEED}, ppt=${PPT_MODEL})"
        MODEL_ARGS=(--model_name "$PPT_MODEL" --subfolder "$PPT_SUBFOLDER" --reinit False)
    else
        echo "[${STEP_N}/6] ${ACCOUNT}/${RUN_NAME}  (baseline, reinit, seed ${SEED})"
        MODEL_ARGS=(--model_name "$TOKENIZER" --reinit True)
    fi

    HF_TOKEN="$TOKEN" CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$PYTHON" train.py \
        "${MODEL_ARGS[@]}" \
        --tokenizer_name  "$TOK" \
        --data_dir        "$NL_DATA" \
        --output_dir      "./output/${RUN_NAME}_seed${SEED}" \
        --hub_model_id    "${ACCOUNT}/${RUN_NAME}" \
        --bsz             16 \
        --lr              "$LR" \
        --warmup_steps    "$WARMUP_STEPS" \
        --gradient_accumulation_steps "$GRAD_ACCUM" \
        --max_steps       "$TOTAL_STEPS" \
        --save_steps      "$SAVE_STEPS" \
        --eval_steps      "$SAVE_STEPS" \
        --use_flash_attention False \
        --wandb_project   "$WANDB" \
        --wandb_run_name  "$RUN_NAME" \
        --seeds           "[${SEED}]"
    rm -rf "./output/${RUN_NAME}_seed${SEED}"
    clean_cache
    echo ""
}


for SEED in $SEEDS_LIST; do
    echo "══ Seed ${SEED} ════════════════════════════════════════════════"

    for COND in "${NL[@]}"; do
        case "$COND" in
            dyck)
                # ── Runs 1-2: shuff-dyck PPT (fpadovani) ──────────────────────
                train_run \
                    "${LANG_HYPHEN}-${SIZE}mb-after-ppt-shuff-dyck-${SIZE}mb-ckpt500" dyck \
                    "$NL_SAME" "$TOK_SAME" "$STEPS_SAME" "$SIZE" 1 "$SEED" \
                    "${FP_ACCOUNT}/${LANG_HYPHEN}-${SIZE}mb-ppt-shuff-dyck-${SIZE}mb_seed${SEED}"
                train_run \
                    "${LANG_HYPHEN}-${SIZE}mb-after-ppt-shuff-dyck-${CROSS_SIZE}mb-ckpt500" dyck \
                    "$NL_CROSS" "$TOK_CROSS" "$STEPS_CROSS" "$CROSS_SIZE" 2 "$SEED" \
                    "${FP_ACCOUNT}/${LANG_HYPHEN}-${SIZE}mb-ppt-shuff-dyck-${CROSS_SIZE}mb_seed${SEED}"
                ;;

            dp)
                # ── Runs 3-4: Dp (bfdiso) PPT (francesca9805) ─────────────────
                train_run \
                    "${LANG_HYPHEN}-${SIZE}mb-after-ppt-Dp-${SIZE}mb-packed-bfdiso-ckpt500" dp \
                    "$NL_SAME" "$TOK_SAME" "$STEPS_SAME" "$SIZE" 3 "$SEED" \
                    "${FR_ACCOUNT}/${LANG_HYPHEN}-${SIZE}mb-ppt-Dp-${SIZE}mb-packed-bfdiso_seed${SEED}"
                train_run \
                    "${LANG_HYPHEN}-${SIZE}mb-after-ppt-Dp-${CROSS_SIZE}mb-packed-bfdiso-ckpt500" dp \
                    "$NL_CROSS" "$TOK_CROSS" "$STEPS_CROSS" "$CROSS_SIZE" 4 "$SEED" \
                    "${FR_ACCOUNT}/${LANG_HYPHEN}-${SIZE}mb-ppt-Dp-${CROSS_SIZE}mb-packed-bfdiso_seed${SEED}"
                ;;

            baseline)
                # ── Runs 5-6: no PPT (random init) ────────────────────────────
                train_run \
                    "${LANG_HYPHEN}-${SIZE}mb-${SIZE}mb" baseline \
                    "$NL_SAME" "$TOK_SAME" "$STEPS_SAME" "$SIZE" 5 "$SEED"
                train_run \
                    "${LANG_HYPHEN}-${SIZE}mb-${CROSS_SIZE}mb" baseline \
                    "$NL_CROSS" "$TOK_CROSS" "$STEPS_CROSS" "$CROSS_SIZE" 6 "$SEED"
                ;;
            *) echo "Unknown NL condition: $COND (expected dyck, dp or baseline)" >&2; exit 1 ;;
        esac
    done
done

echo ""; echo "[${LANG_HYPHEN}-${SIZE}mb] NL training done (${NL[*]})."
