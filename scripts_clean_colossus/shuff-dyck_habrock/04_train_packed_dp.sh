#!/bin/bash
# NL training after PACKED in-domain (Dp) pretraining: 2 runs per model size.
#   1. same-size NL data  + same-size Dp PPT (packed)
#   2. cross-size NL data + cross-size Dp PPT (packed)
#
# The packing variant (3rd argument) picks which PPT checkpoints to load
# (checkpoint-500 subfolder, under PPT_NAMESPACE) and how the NL runs are named:
#
#   variant  PPT source repo                             NL run suffix
#   bfd      ...-ppt-Dp-{d}mb-packed-bfd_seed{N}         -packed-ckpt500
#            (bfd with GPT-2: chunks attend across the whole flattened batch)
#   wrapped  ...-ppt-Dp-{d}mb-packed-wrapped_seed{N}     -packed-wrapped-ckpt500
#            (512-token rows of consecutive text)
#   bfdiso   ...-ppt-Dp-{d}mb-packed-bfdiso_seed{N}      -packed-bfdiso-ckpt500
#            (bfd with train.py --isolate_packed: each chunk attends only to itself)
#
# Runs once per seed in SEEDS (override with e.g. SEEDS="10 455").
#
# "same-size" means NL data was tokenized with the model's own tokenizer;
# "cross-size" means NL data was tokenized with the other-size tokenizer.
#
# Hub run naming:
#   {lang}-{model}mb-after-ppt-Dp-{ppt_data}mb{NL run suffix}_seed{seed}
# (RUN_NAME itself carries no seed suffix — train.py's own per-seed loop
# appends "_seed{N}" exactly once, same convention as 03_prepretrain_packed_dp.sh.
# Embedding the seed in RUN_NAME here too used to double it up into
# "..._seed455_seed455".)
#
# Trained checkpoints are pushed under francesca9805 (HUB_NAMESPACE below) —
# PPT source checkpoints stay under fpadovani (read-only, pre-existing).
#
# Usage:
#   bash scripts_clean_colossus/shuff-dyck/04_train_packed_dp.sh <tokenizer> [wandb_project] [bfd|wrapped|bfdiso]
#
# Examples:
#   bash scripts_clean_colossus/shuff-dyck/04_train_packed_dp.sh goldfish-models/eng_latn_10mb new-tokenizers bfdiso
#   SEEDS="10 455" bash scripts_clean_colossus/shuff-dyck/04_train_packed_dp.sh goldfish-models/eng_latn_100mb new-tokenizers wrapped

set -euo pipefail

[[ -f secrets.env ]] && source secrets.env
export HF_TOKEN="${HF_TOKEN:-$HF_TOKEN_FRANCESCA}"
export WANDB_API_KEY="${WANDB_API_KEY:-$WANDB_API_KEY_SHARED}"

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

WANDB_PROJECT="${2:-new-tokenizers}"
PACKING_VARIANT="${3:-wrapped}"
read -r -a SEEDS <<< "${SEEDS:- 3407}"

case "$PACKING_VARIANT" in
    bfd)     PPT_SUFFIX="packed-bfd";     RUN_SUFFIX="packed"         ;;
    wrapped) PPT_SUFFIX="packed-wrapped"; RUN_SUFFIX="packed-wrapped" ;;
    bfdiso)  PPT_SUFFIX="packed-bfdiso";  RUN_SUFFIX="packed-bfdiso"  ;;
    *) echo "Unknown packing variant: $PACKING_VARIANT (expected bfd, wrapped or bfdiso)" >&2; exit 1 ;;
esac

# Trained checkpoints are pushed under this account (must match HF_TOKEN's
# write scope). PPT source checkpoints default to fpadovani (the original,
# pre-existing -packed_seed{N} repos, no "-bfd" in the name), read-only here
# regardless of which account HF_TOKEN belongs to. The current
# "-packed-bfd_seed{N}" checkpoints (all four size combos, seeds 3407/455/10)
# live under francesca9805 instead, so PPT_NAMESPACE must be overridden to
# consume them:
#   PPT_NAMESPACE=francesca9805 bash scripts_clean_colossus/shuff-dyck/04_train_packed_dp.sh goldfish-models/eng_latn_10mb
HUB_NAMESPACE="francesca9805"
PPT_NAMESPACE="${PPT_NAMESPACE:-fpadovani}"

# ── Tokenizers ────────────────────────────────────────────────────────────────
TOK_SAME="fpadovani/goldfish-tokenizer-${LANG_HYPHEN}-${SIZE}mb"
TOK_CROSS="fpadovani/goldfish-tokenizer-${LANG_HYPHEN}-${CROSS_SIZE}mb"

# ── NL datasets (pre-tokenized, on Hub) ───────────────────────────────────────
NL_SAME="fpadovani/goldfish-${LANG_HYPHEN}-${SIZE}mb-tokenized"
NL_CROSS="fpadovani/goldfish-${LANG_HYPHEN}-${CROSS_SIZE}mb-tokenized"

# ── PPT Hub model IDs (packed Dp pretraining, checkpoint-500 subfolder) ──────
# One PPT source model per seed; each is trained through as its own run below.
PPT_SUBFOLDER="checkpoint-500"

# ── Shared hyperparameters ────────────────────────────────────────────────────
LR="5e-4"
WARMUP_STEPS=1000
GRAD_ACCUM=2
PYTHON="${PYTHON:-.venv/bin/python}"

# ── Total steps for 10 epochs (effective batch size = bsz * grad_accum = 32) ─
# NL training here is NOT packed, so this is a straight epoch count over the
# raw row count (same convention as 04_train.sh).
steps_for() {
    local DATASET="$1"
    "$PYTHON" - <<EOF
from datasets import load_dataset
n = len(load_dataset("$DATASET")["train"])
print((n // 32) * 10)
EOF
}

save_steps_for() {
    local DATA_SIZE="$1"
    case "$LANG:$DATA_SIZE" in
        nor_latn:100) echo 10000; return ;;  nor_latn:10) echo 3000; return ;;
        swa_latn:100) echo 12000; return ;;  swa_latn:10) echo 3000; return ;;
    esac
    if [[ "$DATA_SIZE" == "100" ]]; then echo 3000; else echo 500; fi
}

echo "Model tokenizer   : $TOKENIZER  (${SIZE}mb)"
echo "Cross size        : ${CROSS_SIZE}mb"
echo ""
echo "NL same-size      : $NL_SAME"
echo "NL cross-size     : $NL_CROSS"
echo ""
echo "Packing variant   : $PACKING_VARIANT  (PPT: ${PPT_NAMESPACE}/...-${PPT_SUFFIX}_seed{N})"
echo "Seeds             : ${SEEDS[*]}  (PPT checkpoint subfolder: $PPT_SUBFOLDER)"
echo ""

STEPS_SAME=$(steps_for "$NL_SAME")
STEPS_CROSS=$(steps_for "$NL_CROSS")
SAVE_SAME=$(save_steps_for "$SIZE")
SAVE_CROSS=$(save_steps_for "$CROSS_SIZE")

echo "Steps same-size   : $STEPS_SAME  (10 epochs, batch 32)"
echo "Steps cross-size  : $STEPS_CROSS  (10 epochs, batch 32)"
echo ""

# ── Helpers ───────────────────────────────────────────────────────────────────
# done_on_hub <repo with seed> <final step>: "yes" if checkpoint-<final step> is on the Hub
done_on_hub() {
    "$PYTHON" - "$1" "$2" <<'EOF'
import sys
from huggingface_hub import HfApi
repo, step = sys.argv[1], sys.argv[2]
try:
    done = any(f.startswith(f"checkpoint-{step}/") for f in HfApi().list_repo_files(repo))
except Exception:
    done = False
print("yes" if done else "no")
EOF
}

train_run() {
    local RUN_NAME="$1"
    local NL_DATA="$2"
    local TOK="$3"
    local PPT_MODEL="$4"
    local TOTAL_STEPS="$5"
    local SAVE_STEPS="$6"
    local STEP_N="$7"
    local TOTAL_N="$8"
    local SEED="$9"

    # Never retrain a finished model: a rerun starts from step 0 and pushes over
    # its checkpoints. FORCE=1 overrides.
    if [[ "${FORCE:-0}" != "1" && "$(done_on_hub "${HUB_NAMESPACE}/${RUN_NAME}_seed${SEED}" "$TOTAL_STEPS")" == "yes" ]]; then
        echo "[${STEP_N}/${TOTAL_N}] Skipping $RUN_NAME (seed ${SEED}) — already has checkpoint-${TOTAL_STEPS} on the Hub (FORCE=1 to retrain)"
        echo ""
        return 0
    fi

    echo "[${STEP_N}/${TOTAL_N}] $RUN_NAME  (seed ${SEED}, ppt=${PPT_MODEL})"
    CUDA_VISIBLE_DEVICES=0 "$PYTHON" train.py \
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
        --gradient_accumulation_steps "$GRAD_ACCUM" \
        --max_steps       "$TOTAL_STEPS" \
        --save_steps      "$SAVE_STEPS" \
        --eval_steps      "$SAVE_STEPS" \
        --use_flash_attention False \
        --wandb_project   "$WANDB_PROJECT" \
        --wandb_run_name  "$RUN_NAME" \
        --seeds           "[${SEED}]"
    rm -rf "./output/${RUN_NAME}"
    echo ""
}

# ── Run: same-size + cross-size NL, each with its matching Dp PPT (packed),
# once per seed ──────────────────────────────────────────────────────────────
TOTAL_RUNS=$((${#SEEDS[@]} * 2))
STEP_N=1
for SEED in "${SEEDS[@]}"; do

    PPT_DP_SAME="${PPT_NAMESPACE}/${LANG_HYPHEN}-${SIZE}mb-ppt-Dp-${SIZE}mb-${PPT_SUFFIX}_seed${SEED}"
    train_run \
        "${LANG_HYPHEN}-${SIZE}mb-after-ppt-Dp-${SIZE}mb-${RUN_SUFFIX}-ckpt500" \
        "$NL_SAME" "$TOK_SAME" "$PPT_DP_SAME" \
        "$STEPS_SAME" "$SAVE_SAME" "$STEP_N" "$TOTAL_RUNS" "$SEED"
    STEP_N=$((STEP_N + 1))

    PPT_DP_CROSS="${PPT_NAMESPACE}/${LANG_HYPHEN}-${SIZE}mb-ppt-Dp-${CROSS_SIZE}mb-${PPT_SUFFIX}_seed${SEED}"
    train_run \
        "${LANG_HYPHEN}-${SIZE}mb-after-ppt-Dp-${CROSS_SIZE}mb-${RUN_SUFFIX}-ckpt500" \
        "$NL_CROSS" "$TOK_CROSS" "$PPT_DP_CROSS" \
        "$STEPS_CROSS" "$SAVE_CROSS" "$STEP_N" "$TOTAL_RUNS" "$SEED"
    STEP_N=$((STEP_N + 1))
done
