
set -euo pipefail

[[ -f secrets.env ]] && source secrets.env
export HF_TOKEN="$HF_TOKEN_FRANCESCA"
export WANDB_API_KEY="${WANDB_API_KEY:-$WANDB_API_KEY_SHARED}"

HUB_ACCOUNT="francesca9805"

TOKENIZER="${1:-}"
if [[ -z "$TOKENIZER" ]]; then
    echo "Usage: $0 <tokenizer> [wandb_project]  (e.g. goldfish-models/nor_latn_100mb)"
    exit 1
fi

# ── Derive language code and size ─────────────────────────────────────────────
BASE="${TOKENIZER#goldfish-models/}"   # nor_latn_100mb
SIZE_MB="${BASE##*_}"                  # 100mb
SIZE="${SIZE_MB%mb}"                   # 100
LANG="${BASE%_${SIZE_MB}}"            # nor_latn
LANG_HYPHEN="${LANG//_/-}"            # nor-latn  (used for data/tokenizer Hub paths)
LANG_SHORT="${LANG%%_*}"              # nor       (used for output repo names + PPT source code)

# Word order(s) this language was pretrained in (see 03b_prepretrain_art_lang.sh's
# LANG_ORDER_PAIRS -- kept in sync manually since that script iterates pairs and
# this one iterates per invocation).
word_orders_for() {
    case "$1" in
        eng|nld|swe|dan|isl|tur|ind|urd|hin|ita|rus|heb|nor|arb) echo "before" ;;
        jpn|tam|eus)                                                  echo "after"  ;;
        swa|zho)                                              echo "before" ;;
        *) echo "No 'wc' PPT source defined for language: $1" >&2; exit 1 ;;
    esac
}
read -ra WORD_ORDERS <<< "$(word_orders_for "$LANG_SHORT")"

CONDITIONS=(unform-newlex)
SEEDS=(455)

WANDB_PROJECT="${2:-new-tokenizers}"
LR="5e-4"
WARMUP_STEPS=1000
GRAD_ACCUM=2
# save_steps_for <lang> <model size>: checkpoint interval -- keep in sync with
# the shuff-dyck / mp-struct NL training scripts.
save_steps_for() {
    case "$1:$2" in
        nor_latn:100) echo 10000; return ;;  nor_latn:10) echo 3000; return ;;
        swa_latn:100) echo 12000; return ;;  swa_latn:10) echo 3000; return ;;
    esac
    if [[ "$2" == "100" ]]; then echo 3000; else echo 500; fi
}
SAVE_STEPS=$(save_steps_for "$LANG" "$SIZE")
GPU="${GPU:-0}"
PYTHON="${PYTHON:-.venv/bin/python}"
# Continues from the bfdiso PPT checkpoints (03b_prepretrain_art_lang.sh with
# --isolate_packed). The earlier "-packed-bfd" PPT checkpoints had cross-sentence
# attention over the whole batch and are not used any more. NL training itself
# is unpacked; the label only records which PPT checkpoint a run started from.
PACKING_LABEL="packed-bfdiso"
PPT_SUBFOLDER="checkpoint-500"   # uniform-newlex trains to max_steps=500 only

# NL dataset and tokenizer (same-size: model and data share the same tokenizer)
NL_DATA="fpadovani/goldfish-${LANG_HYPHEN}-${SIZE}mb-tokenized"
NL_TOK="fpadovani/goldfish-tokenizer-${LANG_HYPHEN}-${SIZE}mb"

TOTAL_RUNS=$(( ${#CONDITIONS[@]} * ${#WORD_ORDERS[@]} * ${#SEEDS[@]} ))

echo "Target language : $LANG_HYPHEN  (${SIZE}mb)"
echo "Word order(s)   : ${WORD_ORDERS[*]}"
echo "Conditions      : ${CONDITIONS[*]}"
echo "Seeds           : ${SEEDS[*]}"
echo "NL data         : $NL_DATA"
echo "NL tokenizer    : $NL_TOK"
echo "W&B project     : $WANDB_PROJECT"
echo "Total runs      : $TOTAL_RUNS"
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
        --hub_model_id    "${HUB_ACCOUNT}/${RUN_NAME}" \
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
for cond in "${CONDITIONS[@]}"; do
    for wo in "${WORD_ORDERS[@]}"; do
        for s in "${SEEDS[@]}"; do
            step=$(( step + 1 ))
            # No "_seed${s}" here: train.py appends "_seed<N>" to the Hub/W&B name
            # itself (also for a single seed), so adding it here doubled it.
            RUN_NAME="${LANG_SHORT}-${SIZE}mb-after-wc-${cond}-${wo}-ckpt500-${PACKING_LABEL}"
            PPT_MODEL="${HUB_ACCOUNT}/ppt-wc-${cond}-${LANG_SHORT}-${wo}-100mb-${PACKING_LABEL}_seed${s}"
            train_run "$RUN_NAME" "$PPT_MODEL" "$s" "$step"
        done
    done
done

echo "Done. Hub repos:"
for cond in "${CONDITIONS[@]}"; do
    for wo in "${WORD_ORDERS[@]}"; do
        for s in "${SEEDS[@]}"; do
            echo "  ${HUB_ACCOUNT}/${LANG_SHORT}-${SIZE}mb-after-wc-${cond}-${wo}-ckpt500-${PACKING_LABEL}_seed${s}"
        done
    done
done
