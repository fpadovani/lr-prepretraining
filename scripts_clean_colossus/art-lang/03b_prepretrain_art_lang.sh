#!/bin/bash
# PPT on artificial languages — "white_cotterell" experiment set, WITH packing
# (bfd strategy: sentences are bin-packed into 512-token blocks, never
# split mid-sentence, removing the per-sentence padding the original
# (non-packed) sweep had) AND train.py --isolate_packed ("bfdiso"): each
# packed sentence attends only to itself, as in Hu et al.'s bfd setup.
#
# Run names get a "-packed-bfdiso" suffix. The earlier "-packed-bfd" runs
# (same script without --isolate_packed) let every sentence attend to all
# earlier sentences of the flattened batch, because GPT-2 never passes the
# packing boundaries to flash attention; they are kept on the Hub untouched
# and are NOT reused. This script only ever writes to
# "...-packed-bfdiso_seed{S}" repos, and skips seeds whose repo already has
# its final checkpoint (safe to rerun after an interruption).
#
# Full language x word-order list (word order is fixed per language, except
# swa/zho/eus which are trained in BOTH orders):
#   eng before | nld before | jpn after  | swe before | dan before
#   swa before | swa after  | zho before | zho after  | eus before | eus after
#   isl before | tur before | ind before | urd before | hin before
#   ita before | rus before | heb before | nor before | arb before | tam after
#
# Dataset variants (data_dir → tokenizer). All three use the 600k-row
# regenerated datasets pushed to francesca9805 (the original 100k-row
# fpadovani datasets packed down to only ~85 steps/epoch, so a fixed
# max_steps=4000 meant ~45 epochs of repetition by the end of training --
# see the packing-vs-epochs discussion this replaces):
#   uniform-newlex : francesca9805/art-lang-uniform-<name>-<wo> → fpadovani/artificial-lang-tokenizer-new-lexicon (vocab 1379)
#   zipf-newlex    : francesca9805/art-lang-zipfian-<name>-<wo> → fpadovani/artificial-lang-tokenizer-new-lexicon (vocab 1379)
#   loglinear-newlex : francesca9805/art-lang-loglinear-<name>-<wo> → fpadovani/artificial-lang-tokenizer-new-lexicon (vocab 1379)
#                      (log-linear lexical distribution, 600k rows, 02_tokenize_artificial_lang.sh --new-lexicon-loglinear-600k)
#   (uniform-oldlex dropped for this sweep)
#
# max_steps is now per-variant, not a single global value (see max_steps_for()):
#   uniform-newlex : 500  steps (600k rows pack to ~514 steps/epoch -> stays within ~1 epoch)
#   zipf-newlex    : 500  steps (as uniform: ~8M tokens, same budget as the other PPT conditions;
#                                was 4000 -- the NL runs only use checkpoint-500)
#   loglinear-newlex : 500 steps (as uniform: ~8M tokens, same budget as the other PPT conditions)
#
# Architecture: goldfish-models/eng_latn_100mb config, reinit=True (all weights random;
# embeddings resized to the tokenizer's vocab).
#
# Hub repos produced (seed appended by train.py), pushed to the francesca9805
# account (HF_TOKEN below must have write scope there — see the francesca9805
# HF_TOKEN saga earlier in the shuff-dyck pipeline for what "write scope"
# actually requires from a fine-grained token):
#   francesca9805/ppt-wc-<variant>-<lang>-<wo>-100mb-packed-bfdiso_seed{S}
#   e.g. francesca9805/ppt-wc-uniform-newlex-eng-before-100mb-packed-bfdiso_seed3407  (checkpoint-500 only)
#   e.g. francesca9805/ppt-wc-zipf-newlex-eng-before-100mb-packed-bfdiso_seed3407     (checkpoint-500 only)
#
# Variants: all three by default; VARIANTS="uniform-newlex" restricts to uniform,
# VARIANTS="zipf-newlex" to zipf, VARIANTS="loglinear-newlex" to log-linear.
#
# Usage:
#   bash scripts_clean_colossus/art-lang/03b_prepretrain_art_lang.sh [wandb_project] [lang_filter]
#   VARIANTS="loglinear-newlex" GPU=1 bash scripts_clean_colossus/art-lang/03b_prepretrain_art_lang.sh new-tokenizers eng
#     wandb_project : default "new-tokenizers"
#     lang_filter   : "all" (default) | any lang code (eng, nld, jpn, swe, dan, swa,
#                     zho, eus, isl, tur, ind, urd, hin, ita, rus, heb, nor, arb, tam)
#                     — restricts to that language, both word orders if it has two.

set -euo pipefail

[[ -f secrets.env ]] && source secrets.env
# Always the francesca9805 token: runs are pushed there, and an HF_TOKEN left
# over in the shell (e.g. fpadovani's) would fail with 403 on repo creation.
export HF_TOKEN="$HF_TOKEN_FRANCESCA"
export WANDB_API_KEY="${WANDB_API_KEY:-$WANDB_API_KEY_SHARED}"
# Per-run HF caches (downloaded datasets + models): deleted after every model and when the script ends.
HF_RUN="${HF_HOME:-$HOME/.cache/huggingface}/run_$$"
export HF_HUB_CACHE="$HF_RUN/hub" HF_DATASETS_CACHE="$HF_RUN/datasets" HF_XET_CACHE="$HF_RUN/xet"
clean_cache() { rm -rf "$HF_RUN"; }
trap clean_cache EXIT

HUB_ACCOUNT="francesca9805"

ARCH_TEMPLATE="goldfish-models/eng_latn_100mb"
TOK_NEWLEX="fpadovani/artificial-lang-tokenizer-new-lexicon"

WANDB_PROJECT="${1:-new-tokenizers}"
LANG_FILTER="${2:-all}"

SEEDS="[3407, 455, 10]"
SAVE_STEPS=500   # unchanged: uniform's max_steps=500 means just one checkpoint at the end
LR="5e-4"
WARMUP_STEPS=1000
GRAD_ACCUM=2
BSZ=16
MAX_SEQ_LEN=512
PACKING_STRATEGY="bfd"
PACKING_LABEL="packed-bfdiso"   # bfd + --isolate_packed
GPU="${GPU:-0}"
PYTHON="${PYTHON:-.venv/bin/python}"

read -r -a VARIANTS <<< "${VARIANTS:-uniform-newlex zipf-newlex loglinear-newlex}"

# lang code -> full name (used to build the Hub dataset path in data_for()).
name_for() {
    case "$1" in
        eng) echo "english"    ;;
        nld) echo "dutch"      ;;
        jpn) echo "japanese"   ;;
        swe) echo "swedish"    ;;
        dan) echo "danish"     ;;
        swa) echo "swahili"    ;;
        zho) echo "chinese"    ;;
        eus) echo "basque"     ;;
        isl) echo "icelandic"  ;;
        tur) echo "turkish"    ;;
        ind) echo "indonesian" ;;
        urd) echo "urdu"       ;;
        hin) echo "hindi"      ;;
        ita) echo "italian"    ;;
        rus) echo "russian"    ;;
        heb) echo "hebrew"     ;;
        nor) echo "norwegian"  ;;
        arb) echo "arabic"     ;;
        tam) echo "tamil"      ;;
        *)   echo "ERROR unknown language: $1" >&2; exit 1 ;;
    esac
}

# "lang:word_order" pairs -- a list rather than a lang->order map, since
# swa/zho/eus each need to be trained in BOTH word orders.
LANG_ORDER_PAIRS=(
    "eng:before"
    "nld:before"
    "jpn:after"
    "swe:before"
    "dan:before"
    "swa:before"
    "swa:after"
    "zho:before"
    "zho:after"
    "eus:before"
    "eus:after"
    "isl:before"
    "tur:before"
    "ind:before"
    "urd:before"
    "hin:before"
    "ita:before"
    "rus:before"
    "heb:before"
    "nor:before"
    "arb:before"
    "tam:after"
)

if [[ "$LANG_FILTER" != "all" ]]; then
    FILTERED=()
    for pair in "${LANG_ORDER_PAIRS[@]}"; do
        [[ "${pair%%:*}" == "$LANG_FILTER" ]] && FILTERED+=("$pair")
    done
    if [[ ${#FILTERED[@]} -eq 0 ]]; then
        echo "ERROR: no entries for lang_filter '$LANG_FILTER'" >&2
        exit 1
    fi
    LANG_ORDER_PAIRS=("${FILTERED[@]}")
fi

tok_for() {
    case "$1" in
        uniform-newlex|zipf-newlex|loglinear-newlex) echo "$TOK_NEWLEX" ;;
    esac
}

data_for() {
    # $1 variant   $2 name   $3 word_order
    case "$1" in
        uniform-newlex)   echo "francesca9805/art-lang-uniform-${2}-${3}" ;;
        zipf-newlex)      echo "francesca9805/art-lang-zipfian-${2}-${3}" ;;
        loglinear-newlex) echo "francesca9805/art-lang-loglinear-${2}-${3}" ;;
    esac
}

max_steps_for() {
    case "$1" in
        uniform-newlex)   echo 500  ;;
        zipf-newlex)      echo 500  ;;
        loglinear-newlex) echo 500  ;;
    esac
}

TOTAL=$(( ${#VARIANTS[@]} * ${#LANG_ORDER_PAIRS[@]} ))
SEED_LIST=$(echo "$SEEDS" | tr -d '[]' | tr ',' ' ')
NUM_SEEDS=$(echo "$SEED_LIST" | wc -w)
echo "Arch template : $ARCH_TEMPLATE"
echo "W&B project   : $WANDB_PROJECT"
echo "Seeds         : $SEEDS"
echo "Steps         : $(for v in "${VARIANTS[@]}"; do printf '%s=%s ' "$v" "$(max_steps_for "$v")"; done) (save every $SAVE_STEPS)"
echo "Packing       : $PACKING_STRATEGY + --isolate_packed (max_length=$MAX_SEQ_LEN), runs named ...-${PACKING_LABEL}"
echo "Variants      : ${VARIANTS[*]}"
echo "Models        : $TOTAL  (x$NUM_SEEDS seeds = $(( TOTAL * NUM_SEEDS )) training runs)"
echo ""

# Seeds (from $SEEDS) whose repo has no checkpoint-<max_steps> yet, as a
# "[...]" list for train.py; empty output means all are done.
seeds_to_run() {
    local RUN_NAME="$1" MAX_STEPS="$2"
    "$PYTHON" - "$RUN_NAME" "$SEEDS" "$HUB_ACCOUNT" "$MAX_STEPS" <<'EOF'
import ast, sys
from huggingface_hub import HfApi
run_name, seeds, account, steps = sys.argv[1], ast.literal_eval(sys.argv[2]), sys.argv[3], sys.argv[4]
api, todo = HfApi(), []
for s in seeds:
    try:
        done = any(f.startswith(f"checkpoint-{steps}/") for f in api.list_repo_files(f"{account}/{run_name}_seed{s}"))
    except Exception:
        done = False
    if done:
        print(f"  seed {s}: {account}/{run_name}_seed{s} already has checkpoint-{steps}, skipping", file=sys.stderr)
    else:
        todo.append(s)
print(f"[{', '.join(map(str, todo))}]" if todo else "")
EOF
}

ppt_run() {
    local RUN_NAME="$1" DATA="$2" TOK="$3" STEP="$4" MAX_STEPS="$5"

    echo "──────────────────────────────────────────────"
    echo "[${STEP}/${TOTAL}] $RUN_NAME"
    echo "  data      : $DATA"
    echo "  tokenizer : $TOK"
    echo "  max_steps : $MAX_STEPS"
    local RUN_SEEDS
    RUN_SEEDS=$(seeds_to_run "$RUN_NAME" "$MAX_STEPS")
    if [[ -z "$RUN_SEEDS" ]]; then
        echo "  all seeds already done"
        echo ""
        return
    fi
    echo "  seeds     : $RUN_SEEDS"

    CUDA_VISIBLE_DEVICES=${GPU} "$PYTHON" train.py \
        --model_name      "$ARCH_TEMPLATE" \
        --tokenizer_name  "$TOK" \
        --data_dir        "$DATA" \
        --output_dir      "./output/${RUN_NAME}" \
        --hub_model_id    "${HUB_ACCOUNT}/${RUN_NAME}" \
        --reinit          True \
        --bsz             "$BSZ" \
        --lr              "$LR" \
        --warmup_steps    "$WARMUP_STEPS" \
        --gradient_accumulation_steps "$GRAD_ACCUM" \
        --max_steps       "$MAX_STEPS" \
        --save_steps      "$SAVE_STEPS" \
        --packing         True \
        --packing_strategy "$PACKING_STRATEGY" \
        --max_seq_length  "$MAX_SEQ_LEN" \
        --use_flash_attention True \
        --isolate_packed  True \
        --wandb_project   "$WANDB_PROJECT" \
        --wandb_run_name  "$RUN_NAME" \
        --seeds           "$RUN_SEEDS"
    rm -rf "./output/${RUN_NAME}"*
    clean_cache
    echo ""
}

# Language-pair outer, variant inner: every (lang, word_order) pair finishes
# both variants ("2 modalities") x all 3 seeds (handled inside ppt_run via
# --seeds) before moving to the next pair (the HF cache is cleared after every run).

step=0
for pair in "${LANG_ORDER_PAIRS[@]}"; do
    lang="${pair%%:*}"
    wo="${pair##*:}"
    name=$(name_for "$lang")

    for variant in "${VARIANTS[@]}"; do
        tok=$(tok_for "$variant")
        data=$(data_for "$variant" "$name" "$wo")
        max_steps=$(max_steps_for "$variant")
        run_name="ppt-wc-${variant}-${lang}-${wo}-100mb-${PACKING_LABEL}"
        step=$(( step + 1 ))
        ppt_run "$run_name" "$data" "$tok" "$step" "$max_steps"
    done

done

echo "Done. Checkpoints on Hub:"
for pair in "${LANG_ORDER_PAIRS[@]}"; do
    lang="${pair%%:*}"
    wo="${pair##*:}"
    for variant in "${VARIANTS[@]}"; do
        ckpt_range="checkpoint-$(max_steps_for "$variant")"
        for s in $SEED_LIST; do
            echo "  ${HUB_ACCOUNT}/ppt-wc-${variant}-${lang}-${wo}-100mb-${PACKING_LABEL}_seed${s}  (${ckpt_range})"
        done
    done
done
