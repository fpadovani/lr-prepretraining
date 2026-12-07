#!/bin/bash
# Pre-pretraining on an MP-STRUCT corpus: a freshly initialised Goldfish GPT-2 (goldfish-models/<lang>_<size>mb,
# --reinit True) trained for 500 steps on the tokenized data of 01_tokenize_mp_struct.sh, seeds 10, 455, 3407.
# PPT_VARIANT picks the corpus:
#
#   PPT_VARIANT      languages        data (francesca9805 or fpadovani)     PPT model (francesca9805, checkpoint-500)
#   mp-struct        all 19           mp-struct-<lang>-<size>mb             <lang>-<size>mb-ppt-mp-struct-<size>mb_seed<N>
#   mp-struct-core   all 19           mp-struct-core-<lang>-<size>mb        <lang>-<size>mb-ppt-mp-struct-core-<size>mb_seed<N>
#   mp-struct-bcc    eng, nld, zho    mp-struct-bcc-<lang>-<size>mb         <lang>-<size>mb-ppt-mp-struct-bcc-<size>mb_seed<N>
#
# Same settings as the other PPT runs: bsz 16 x grad_accum 2 = 32 rows of 512 tokens per step
# (8,192,000 tokens in 500 steps), lr 5e-4, warmup 1000. No packing: every row is already 512 tokens
# (as for shuff-dyck). Seeds whose repo already has checkpoint-500 are skipped, so the script can be
# rerun after an interruption.
#
# Usage (from the repo root):
#   PPT_VARIANT=mp-struct      bash scripts_clean_colossus/mp-struct/02_prepretrain_mp_struct.sh [lang_code ...]
#   PPT_VARIANT=mp-struct-core bash scripts_clean_colossus/mp-struct/02_prepretrain_mp_struct.sh
#   PPT_VARIANT=mp-struct-bcc  bash scripts_clean_colossus/mp-struct/02_prepretrain_mp_struct.sh   # eng, nld, zho
#     lang_code : e.g. eng_latn tur_latn (default: all languages of the variant)
#   SIZES="10 100" ...                 # model/tokenizer sizes (default: 100)
#   SEEDS="[10]" ...                   # default: [10, 455, 3407]
#   CUDA_VISIBLE_DEVICES=1 ...         # GPU (default: 0)
#   USE_FLASH_ATTENTION=False ...      # without flash-attn (e.g. on Habrok); default True, as the original runs
#   DRY_RUN=1 ...                      # list what would run

set -euo pipefail

source .venv/bin/activate
[[ -f secrets.env ]] && { set -a; source secrets.env; set +a; }
export HF_TOKEN="$HF_TOKEN_FRANCESCA"   # models are pushed to francesca9805
export WANDB_API_KEY="${WANDB_API_KEY:-$WANDB_API_KEY_SHARED}"
# Per-run HF caches (downloaded datasets + models): deleted after every model and when the script ends.
HF_RUN="${HF_HOME:-$HOME/.cache/huggingface}/run_$$"
export HF_HUB_CACHE="$HF_RUN/hub" HF_DATASETS_CACHE="$HF_RUN/datasets" HF_XET_CACHE="$HF_RUN/xet"
clean_cache() { rm -rf "$HF_RUN"; }
trap clean_cache EXIT

HUB_ACCOUNT="francesca9805"
WANDB_PROJECT="${WANDB_PROJECT:-new-tokenizers}"
SEEDS="${SEEDS:-[10, 455, 3407]}"
PPT_VARIANT="${PPT_VARIANT:-mp-struct}"
DRY_RUN="${DRY_RUN:-0}"
read -ra SIZES <<< "${SIZES:-100}"
PYTHON="${PYTHON:-.venv/bin/python}"

LR="5e-4"
WARMUP_STEPS=1000
GRAD_ACCUM=2
MAX_STEPS=500

ALL_19=(eng_latn tur_latn dan_latn nld_latn isl_latn rus_cyrl jpn_jpan zho_hans ita_latn swe_latn
        hin_deva ind_latn eus_latn heb_hebr swa_latn urd_arab tam_taml arb_arab nor_latn)
case "$PPT_VARIANT" in
    mp-struct|mp-struct-core) DEFAULT_LANGS=("${ALL_19[@]}") ;;
    mp-struct-bcc)            DEFAULT_LANGS=(eng_latn nld_latn zho_hans) ;;
    *) echo "Unknown PPT_VARIANT: $PPT_VARIANT (expected mp-struct, mp-struct-core or mp-struct-bcc)" >&2; exit 1 ;;
esac
if [[ $# -gt 0 ]]; then LANGUAGES=("$@"); else LANGUAGES=("${DEFAULT_LANGS[@]}"); fi
if [[ "$PPT_VARIANT" == "mp-struct-bcc" ]]; then
    for LANG in "${LANGUAGES[@]}"; do
        [[ " ${DEFAULT_LANGS[*]} " == *" $LANG "* ]] || { echo "MP-STRUCT-BCC exists only for ${DEFAULT_LANGS[*]} (got $LANG)" >&2; exit 1; }
    done
fi

# Seeds (from a "[10, 455, 3407]" list) whose repo has no checkpoint-500 yet,
# printed as a "[...]" list for train.py; empty output means all are done.
seeds_to_run() {
    local RUN_NAME="$1"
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

for LANG in "${LANGUAGES[@]}"; do
    LANG_HYPHEN="${LANG//_/-}"
    for SIZE in "${SIZES[@]}"; do
        RUN_NAME="${LANG_HYPHEN}-${SIZE}mb-ppt-${PPT_VARIANT}-${SIZE}mb"
        # tokenized data: on francesca9805 (new) or fpadovani (the first mp-struct ones, before its storage filled up)
        DATA="francesca9805/${PPT_VARIANT}-${LANG_HYPHEN}-${SIZE}mb"
        "$PYTHON" -c "from huggingface_hub import HfApi; HfApi().dataset_info('$DATA')" >/dev/null 2>&1 \
            || DATA="fpadovani/${PPT_VARIANT}-${LANG_HYPHEN}-${SIZE}mb"
        TOK="fpadovani/goldfish-tokenizer-${LANG_HYPHEN}-${SIZE}mb"

        echo ""
        echo "=== ${HUB_ACCOUNT}/${RUN_NAME}  (data $DATA, tokenizer $TOK) ==="
        RUN_SEEDS=$(seeds_to_run "$RUN_NAME")
        if [[ -z "$RUN_SEEDS" ]]; then
            echo "  all seeds already done"
            continue
        fi
        echo "  seeds to train: $RUN_SEEDS"
        [[ "$DRY_RUN" == "1" ]] && continue

        CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$PYTHON" train.py \
            --model_name      "goldfish-models/${LANG}_${SIZE}mb" \
            --tokenizer_name  "$TOK" \
            --data_dir        "$DATA" \
            --output_dir      "./output/${RUN_NAME}" \
            --hub_model_id    "${HUB_ACCOUNT}/${RUN_NAME}" \
            --reinit          True \
            --use_flash_attention "${USE_FLASH_ATTENTION:-True}" \
            --bsz             16 \
            --lr              "$LR" \
            --warmup_steps    "$WARMUP_STEPS" \
            --gradient_accumulation_steps "$GRAD_ACCUM" \
            --max_steps       "$MAX_STEPS" \
            --save_steps      "$MAX_STEPS" \
            --wandb_project   "$WANDB_PROJECT" \
            --wandb_run_name  "$RUN_NAME" \
            --seeds           "$RUN_SEEDS"
        rm -rf "./output/${RUN_NAME}"*
        clean_cache
    done
done

echo ""
echo "Done: ${PPT_VARIANT} pre-pretraining (${LANGUAGES[*]}; sizes ${SIZES[*]}mb)"