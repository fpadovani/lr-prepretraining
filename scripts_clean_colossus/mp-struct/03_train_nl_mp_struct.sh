#!/bin/bash
# NL training (10 epochs) after MP-STRUCT pre-pretraining: each seed's NL run starts from that SAME
# seed's PPT checkpoint (checkpoint-500 of 02_prepretrain_mp_struct.sh). PPT_VARIANT picks the PPT corpus:
#
#   PPT_VARIANT      languages        PPT model (francesca9805, checkpoint-500)              NL model (francesca9805)
#   mp-struct        all 19           <lang>-<m>mb-ppt-mp-struct-<m>mb_seed<N>               <lang>-<m>mb-after-ppt-mp-struct-<d>mb-ckpt500_seed<N>
#   mp-struct-core   all 19           <lang>-<m>mb-ppt-mp-struct-core-<m>mb_seed<N>          <lang>-<m>mb-after-ppt-mp-struct-core-<d>mb-ckpt500_seed<N>
#   mp-struct-bcc    eng, nld, zho    <lang>-<m>mb-ppt-mp-struct-bcc-<m>mb_seed<N>           <lang>-<m>mb-after-ppt-mp-struct-bcc-<d>mb-ckpt500_seed<N>
#   NL data: fpadovani/goldfish-<lang>-<d>mb-tokenized (tokenizer fpadovani/goldfish-tokenizer-<lang>-<m>mb)
#
# Same hyperparameters as the shuff-dyck / in-domain NL runs (shuff-dyck/04_train.sh): bsz 16 x
# grad_accum 2 = 32, lr 5e-4, warmup 1000, no packing, no flash attention, 10 epochs =
# (train rows // 32) * 10 steps; checkpoints (and eval) every 3000 steps on 100mb data (Norwegian
# 10000, Swahili 12000) and 500 on 10mb data. Default: 100mb models on 100mb data (the PPT models
# are 100mb only). Runs whose repo already has the final checkpoint are skipped.
#
# Usage (from the repo root):
#   PPT_VARIANT=mp-struct      bash scripts_clean_colossus/mp-struct/03_train_nl_mp_struct.sh [lang_code ...]
#   PPT_VARIANT=mp-struct-core bash scripts_clean_colossus/mp-struct/03_train_nl_mp_struct.sh
#   PPT_VARIANT=mp-struct-bcc  bash scripts_clean_colossus/mp-struct/03_train_nl_mp_struct.sh   # eng, nld, zho
#     lang_code : e.g. eng_latn tur_latn (default: all languages of the variant)
#   SEEDS="10 455 3407" ...           # default: 10 455 3407
#   MODEL_SIZE=100 DATA_SIZE=100 ...  # default: 100 / 100
#   CUDA_VISIBLE_DEVICES=1 ...        # GPU (default: 0)
#   DRY_RUN=1 ...                     # list what would run

set -euo pipefail

[[ -f secrets.env ]] && { set -a; source secrets.env; set +a; }
export HF_TOKEN="$HF_TOKEN_FRANCESCA"   # PPT and NL models live under francesca9805
export WANDB_API_KEY="${WANDB_API_KEY:-$WANDB_API_KEY_SHARED}"
# Per-run HF caches (downloaded datasets + models): deleted after every model and when the script ends.
HF_RUN="${HF_HOME:-$HOME/.cache/huggingface}/run_$$"
export HF_HUB_CACHE="$HF_RUN/hub" HF_DATASETS_CACHE="$HF_RUN/datasets" HF_XET_CACHE="$HF_RUN/xet"
clean_cache() { rm -rf "$HF_RUN"; }
trap clean_cache EXIT

HUB_ACCOUNT="francesca9805"
WANDB_PROJECT="${WANDB_PROJECT:-new-tokenizers}"
read -r -a SEEDS <<< "${SEEDS:-10 455 3407}"
MODEL_SIZE="${MODEL_SIZE:-100}"
DATA_SIZE="${DATA_SIZE:-100}"
PPT_VARIANT="${PPT_VARIANT:-mp-struct}"
DRY_RUN="${DRY_RUN:-0}"
PYTHON="${PYTHON:-.venv/bin/python}"
PPT_SUBFOLDER="checkpoint-500"

LR="5e-4"
WARMUP_STEPS=1000
GRAD_ACCUM=2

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

# 10 epochs, effective batch 32 (same convention as 04_train.sh)
steps_for() {
    "$PYTHON" - "$1" <<'EOF'
import sys
from datasets import load_dataset
n = len(load_dataset(sys.argv[1])["train"])
print((n // 32) * 10)
EOF
}

# save_steps_for <lang>: checkpoint interval on $DATA_SIZE NL data, as shuff-dyck/04_train.sh
save_steps_for() {
    case "$1:$DATA_SIZE" in
        nor_latn:100) echo 10000 ;;  swa_latn:100) echo 12000 ;;
        *:100) echo 3000 ;;
        *)     echo 500  ;;
    esac
}

# "yes" if the repo exists and has checkpoint-<step>
has_checkpoint() {
    "$PYTHON" - "$1" "$2" <<'EOF' 2>/dev/null
import sys
from huggingface_hub import HfApi
repo, step = sys.argv[1], sys.argv[2]
try:
    files = HfApi().list_repo_files(repo)
    print("yes" if any(f.startswith(f"checkpoint-{step}/") for f in files) else "no")
except Exception:
    print("no")
EOF
}

for LANG in "${LANGUAGES[@]}"; do
    LANG_HYPHEN="${LANG//_/-}"
    TOK="fpadovani/goldfish-tokenizer-${LANG_HYPHEN}-${MODEL_SIZE}mb"
    NL_DATA="fpadovani/goldfish-${LANG_HYPHEN}-${DATA_SIZE}mb-tokenized"
    RUN_NAME="${LANG_HYPHEN}-${MODEL_SIZE}mb-after-ppt-${PPT_VARIANT}-${DATA_SIZE}mb-ckpt500"
    SAVE_STEPS=$(save_steps_for "$LANG")

    echo ""
    echo "════ ${LANG_HYPHEN}: ${MODEL_SIZE}mb model, ${DATA_SIZE}mb NL data ($NL_DATA) ════"
    TOTAL_STEPS=$(steps_for "$NL_DATA")
    echo "Steps: $TOTAL_STEPS  (10 epochs, batch 32), checkpoints every $SAVE_STEPS"

    for SEED in "${SEEDS[@]}"; do
        PPT_MODEL="${HUB_ACCOUNT}/${LANG_HYPHEN}-${MODEL_SIZE}mb-ppt-${PPT_VARIANT}-${MODEL_SIZE}mb_seed${SEED}"
        OUT_REPO="${HUB_ACCOUNT}/${RUN_NAME}_seed${SEED}"
        echo ""
        if [[ "$(has_checkpoint "$OUT_REPO" "$TOTAL_STEPS")" == "yes" ]]; then
            echo "=== $OUT_REPO already has checkpoint-$TOTAL_STEPS, skipping ==="
            continue
        fi
        if [[ "$(has_checkpoint "$PPT_MODEL" 500)" != "yes" ]]; then
            echo "=== $PPT_MODEL has no checkpoint-500 yet (run PPT_VARIANT=${PPT_VARIANT} 02_prepretrain_mp_struct.sh first), skipping ==="
            continue
        fi
        echo "=== $OUT_REPO  (from $PPT_MODEL/$PPT_SUBFOLDER, seed $SEED) ==="
        [[ "$DRY_RUN" == "1" ]] && continue

        CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$PYTHON" train.py \
            --model_name      "$PPT_MODEL" \
            --tokenizer_name  "$TOK" \
            --subfolder       "$PPT_SUBFOLDER" \
            --data_dir        "$NL_DATA" \
            --output_dir      "./output/${RUN_NAME}" \
            --hub_model_id    "${HUB_ACCOUNT}/${RUN_NAME}" \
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
        rm -rf "./output/${RUN_NAME}"*
        clean_cache
    done
done

echo ""
echo "Done: NL training after ${PPT_VARIANT} (${LANGUAGES[*]})"