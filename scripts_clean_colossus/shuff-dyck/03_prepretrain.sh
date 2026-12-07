#!/bin/bash
# Pre-pretraining (PPT) for one language and model size: 4 runs, each for every seed.
#   dyck: shuff-dyck same-size / cross-size data -> fpadovani/<lang>-<m>mb-ppt-shuff-dyck-<d>mb_seed<N>
#         DYCK_STEPS steps (default 500; the original runs went to 4000), checkpoint every 500,
#         only checkpoint-500 is used (identical either way: warmup is 1000 steps), no packing
#   dp:   in-domain Dp same-size / cross-size    -> francesca9805/<lang>-<m>mb-ppt-Dp-<d>mb-packed-bfdiso_seed<N>
#         500 steps, bfd packing + flash attention + --isolate_packed (bfdiso)
# "cross-size" = data tokenized with the other-size tokenizer (10mb <-> 100mb).
# Seeds whose repo already has checkpoint-500 are skipped.
#
# Usage:
#   bash scripts_clean_colossus/shuff-dyck/03_prepretrain.sh goldfish-models/<lang>_<size>mb
# Env: PPT="dyck dp" (default both), SEEDS="[10, 455, 3407]", DYCK_STEPS (default 500), CUDA_VISIBLE_DEVICES,
#      WANDB_PROJECT (default: new_tokenizers for dyck, new-tokenizers for dp, as the original runs)

set -euo pipefail

[[ -f secrets.env ]] && source secrets.env
export WANDB_API_KEY="${WANDB_API_KEY:-$WANDB_API_KEY_SHARED}"
# Per-run HF caches (downloaded datasets + models): deleted after every model and when the script ends.
HF_RUN="${HF_HOME:-$HOME/.cache/huggingface}/run_$$"
export HF_HUB_CACHE="$HF_RUN/hub" HF_DATASETS_CACHE="$HF_RUN/datasets" HF_XET_CACHE="$HF_RUN/xet"
clean_cache() { rm -rf "$HF_RUN"; }
trap clean_cache EXIT

TOKENIZER="${1:?Usage: $0 goldfish-models/<lang>_<size>mb}"
BASE="${TOKENIZER#goldfish-models/}"   # eng_latn_10mb
SIZE="${BASE##*_}"; SIZE="${SIZE%mb}"  # 10
LANG="${BASE%_${SIZE}mb}"              # eng_latn
LANG_H="${LANG//_/-}"                  # eng-latn
[[ "$SIZE" == "10" ]] && CROSS="100" || CROSS="10"

case "$LANG" in
    eng_latn) NAME=english   ;; tur_latn) NAME=turkish    ;; isl_latn) NAME=icelandic ;;
    nld_latn) NAME=dutch     ;; zho_hans) NAME=chinese    ;; jpn_jpan) NAME=japanese  ;;
    dan_latn) NAME=danish    ;; ita_latn) NAME=italian    ;; rus_cyrl) NAME=russian   ;;
    hin_deva) NAME=hindi     ;; urd_arab) NAME=urdu       ;; ind_latn) NAME=indonesian;;
    eus_latn) NAME=basque    ;; swa_latn) NAME=swahili    ;; heb_hebr) NAME=hebrew    ;;
    swe_latn) NAME=swedish   ;; tam_taml) NAME=tamil      ;; arb_arab) NAME=arabic    ;;
    nor_latn) NAME=norwegian ;;
    *) echo "Unknown language code: $LANG" >&2; exit 1 ;;
esac

read -ra PPT <<< "${PPT:-dyck dp}"
SEEDS="${SEEDS:-[10, 455, 3407]}"
DYCK_STEPS="${DYCK_STEPS:-500}"
PYTHON="${PYTHON:-.venv/bin/python}"
TOK_SAME="fpadovani/goldfish-tokenizer-${LANG_H}-${SIZE}mb"
TOK_CROSS="fpadovani/goldfish-tokenizer-${LANG_H}-${CROSS}mb"

# Seeds of $SEEDS whose repo <account>/<run>_seed<N> has no checkpoint-500 yet, as "[..]" ("" if none).
seeds_to_run() {
    "$PYTHON" - "$1" "$SEEDS" <<'EOF'
import ast, sys
from huggingface_hub import HfApi
repo, todo = sys.argv[1], []
for s in ast.literal_eval(sys.argv[2]):
    try:
        done = any(f.startswith("checkpoint-500/") for f in HfApi().list_repo_files(f"{repo}_seed{s}"))
    except Exception:
        done = False
    print(f"  seed {s}: {'done, skipping' if done else 'to train'}", file=sys.stderr)
    if not done:
        todo.append(s)
print(f"[{', '.join(map(str, todo))}]" if todo else "")
EOF
}

# ppt_run <hub repo without seed> <data> <tokenizer> <max_steps> [extra train.py args...]
ppt_run() {
    local REPO="$1" DATA="$2" TOK="$3" STEPS="$4"; shift 4
    local RUN="${REPO#*/}" RUN_SEEDS
    echo ""; echo "=== $REPO  (data $DATA, $STEPS steps) ==="
    RUN_SEEDS=$(seeds_to_run "$REPO")
    [[ -z "$RUN_SEEDS" ]] && return
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$PYTHON" train.py \
        --model_name "$TOKENIZER" --tokenizer_name "$TOK" --data_dir "$DATA" \
        --output_dir "./output/${RUN}" --hub_model_id "$REPO" --reinit True \
        --bsz 16 --gradient_accumulation_steps 2 --lr 5e-4 --warmup_steps 1000 \
        --max_steps "$STEPS" --save_steps 500 \
        --wandb_project "$WB" --wandb_run_name "$RUN" --seeds "$RUN_SEEDS" "$@"
    rm -rf "./output/${RUN}"*
    clean_cache
}

for P in "${PPT[@]}"; do
    case "$P" in
        dyck)
            export HF_TOKEN="$HF_TOKEN_FPADOVANI"; WB="${WANDB_PROJECT:-new_tokenizers}"
            ppt_run "fpadovani/${LANG_H}-${SIZE}mb-ppt-shuff-dyck-${SIZE}mb"  "fpadovani/shuff-dyck-${LANG_H}-${SIZE}mb"  "$TOK_SAME"  "$DYCK_STEPS"
            ppt_run "fpadovani/${LANG_H}-${SIZE}mb-ppt-shuff-dyck-${CROSS}mb" "fpadovani/shuff-dyck-${LANG_H}-${CROSS}mb" "$TOK_CROSS" "$DYCK_STEPS"
            ;;
        dp)
            export HF_TOKEN="$HF_TOKEN_FRANCESCA"; WB="${WANDB_PROJECT:-new-tokenizers}"
            BFDISO=(--packing True --packing_strategy bfd --use_flash_attention True --isolate_packed True)
            ppt_run "francesca9805/${LANG_H}-${SIZE}mb-ppt-Dp-${SIZE}mb-packed-bfdiso"  "fpadovani/goldfish-Dp-${NAME}-${SIZE}mb-tokenized"  "$TOK_SAME"  500 "${BFDISO[@]}"
            ppt_run "francesca9805/${LANG_H}-${SIZE}mb-ppt-Dp-${CROSS}mb-packed-bfdiso" "fpadovani/goldfish-Dp-${NAME}-${CROSS}mb-tokenized" "$TOK_CROSS" 500 "${BFDISO[@]}"
            ;;
        *) echo "Unknown PPT type: $P (expected dyck or dp)" >&2; exit 1 ;;
    esac
done

echo ""; echo "[${LANG_H}-${SIZE}mb] PPT done (${PPT[*]})."
