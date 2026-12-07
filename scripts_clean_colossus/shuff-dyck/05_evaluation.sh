#!/bin/bash
# Evaluates the NL models trained by 04_train.sh, for the given languages
# (default: all 19), both model sizes x both NL data sizes x seeds 10/455/3407:
#
#   condition  Hub repo                                                                   results subfolder
#   baseline   fpadovani/<lang>-<m>mb-<d>mb_seed<N>                                       baseline-<d>mb
#   dyck       fpadovani/<lang>-<m>mb-after-ppt-shuff-dyck-<d>mb-ckpt500_seed<N>          after-shuff-dyck-<d>mb
#   dp         francesca9805/<lang>-<m>mb-after-ppt-Dp-<d>mb-packed-bfdiso-ckpt500_seed<N> after-in-domain-<d>mb-packed-bfdiso
#
# Results go to ./results/new_tokenizers/<seed>/<lang>-<m>mb/<subfolder>/checkpoint-<step>/.
# Per checkpoint, with eval_harness.py: validation loss, then the language's BLiMP-style
# benchmark and MultiBLiMP (where the language has it). Chinese gets zhoblimp.json and
# zhoblimp_uid_slln.json (ZhoBLiMP per UID, SLLN-LP scoring); Danish gets dala_minpairs.json
# (DaLA as minimal pairs, eval_files/dala_all_pairs.json). English also gets PoSH (posh.json).
#
# Checkpoints: multiples of the language's checkpoint interval on that NL data
# size, plus the last checkpoint:
#   100mb data: the save_steps of 04_train.sh -- default every 3000,
#               swa_latn 12000   tam_taml 4000   nor_latn 10000   arb_arab 4000
#   10mb data : every 1000 (nor_latn, swa_latn 3000)
#   arb_arab 100mb data: the interval is read from the model's checkpoints on the Hub
#   (baseline/dyck were saved every 4000 steps, bfdiso every 3000), 4000 is only the fallback
#
# Both scripts only compute results that are missing, so reruns are
# cheap and resume where they stopped; empty (0-byte) result files left by
# interrupted runs are deleted first so they get recomputed. Repos not on the
# Hub (yet) are skipped with a message. Downloaded model weights are removed
# after each model, and the script's own cache folder when it ends.
#
# Usage:
#   bash scripts_clean_colossus/shuff-dyck/05_evaluation.sh [lang_code ...]
# Env:
#   CONDS="baseline dyck dp"   conditions to evaluate (default all three)
#   SEEDS="10 455 3407"  MODEL_SIZES="100 10"  DATA_SIZES="100 10"
#   STEP_MULTIPLE=<N>|all      override the checkpoint rule (all = every checkpoint)
#   MULTIBLIMP_ONLY=1          only MultiBLiMP, on checkpoints that already have a local
#                              validation-loss result but no multiblimp.json yet
#   BATCH_SIZE=128             eval_harness.py batch size
#   DRY_RUN=1                  only list what would be evaluated
#
# Examples:
#   bash scripts_clean_colossus/shuff-dyck/05_evaluation.sh tam_taml arb_arab
#   CONDS=dp bash scripts_clean_colossus/shuff-dyck/05_evaluation.sh dan_latn
#   DRY_RUN=1 bash scripts_clean_colossus/shuff-dyck/05_evaluation.sh
#   MULTIBLIMP_ONLY=1 bash scripts_clean_colossus/shuff-dyck/05_evaluation.sh

set -euo pipefail

source .venv/bin/activate

ALL=(eng_latn tur_latn dan_latn nld_latn isl_latn rus_cyrl jpn_jpan zho_hans ita_latn swe_latn
     hin_deva ind_latn eus_latn heb_hebr swa_latn urd_arab tam_taml arb_arab nor_latn)
if [[ $# -gt 0 ]]; then LANGUAGES=("$@"); else LANGUAGES=("${ALL[@]}"); fi

read -ra CONDS       <<< "${CONDS:-baseline dyck dp}"
read -ra SEEDS       <<< "${SEEDS:-10 455 3407}"
read -ra MODEL_SIZES <<< "${MODEL_SIZES:-100 10}"
read -ra DATA_SIZES  <<< "${DATA_SIZES:-100 10}"
STEP_MULTIPLE="${STEP_MULTIPLE:-}"
MULTIBLIMP_ONLY="${MULTIBLIMP_ONLY:-0}"
DRY_RUN="${DRY_RUN:-0}"

[[ -f secrets.env ]] && source secrets.env
# Unique per invocation ($$): HF_HOME lives on an NFS home directory, and two
# concurrent eval jobs sharing one cache dir can race on the datasets
# library's temp-dir cleanup ("OSError: [Errno 16] Device or resource busy:
# '.nfsXXXX'"). A cache folder created here is deleted when the script ends
# (also on Ctrl-C / kill); one passed in via HF_HOME is left alone (only its
# hub/ part is cleared after each model).
if [[ -z "${HF_HOME:-}" ]]; then
    export HF_HOME="/scratch/p318482/hf_cache_eval_$$"
    trap 'echo "Removing cache folder $HF_HOME ..."; rm -rf "$HF_HOME"' EXIT
fi
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
# Keep Python's tempfile off the tiny system /tmp — scratch under the HF cache.
export TMPDIR="${HF_HOME}/tmp"
export TMP="$TMPDIR" TEMP="$TMPDIR"
mkdir -p "$HF_HOME" "$TMPDIR"

# ckpt_step <lang> <data size>: evaluation interval -- 100mb data: save_steps_for in
# 04_train.sh; 10mb data: every 1000, Norwegian and Swahili every 3000.
ckpt_step() {
    case "$1:$2" in
        swa_latn:100) echo 12000 ;;  swa_latn:10) echo 3000 ;;
        tam_taml:100) echo 4000  ;;
        nor_latn:100) echo 10000 ;;  nor_latn:10) echo 3000 ;;
        arb_arab:100) echo 4000  ;;
        *:100) echo 3000 ;;
        *)     echo 1000 ;;
    esac
}

# save_interval <repo> <fallback>: spacing of the checkpoints saved in the repo (gcd of their
# steps, the last one excluded since it is wherever training ended); <fallback> if unreadable.
save_interval() {
    python - "$1" "$2" <<'PYEOF' 2>/dev/null || echo "$2"
import math, sys
from huggingface_hub import HfApi
steps = sorted({int(f.split("/")[0].split("-")[1]) for f in HfApi().list_repo_files(sys.argv[1]) if f.startswith("checkpoint-")})
print(math.gcd(*steps[:-1]) if len(steps) > 2 else sys.argv[2])
PYEOF
}

repo_exists() {
    python -c "
from huggingface_hub import HfApi
try:
    HfApi().repo_info('$1'); print('yes')
except Exception:
    print('no')
" 2>/dev/null
}

# eval_model <repo> <output dir> <step multiple|all> <multiblimp> <lang> <data size>
eval_model() {
    local REPO="$1" OUT_DIR="$2" STEP="$3" DO_MULTIBLIMP="$4" LANG_H="$5" DATA_SIZE="$6"
    local STEP_ARGS=()
    [[ "$STEP" != "all" ]] && STEP_ARGS=(--step_multiple "$STEP")

    if [[ "$MULTIBLIMP_ONLY" == "1" ]]; then
        local STEPS
        STEPS=$(for d in "$OUT_DIR"/checkpoint-*; do
                    if ls "$d"/loss_*.json >/dev/null 2>&1 && [[ ! -s "$d/multiblimp.json" ]]; then echo "${d##*-}"; fi
                done 2>/dev/null | sort -n | paste -sd, -)
        if [[ -z "$STEPS" ]]; then
            echo "  MultiBLiMP already done for every locally evaluated checkpoint — skipping"
            return
        fi
        echo "  MultiBLiMP for checkpoints: $STEPS"
        python eval_harness.py --model "$REPO" --seed 0 --lang "$LANG_H" --out_dir "$OUT_DIR" \
            --batch_size "${BATCH_SIZE:-128}" --only_steps "$STEPS" --no_benchmark --no_loss
        return
    fi

    # eval_harness.py, per checkpoint: validation loss, then benchmark (+ PoSH for English, + MultiBLiMP)
    local HARNESS_ARGS=()
    [[ "$DO_MULTIBLIMP" == "False" ]] && HARNESS_ARGS=(--no_multiblimp)
    python eval_harness.py --model "$REPO" --seed 0 --lang "$LANG_H" --data_size "$DATA_SIZE" \
        --out_dir "$OUT_DIR" --batch_size "${BATCH_SIZE:-128}" \
        "${STEP_ARGS[@]}" "${HARNESS_ARGS[@]}"

}

echo "Languages : ${LANGUAGES[*]}"
echo "Conditions: ${CONDS[*]}   seeds: ${SEEDS[*]}   model sizes: ${MODEL_SIZES[*]}   data sizes: ${DATA_SIZES[*]}"
echo "Checkpoints: ${STEP_MULTIPLE:-per-language interval} + last"

for LANG in "${LANGUAGES[@]}"; do
    LANG="${LANG//-/_}"   # accept eng-latn or eng_latn
    if [[ " ${ALL[*]} " != *" $LANG "* ]]; then
        echo "Unknown language code: $LANG" >&2
        exit 1
    fi
    LANG_H="${LANG//_/-}"
    # MultiBLiMP: off for languages not in MultiBLiMP (MULTIBLIMP in eval_harness.py)
    case "$LANG" in
        zho_hans|jpn_jpan|ind_latn|swa_latn|nor_latn) DO_MULTIBLIMP="False" ;;
        *)                                            DO_MULTIBLIMP="True"  ;;
    esac
    if [[ "$MULTIBLIMP_ONLY" == "1" && "$DO_MULTIBLIMP" == "False" ]]; then
        echo ""; echo "=== ${LANG}: not in MultiBLiMP, skipping ==="
        continue
    fi

    for MODEL_SIZE in "${MODEL_SIZES[@]}"; do
        for DATA_SIZE in "${DATA_SIZES[@]}"; do
            STEP="${STEP_MULTIPLE:-$(ckpt_step "$LANG" "$DATA_SIZE")}"
            for SEED in "${SEEDS[@]}"; do
                for COND in "${CONDS[@]}"; do
                    case "$COND" in
                        baseline)
                            export HF_TOKEN="$HF_TOKEN_FPADOVANI"
                            REPO="fpadovani/${LANG_H}-${MODEL_SIZE}mb-${DATA_SIZE}mb_seed${SEED}"
                            SUB="baseline-${DATA_SIZE}mb" ;;
                        dyck)
                            export HF_TOKEN="$HF_TOKEN_FPADOVANI"
                            REPO="fpadovani/${LANG_H}-${MODEL_SIZE}mb-after-ppt-shuff-dyck-${DATA_SIZE}mb-ckpt500_seed${SEED}"
                            SUB="after-shuff-dyck-${DATA_SIZE}mb" ;;
                        dp)
                            export HF_TOKEN="$HF_TOKEN_FRANCESCA"
                            REPO="francesca9805/${LANG_H}-${MODEL_SIZE}mb-after-ppt-Dp-${DATA_SIZE}mb-packed-bfdiso-ckpt500_seed${SEED}"
                            SUB="after-in-domain-${DATA_SIZE}mb-packed-bfdiso" ;;
                        *) echo "Unknown condition: $COND (expected baseline, dyck or dp)" >&2; exit 1 ;;
                    esac
                    OUT_DIR="./results/new_tokenizers/${SEED}/${LANG_H}-${MODEL_SIZE}mb/${SUB}"

                    echo ""
                    if [[ "$(repo_exists "$REPO")" != "yes" ]]; then
                        echo "=== Skipping $REPO (not on Hub) ==="
                        continue
                    fi
                    MODEL_STEP="$STEP"
                    if [[ "$LANG" == "arb_arab" && "$DATA_SIZE" == "100" && -z "$STEP_MULTIPLE" ]]; then
                        MODEL_STEP=$(save_interval "$REPO" "$STEP")    # 4000 or 3000, as saved
                    fi
                    echo "=== $REPO -> $OUT_DIR  (checkpoints: every $MODEL_STEP + last, multiblimp=$DO_MULTIBLIMP) ==="
                    [[ "$DRY_RUN" == "1" ]] && continue

                    if [[ -d "$OUT_DIR" ]]; then
                        find "$OUT_DIR" -name '*.json' -size 0 -print -delete | sed 's/^/  removed empty result file: /'
                    fi
                    eval_model "$REPO" "$OUT_DIR" "$MODEL_STEP" "$DO_MULTIBLIMP" "$LANG_H" "$DATA_SIZE"

                    echo "Clearing HuggingFace model (hub) cache ..."
                    rm -rf "${HF_HOME}/hub" || true
                done
            done
        done
    done
done

echo ""
echo "Done: ${LANGUAGES[*]}"
