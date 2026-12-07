#!/bin/bash
# Evaluates every checkpoint of every artificial-language NL model on the Hub (francesca9805)
# trained by 04b_train_art_lang.sh:
#   <lang3>-100mb-after-wc-<variant>-<wo>-ckpt500-packed-bfdiso_seed<N>
#   variant: uniform-newlex | zipf-newlex | loglinear-newlex
#
# Each model is evaluated with eval_harness.py, which derives the language, NL data size and results
# folder from the model name and computes, per checkpoint:
#   validation loss, the language's BLiMP-style benchmark (+ PoSH for English, ZhoBLiMP-SLLN for
#   Chinese, ConVerSa for Italian), MultiBLiMP and mb_wordorder where the language has them.
# Results: results/art_lang_final/<seed>/<lang>-100mb/after-wc-<variant>-<wo>-100mb-packed-bfdiso/checkpoint-<step>/
#
# Only missing result files are computed, so reruns resume where they stopped; empty (0-byte) result
# files left by interrupted runs are deleted first.
#
# Usage (from the repo root):
#   bash scripts_clean_colossus/art-lang/eval_art_lang.sh [lang_code]       # e.g. ita_latn, ita-latn or ita; default all
#   DRY_RUN=1 bash scripts_clean_colossus/art-lang/eval_art_lang.sh         # list the models only
#   STEP_MULTIPLE=12000 bash scripts_clean_colossus/art-lang/eval_art_lang.sh
#       checkpoints not evaluated yet: only every N steps, plus the last one (default: every checkpoint)

set -euo pipefail

source .venv/bin/activate

LANG_FILTER="${1:-all}"
LANG_FILTER="${LANG_FILTER//_/-}"   # accept ita_latn, ita-latn or ita
LANG_FILTER="${LANG_FILTER%%-*}"    # repos use the 3-letter code only
DRY_RUN="${DRY_RUN:-0}"

[[ -f secrets.env ]] && { set -a; source secrets.env; set +a; }
export HF_TOKEN="$HF_TOKEN_FRANCESCA"   # the models live under francesca9805
# Own cache folder on /scratch per invocation ($$), deleted when the script ends (also on Ctrl-C /
# kill). A cache passed in via HF_HOME is left alone (only its hub/ part is cleared per model).
if [[ -z "${HF_HOME:-}" ]]; then
    export HF_HOME="/scratch/p318482/hf_cache_eval_$$"
    trap 'echo "Removing cache folder $HF_HOME ..."; rm -rf "$HF_HOME"' EXIT
fi
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TMPDIR="${HF_HOME}/tmp"
export TMP="$TMPDIR" TEMP="$TMPDIR"
mkdir -p "$HF_HOME" "$TMPDIR"

HUB_ACCOUNT="francesca9805"
RESULTS_ROOT="./results/art_lang_final"

GRID_ARGS=()
[[ -n "${STEP_MULTIPLE:-}" ]] && GRID_ARGS=(--only_grid --grid "$STEP_MULTIPLE")

# "<repo> <lang3> <variant> <wo> <seed>" for every art-lang NL model of the paper, sorted
mapfile -t MODELS < <(python - "$HUB_ACCOUNT" "$LANG_FILTER" <<'EOF'
import re, sys
from huggingface_hub import HfApi
account, lang_filter = sys.argv[1], sys.argv[2]
pat = re.compile(r"^([a-z]{3})-100mb-after-wc-((?:uniform|zipf|loglinear)-newlex)-(before|after)-ckpt500-packed-bfdiso_seed(\d+)$")
rows = []
for m in HfApi().list_models(author=account, search="-after-wc-"):
    hit = pat.match(m.id.split("/", 1)[1])
    if hit and lang_filter in ("all", hit.group(1)):
        lang, variant, wo, seed = hit.groups()
        rows.append((lang, variant, wo, int(seed), m.id))
for lang, variant, wo, seed, repo in sorted(rows):
    print(repo, lang, variant, wo, seed)
EOF
)

CKPT_DESC="all"; [[ -n "${STEP_MULTIPLE:-}" ]] && CKPT_DESC="every $STEP_MULTIPLE steps + last"
echo "Found ${#MODELS[@]} art-lang NL models on the Hub (filter: ${LANG_FILTER}; checkpoints: ${CKPT_DESC})."
[[ ${#MODELS[@]} -eq 0 ]] && exit 0

N=0
for LINE in "${MODELS[@]}"; do
    read -r REPO LANG3 VARIANT WO SEED <<< "$LINE"
    N=$((N + 1))
    echo ""
    echo "=== [$N/${#MODELS[@]}] $REPO ==="
    [[ "$DRY_RUN" == "1" ]] && continue

    find "$RESULTS_ROOT/$SEED" -path "*/${LANG3}-*-100mb/after-wc-${VARIANT}-${WO}-100mb-packed-bfdiso/*" -name '*.json' -size 0 \
        -print -delete 2>/dev/null | sed 's/^/  removed empty result file: /' || true

    python eval_harness.py --model "$REPO" --seed "$SEED" "${GRID_ARGS[@]}"

    echo "Clearing HuggingFace model (hub) cache ..."
    rm -rf "${HF_HOME}/hub" || true
done

echo ""
echo "All ${#MODELS[@]} art-lang models processed."
