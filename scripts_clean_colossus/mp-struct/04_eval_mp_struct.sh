#!/bin/bash
# Evaluates every checkpoint of every MP-STRUCT NL model on the Hub (francesca9805, trained by
# 03_train_nl_mp_struct.sh) with eval_harness.py. PPT_VARIANT picks the models:
#
#   PPT_VARIANT      languages        NL models (…_seed<N>)                                 results
#   mp-struct        all 19           <lang>-<m>mb-after-ppt-mp-struct-<d>mb-ckpt500        results/mp_struct/
#   mp-struct-core   all 19           <lang>-<m>mb-after-ppt-mp-struct-core-<d>mb-ckpt500   results/mp_struct_core/
#   mp-struct-bcc    eng, nld, zho    <lang>-<m>mb-after-ppt-mp-struct-bcc-<d>mb-ckpt500    results/mp_struct_bcc/
#
# eval_harness.py derives the language, NL data size and results folder from the model name
# (<results>/<seed>/<lang>-<m>mb/after-ppt-<variant>-<d>mb/checkpoint-<step>/) and computes, per checkpoint:
# validation loss, the language's BLiMP-style benchmark (+ PoSH for English, ZhoBLiMP-SLLN for Chinese,
# ConVerSa for Italian), MultiBLiMP and mb_wordorder where the language has them. Only missing result
# files are computed, so reruns resume where they stopped and pick up new models / checkpoints.
#
# Usage (from the repo root):
#   PPT_VARIANT=mp-struct      bash scripts_clean_colossus/mp-struct/04_eval_mp_struct.sh [lang_code ...]
#   PPT_VARIANT=mp-struct-core bash scripts_clean_colossus/mp-struct/04_eval_mp_struct.sh
#   PPT_VARIANT=mp-struct-bcc  bash scripts_clean_colossus/mp-struct/04_eval_mp_struct.sh
#     lang_code : e.g. eng_latn or eng-latn (default: all models of the variant)
#   SEEDS="10 455 3407" ...   # default: all three
#   DRY_RUN=1 ...             # list the models only
#   CUDA_VISIBLE_DEVICES=1 ...

set -euo pipefail

source .venv/bin/activate
[[ -f secrets.env ]] && { set -a; source secrets.env; set +a; }
export HF_TOKEN="$HF_TOKEN_FRANCESCA"   # the MP-STRUCT models live under francesca9805

PPT_VARIANT="${PPT_VARIANT:-mp-struct}"
case "$PPT_VARIANT" in
    mp-struct|mp-struct-core|mp-struct-bcc) ;;
    *) echo "Unknown PPT_VARIANT: $PPT_VARIANT (expected mp-struct, mp-struct-core or mp-struct-bcc)" >&2; exit 1 ;;
esac
read -ra SEEDS <<< "${SEEDS:-10 455 3407}"
DRY_RUN="${DRY_RUN:-0}"
LANGS="${*//_/-}"                       # empty = all languages

# Own cache folder on /scratch (benchmarks, model checkpoints), deleted when the script ends.
if [[ -z "${HF_HOME:-}" ]]; then
    export HF_HOME="/scratch/p318482/hf_cache_eval_${PPT_VARIANT}_$$"
    trap 'echo "Removing cache folder $HF_HOME ..."; rm -rf "$HF_HOME"' EXIT
fi
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TMPDIR="${HF_HOME}/tmp"
export TMP="$TMPDIR" TEMP="$TMPDIR"
mkdir -p "$HF_HOME" "$TMPDIR"

# "<repo> <seed>" per NL model of $PPT_VARIANT on the Hub, filtered by language and seed, sorted
mapfile -t MODELS < <(python - "$PPT_VARIANT" "$LANGS" "${SEEDS[*]}" <<'EOF'
import re, sys
from huggingface_hub import HfApi
variant, langs, seeds = sys.argv[1], sys.argv[2].split(), sys.argv[3].split()
# exact variant: "mp-struct" must not match the -core / -bcc models
pat = re.compile(rf"^([a-z]{{3}}-[a-z]{{4}})-\d+mb-after-ppt-{re.escape(variant)}-\d+mb-ckpt500_seed(\d+)$")
rows = []
for m in HfApi().list_models(author="francesca9805", search=f"after-ppt-{variant}"):
    hit = pat.match(m.id.split("/", 1)[1])
    if hit and (not langs or hit.group(1) in langs) and hit.group(2) in seeds:
        rows.append((m.id, hit.group(2)))
for repo, seed in sorted(rows):
    print(repo, seed)
EOF
)

echo "Found ${#MODELS[@]} ${PPT_VARIANT} NL models (languages: ${LANGS:-all}; seeds: ${SEEDS[*]})."
[[ ${#MODELS[@]} -eq 0 ]] && exit 0

N=0; FAILED=()
for LINE in "${MODELS[@]}"; do
    read -r REPO SEED <<< "$LINE"
    N=$((N + 1))
    echo ""
    echo "=== [$N/${#MODELS[@]}] $REPO ==="
    [[ "$DRY_RUN" == "1" ]] && continue

    python eval_harness.py --model "$REPO" --seed "$SEED" || { echo "  !! $REPO failed -- continuing"; FAILED+=("$REPO"); }

    echo "Clearing HuggingFace model (hub) cache ..."
    rm -rf "${HF_HOME}/hub" || true
done

echo ""
echo "Done: ${#MODELS[@]} ${PPT_VARIANT} models."
if (( ${#FAILED[@]} )); then
    echo "Failed (rerun to retry): ${FAILED[*]}"
    exit 1
fi
