#!/bin/bash
# Adds mb_wordorder (word-order MultiBLiMP, eval_files/new_multiblimp/) to every NL model of the project.
# Models are discovered on the Hub (fpadovani + francesca9805): every repo eval_harness.py can map to a
# results folder (baselines, Shuffle-Dyck, in-domain, MP-STRUCT(-CORE/-BCC), art-lang). eval_harness.py
# only computes what a checkpoint is missing, so on evaluated checkpoints it adds just mb_wordorder,
# and a rerun continues where it stopped.
#
#   bash scripts_clean_colossus/eval_mb_wordorder.sh                 # all models
#   bash scripts_clean_colossus/eval_mb_wordorder.sh 1 3             # part 1 of 3 (every 3rd model)
#   LANGS="rus swe tur" bash scripts_clean_colossus/eval_mb_wordorder.sh
#   DRY_RUN=1 bash scripts_clean_colossus/eval_mb_wordorder.sh       # list the models only
#   EVAL_ARGS=--best_only bash scripts_clean_colossus/eval_mb_wordorder.sh   # only the lowest-loss checkpoint per model
# Only models used in the paper are listed (eval_harness.used_in_paper); EXCLUDE: regex of further repos to skip.

set -uo pipefail

PART="${1:-1}"
NPARTS="${2:-1}"
cd "$(dirname "$0")/.."
source .venv/bin/activate
set -a; source secrets.env; set +a
export HF_HOME="${HF_HOME:-/scratch/p318482/hf_cache_eval_wo_${PART}}"
mkdir -p "$HF_HOME"

# "<account> <repo>" for every model eval_harness.py knows, sorted
mapfile -t MODELS < <(LANGS="${LANGS:-}" EXCLUDE="${EXCLUDE:-}" python - <<'EOF'
import os, re
from huggingface_hub import HfApi
import eval_harness as eh
langs, exclude = os.environ["LANGS"].split(), os.environ["EXCLUDE"]
for acct, tok in (("fpadovani", "HF_TOKEN_FPADOVANI"), ("francesca9805", "HF_TOKEN_FRANCESCA")):
    for m in sorted(HfApi(token=os.environ[tok]).list_models(author=acct), key=lambda m: m.id):
        name = m.id.split("/")[1]
        if (langs and name[:3] not in langs) or (exclude and re.search(exclude, name)):
            continue
        if eh.used_in_paper(m.id):   # only the models of the paper (eval_harness.PAPER_FOLDER)
            print(acct, m.id)
EOF
)
echo "${#MODELS[@]} models found${LANGS:+ for $LANGS}."

N=0; FAILED=()
for i in "${!MODELS[@]}"; do
    (( i % NPARTS == PART - 1 )) || continue
    read -r ACCT REPO <<< "${MODELS[$i]}"
    N=$((N + 1))
    echo -e "\n=== [part $PART/$NPARTS, model $N] $REPO ==="
    [[ "${DRY_RUN:-0}" == "1" ]] && continue
    [[ "$ACCT" == fpadovani ]] && export HF_TOKEN="$HF_TOKEN_FPADOVANI" || export HF_TOKEN="$HF_TOKEN_FRANCESCA"
    python eval_harness.py --model "$REPO" --seed "${REPO##*_seed}" --only_grid ${EVAL_ARGS:-} || FAILED+=("$REPO")
done

echo -e "\nPart $PART/$NPARTS done: $N models."
if (( ${#FAILED[@]} )); then
    echo "Failed (rerun to retry): ${FAILED[*]}"
    exit 1
fi
