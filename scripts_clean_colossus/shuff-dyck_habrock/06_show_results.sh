#!/bin/bash
# Print evaluation results for all subfolders found under <base>/<seed>/<model>/.
#
# Usage:
#   bash scripts_clean_colossus/06_show_results.sh <model> [seed] [base]
#
# Examples:
#   bash scripts_clean_colossus/06_show_results.sh eng-latn-10mb
#   bash scripts_clean_colossus/06_show_results.sh eng-latn-10mb 3407
#   bash scripts_clean_colossus/06_show_results.sh eng-10mb 3407 results/artificial_languages

set -euo pipefail

MODEL="${1:-}"
if [[ -z "$MODEL" ]]; then
    echo "Usage: $0 <model> [seed] [base]  (e.g. eng-latn-10mb 3407 results/new_tokenizers)"
    exit 1
fi

SEED="${2:-3407}"
BASE="${3:-results/new_tokenizers}"

RESULTS_DIR="./${BASE}/${SEED}/${MODEL}"

if [[ ! -d "$RESULTS_DIR" ]]; then
    echo "Results directory not found: $RESULTS_DIR"
    exit 1
fi

# Discover all subfolders present, sorted alphabetically
mapfile -t SUBFOLDERS < <(find "$RESULTS_DIR" -mindepth 1 -maxdepth 1 -type d -exec basename {} \; | sort)

if [[ ${#SUBFOLDERS[@]} -eq 0 ]]; then
    echo "No subfolders found in $RESULTS_DIR"
    exit 0
fi

python3 - "$RESULTS_DIR" "${SUBFOLDERS[@]}" <<'EOF'
import json, os, glob, sys

results_dir = sys.argv[1]
subfolders  = sys.argv[2:]

if not os.path.isdir(results_dir):
    print(f"Results directory not found: {results_dir}")
    sys.exit(1)

has_multiblimp = bool(glob.glob(os.path.join(results_dir, "*/checkpoint-*/multiblimp.json")))
has_posh       = bool(glob.glob(os.path.join(results_dir, "*/checkpoint-*/posh.json")))
has_flores     = bool(glob.glob(os.path.join(results_dir, "*/checkpoint-*/flores_loss.json")))

COL_CKPT   = 10
COL_LOSS   = 10
COL_ACC    = 10
COL_MB     = 10
COL_POSH   = 10
COL_FLORES = 10
HDR = f"  {'Checkpoint':>{COL_CKPT}}  {'Loss':>{COL_LOSS}}  {'Accuracy':>{COL_ACC}}"
if has_multiblimp:
    HDR += f"  {'MultiBLiMP':>{COL_MB}}"
if has_posh:
    HDR += f"  {'POSh':>{COL_POSH}}"
if has_flores:
    HDR += f"  {'FLORES':>{COL_FLORES}}"
extra = (COL_MB + 2 if has_multiblimp else 0) + (COL_POSH + 2 if has_posh else 0) + (COL_FLORES + 2 if has_flores else 0)
SEP = "  " + "-" * (COL_CKPT + COL_LOSS + COL_ACC + 4 + extra)

print()
print("=" * 62)
print(f"  {os.path.basename(results_dir)}")
print("=" * 62)

for subfolder in subfolders:
    model_dir = os.path.join(results_dir, subfolder)
    if not os.path.isdir(model_dir):
        print(f"\n  {subfolder}  (no results yet)")
        continue

    ckpt_dirs = sorted(
        [d for d in os.listdir(model_dir) if d.startswith("checkpoint-")],
        key=lambda x: int(x.split("-")[1]),
    )
    if not ckpt_dirs:
        print(f"\n  {subfolder}  (no checkpoints)")
        continue

    print(f"\n  {subfolder}")
    print(HDR)
    print(SEP)

    for ckpt in ckpt_dirs:
        ckpt_dir = os.path.join(model_dir, ckpt)
        step = int(ckpt.split("-")[1])

        # Validation loss
        loss_files = glob.glob(os.path.join(ckpt_dir, "loss_*.json"))
        loss_str = "n/a"
        if loss_files:
            try:
                with open(loss_files[0]) as f:
                    losses = json.load(f)
                loss_str = f"{sum(losses) / len(losses):.4f}"
            except (json.JSONDecodeError, ValueError):
                pass

        # Benchmark accuracy (language-specific file, not multiblimp/posh/flores)
        EXCLUDED = {"multiblimp.json", "posh.json", "flores_loss.json"}
        acc_str = "n/a"
        for jf in sorted(glob.glob(os.path.join(ckpt_dir, "*.json"))):
            if os.path.basename(jf).startswith("loss_") or os.path.basename(jf) in EXCLUDED:
                continue
            try:
                with open(jf) as f:
                    data = json.load(f)
                if "overall" in data:
                    acc_str = f"{data['overall']:.4f}"
                    break
            except (json.JSONDecodeError, ValueError):
                continue

        # MultiBLiMP
        mb_str = "n/a"
        if has_multiblimp:
            mb_path = os.path.join(ckpt_dir, "multiblimp.json")
            if os.path.exists(mb_path):
                try:
                    with open(mb_path) as f:
                        d = json.load(f)
                    mb_str = f"{d['overall']:.4f}" if "overall" in d else "n/a"
                except (json.JSONDecodeError, ValueError):
                    pass

        # POSh
        posh_str = "n/a"
        if has_posh:
            posh_path = os.path.join(ckpt_dir, "posh.json")
            if os.path.exists(posh_path):
                try:
                    with open(posh_path) as f:
                        d = json.load(f)
                    posh_str = f"{d['overall']:.4f}" if "overall" in d else "n/a"
                except (json.JSONDecodeError, ValueError):
                    pass

        # FLORES out-of-domain loss
        flores_str = "n/a"
        if has_flores:
            flores_path = os.path.join(ckpt_dir, "flores_loss.json")
            if os.path.exists(flores_path):
                try:
                    with open(flores_path) as f:
                        losses = json.load(f)
                    flores_str = f"{sum(losses) / len(losses):.4f}"
                except (json.JSONDecodeError, ValueError, ZeroDivisionError):
                    pass

        row = f"  {step:>{COL_CKPT}}  {loss_str:>{COL_LOSS}}  {acc_str:>{COL_ACC}}"
        if has_multiblimp:
            row += f"  {mb_str:>{COL_MB}}"
        if has_posh:
            row += f"  {posh_str:>{COL_POSH}}"
        if has_flores:
            row += f"  {flores_str:>{COL_FLORES}}"
        print(row)

print()
EOF