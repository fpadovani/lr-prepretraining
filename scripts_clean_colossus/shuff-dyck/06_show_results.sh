#!/bin/bash
# Print evaluation results for one model directory, comparing three conditions
# side by side, per NL data size (10mb, 100mb):
#   dyck   = after-shuff-dyck-<data>mb
#   base   = baseline-<data>mb
#   bfdiso = after-in-domain-<data>mb-packed-bfdiso   (in-domain PPT, isolated bfd packing)
#
# Rows are all checkpoint steps found in any of the three conditions. A field
# is left EMPTY when that condition has no result for that checkpoint/metric
# yet (not evaluated, still running, or an empty/broken result file).
#
# Table 1: validation loss + language benchmark accuracy (BLiMP-style, summed
#          log-prob), plus AccMean (the *_mean.json file written with
#          --reduction mean) when at least one condition has it.
# Table 2: MultiBLiMP / PoSH (English only) / FLORES loss, each shown only if
#          at least one condition has that metric for this data size.
#
# Usage:
#   bash scripts_clean_colossus/shuff-dyck/06_show_results.sh <model> [seed] [base]
#
# Examples:
#   bash scripts_clean_colossus/shuff-dyck/06_show_results.sh eng-latn-100mb 10
#   bash scripts_clean_colossus/shuff-dyck/06_show_results.sh tur-latn-10mb 455
#   CONDS=dyck,base bash scripts_clean_colossus/shuff-dyck/06_show_results.sh swa-latn-100mb 10
#
#   art    = after-wc-<cond>-<before|after>-<data>mb-packed-bfdiso from ART_BASE
#            (default results/art_lang_final; artificial-language PPT, 100mb data only;
#            one column per word order, "art-before" / "art-after", when a language has both)
#
# CONDS: comma-separated subset of dyck,base,bfdiso,art to show (default: all four).
#
# (The previous version, with plain / packed-bfd / packed-wrapped columns and
# --compare mode, is in git history. A "--compare" argument is still accepted
# and ignored.)

set -euo pipefail

ARGS=()
for arg in "$@"; do
    [[ "$arg" == "--compare" ]] || ARGS+=("$arg")
done
set -- "${ARGS[@]+"${ARGS[@]}"}"

MODEL="${1:-}"
if [[ -z "$MODEL" ]]; then
    echo "Usage: $0 <model> [seed] [base]  (e.g. eng-latn-100mb 10)"
    exit 1
fi

SEED="${2:-3407}"
BASE="${3:-results/new_tokenizers}"

RESULTS_DIR="./${BASE}/${SEED}/${MODEL}"

if [[ ! -d "$RESULTS_DIR" ]]; then
    echo "Results directory not found: $RESULTS_DIR"
    exit 1
fi

ART_DIR="./${ART_BASE:-results/art_lang_final}/${SEED}/${MODEL}"

python3 - "$RESULTS_DIR" "${CONDS:-dyck,base,bfdiso,art}" "$ART_DIR" <<'EOF'
import glob, json, os, sys

results_dir = sys.argv[1]
SHOW = sys.argv[2].split(",")
art_dir = sys.argv[3]

CONDITIONS = [
    ("dyck",   "after-shuff-dyck-{d}"),
    ("base",   "baseline-{d}"),
    ("bfdiso", "after-in-domain-{d}-packed-bfdiso"),
]
CONDITIONS = [c for c in CONDITIONS if c[0] in SHOW]
NON_BENCHMARK = {"multiblimp.json", "posh.json", "flores_loss.json"}


def read_json(path):
    """Parsed JSON, or None if missing, empty or broken."""
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def mean_loss(path):
    d = read_json(path)
    if isinstance(d, list) and d:
        return sum(d) / len(d)
    return None


def load_ckpt_metrics(cond_dir):
    """step -> {"loss", "acc", "acc_mean", "mb", "posh", "flores"}; a value is None if not available."""
    metrics = {}
    if not os.path.isdir(cond_dir):
        return metrics
    for ckpt in os.listdir(cond_dir):
        if not ckpt.startswith("checkpoint-"):
            continue
        cdir = os.path.join(cond_dir, ckpt)
        loss_files = glob.glob(os.path.join(cdir, "loss_*.json"))
        acc = acc_mean = None
        for jf in sorted(glob.glob(os.path.join(cdir, "*.json"))):
            name = os.path.basename(jf)
            if name.startswith("loss_") or name in NON_BENCHMARK:
                continue
            d = read_json(jf)
            if not (isinstance(d, dict) and "overall" in d):
                continue
            if name.endswith("_mean.json"):
                acc_mean = acc_mean if acc_mean is not None else d["overall"]
            elif acc is None:
                acc = d["overall"]
        mb, posh = read_json(os.path.join(cdir, "multiblimp.json")), read_json(os.path.join(cdir, "posh.json"))
        metrics[int(ckpt.split("-")[1])] = {
            "loss":   mean_loss(loss_files[0]) if loss_files else None,
            "acc":    acc,
            "acc_mean": acc_mean,
            "mb":     mb.get("overall") if isinstance(mb, dict) else None,
            "posh":   posh.get("overall") if isinstance(posh, dict) else None,
            "flores": mean_loss(os.path.join(cdir, "flores_loss.json")),
        }
    return metrics


def cell(v, width):
    return f"{v:.4f}".rjust(width) if v is not None else " " * width


print()
print("=" * 70)
print(f"  {os.path.basename(results_dir)}   (seed: {os.path.basename(os.path.dirname(results_dir))})")
print("=" * 70)

COL = 12
for data_size in ("10mb", "100mb"):
    group = [(label, os.path.join(results_dir, tpl.format(d=data_size))) for label, tpl in CONDITIONS]
    if "art" in SHOW:
        art = sorted(glob.glob(os.path.join(art_dir, f"after-wc-*-{data_size}-packed-bfdiso")))
        for path in art:
            wo = os.path.basename(path).split("-")[-4]          # "before" / "after"
            group.append(("art" if len(art) == 1 else f"art-{wo}", path))
    present = [(label, path) for label, path in group if os.path.isdir(path)]
    if not present:
        continue
    metrics = {label: load_ckpt_metrics(path) for label, path in group}
    steps = sorted(set().union(*(m.keys() for m in metrics.values())))
    missing = [label for label, path in group if not os.path.isdir(path)]

    print(f"\n  NL data size: {data_size}    (dyck = shuff-dyck PPT, base = no PPT, bfdiso = in-domain PPT, isolated bfd, art = artificial-language PPT)")
    if missing:
        print(f"  no results folder yet for: {', '.join(missing)}")
    if not steps:
        print("  (no checkpoints found)")
        continue

    def table(fields):
        header = f"  {'Checkpoint':>{COL}}"
        for title, key in fields:
            for label, _ in group:
                header += f"  {title + '(' + label + ')':>{COL}}"
        print(header)
        print("  " + "-" * (len(header) - 2))
        for step in steps:
            row = f"  {step:>{COL}}"
            for _, key in fields:
                for label, _ in group:
                    row += "  " + cell(metrics[label].get(step, {}).get(key), COL)
            print(row)

    # Table 1: loss + language benchmark accuracy
    has_mean = any(m.get("acc_mean") is not None for cm in metrics.values() for m in cm.values())
    table([("Loss", "loss"), ("Acc", "acc")] + ([("AccMean", "acc_mean")] if has_mean else []))

    # Table 2: extra metrics that exist for at least one condition here
    extra = [(title, key) for title, key in (("MB", "mb"), ("POSh", "posh"), ("FLORES", "flores"))
             if any(m.get(key) is not None for cm in metrics.values() for m in cm.values())]
    if extra:
        print()
        table(extra)

print()
EOF
