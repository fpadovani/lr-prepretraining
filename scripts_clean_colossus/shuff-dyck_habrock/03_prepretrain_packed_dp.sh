#!/bin/bash
# Packed in-domain (Dp) pretraining ONLY (no shuff-dyck) — fills in the
# missing "-packed_seed{N}" checkpoints that lang_run_packed_dp.sh's header
# comment flags as absent. As of 2026-09-22 only
# eng-latn-100mb-ppt-Dp-100mb-packed_seed{455,10,3407} exist on the Hub; the
# combos below (seeds 455 and 10 each) are missing:
#   eng-latn-10mb-ppt-Dp-10mb-packed
#   eng-latn-10mb-ppt-Dp-100mb-packed
#   eng-latn-100mb-ppt-Dp-10mb-packed
#
# Runs through the host .venv, NOT the Apptainer container this script used
# to use — this machine currently has no working flash-attention anywhere
# (neither host venv nor container), so there's no path left that gets a
# real flash-attention kernel. train.py itself never forces
# attn_implementation="flash_attention_2" (see its commented-out lines), so
# the model loads fine under the venv with whatever transformers picks by
# default (sdpa) — no code changes needed there.
#
# ── Why packing_strategy is "wrapped", not "bfd" ─────────────────────────────
# packing_strategy="bfd" unconditionally forces trl's padding_free=True
# (trl/trainer/sft_trainer.py), regardless of attention backend. padding_free
# flattens the WHOLE per-device micro-batch — all `bsz` already-packed rows —
# into a single sequence per training step (verified: with bsz=4, per-example
# rows of ~32 tokens each, the collator handed the model one row of shape
# [1, ~126], not [4, 32]). With a working flash-attention kernel, trl also
# passes position_ids that reset at each sub-example boundary, and FA2's
# varlen kernel uses those resets to keep examples from attending to each
# other. Without flash-attention, trl sets return_position_ids=False (see
# sft_trainer.py's `return_position_ids=use_flash_attention`), so NO
# position_ids are passed at all — the model falls back to its own default
# sequential position_ids over the whole flattened length. Since train.py
# sets model.config.n_positions = max_seq_length (512), and the flattened
# length is bsz * max_seq_length (up to 16 * 512 = 8192), those default
# position ids blow straight past n_positions and the position-embedding
# lookup goes out of bounds.
#
# This was NOT a hypothetical: tested locally (tiny GPT2, no GPU) with
# bfd + no flash-attn at bsz=4/max_length=32 (n_positions=32) — the collator
# already flattens to length 126, and the forward pass immediately raises
# "IndexError: index out of range in self" (the CPU equivalent of the CUDA
# `vectorized_gather_kernel index out of bounds` device-side assert seen on
# GPU). Re-running the identical setup with packing_strategy="wrapped"
# confirmed trainer.padding_free is False, the collator keeps normal
# [bsz, max_length] batches, and training completes without error.
#
# "wrapped" packing (concat all examples, chunk to max_length) sidesteps
# padding_free entirely, so it just works with ordinary sdpa/eager attention.
# The tradeoff vs. bfd: an individual example CAN now be split across a chunk
# boundary (bfd's bin-packing guarantees no split; wrapped doesn't). There's
# no bfd-specific "no cross-example attention" property being traded away
# here, though — bfd can't deliver that on this machine either, since it
# still needs flash-attention for it and crashes outright without one.
# per_device_train_batch_size=1 would also dodge the crash under bfd (a
# single already-packed row has nothing to flatten past n_positions) but
# trl explicitly warns against batch size 1 with padding-free training, it's
# far slower, and it still wouldn't give cross-example attention isolation
# without flash-attention — no advantage over "wrapped" here.
#
# Combos are listed explicitly (not derived from a single tokenizer CLI arg)
# so individual ones can be commented out once already trained. Pushed under
# francesca9805 — HF_TOKEN below is a francesca9805-scoped token with no
# write access to fpadovani. Seeds 455 and 10 match the "-packed_seed{N}"
# naming that 04_train_packed_dp.sh expects as its PPT source (run that
# script with PPT_NAMESPACE=francesca9805 to consume these).
#
# Hub run naming:
#   francesca9805/{lang}-{model}mb-ppt-Dp-{data_size}mb-packed_seed{seed}
#
# Usage:
#   bash scripts_clean_colossus/shuff-dyck/03_prepretrain_packed_dp.sh [lang_code] [wandb_project]
#
# Combos are hardcoded ppt_run calls at the bottom of this file — comment one
# out once it's already trained. Seeds can be overridden via env var:
#   SEEDS="455" bash .../03_prepretrain_packed_dp.sh
#
# Examples:
#   bash scripts_clean_colossus/shuff-dyck/03_prepretrain_packed_dp.sh
#   bash scripts_clean_colossus/shuff-dyck/03_prepretrain_packed_dp.sh eng_latn packing_test

set -euo pipefail

# Credentials come from secrets.env (repo root, not in git)
[[ -f secrets.env ]] && { set -a; source secrets.env; set +a; }
export HF_TOKEN="${HF_TOKEN:-${HF_TOKEN_FRANCESCA:-}}"
export WANDB_API_KEY="${WANDB_API_KEY:-${WANDB_API_KEY_SHARED:-}}"

LANG_CODE="${1:-eng_latn}"
WANDB_PROJECT="${2:-new_tokenizers}"

LANG_HYPHEN="${LANG_CODE//_/-}"

# ── Language name (used in Dp repo names) ─────────────────────────────────────
case "$LANG_CODE" in
    eng_latn) LANG_NAME="english"    ;;
    tur_latn) LANG_NAME="turkish"    ;;
    isl_latn) LANG_NAME="icelandic"  ;;
    nld_latn) LANG_NAME="dutch"      ;;
    zho_hans) LANG_NAME="chinese"    ;;
    jpn_jpan) LANG_NAME="japanese"   ;;
    dan_latn) LANG_NAME="danish"     ;;
    ita_latn) LANG_NAME="italian"    ;;
    rus_cyrl) LANG_NAME="russian"    ;;
    hin_deva) LANG_NAME="hindi"      ;;
    urd_arab) LANG_NAME="urdu"       ;;
    ind_latn) LANG_NAME="indonesian" ;;
    eus_latn) LANG_NAME="basque"     ;;
    swa_latn) LANG_NAME="swahili"    ;;
    heb_hebr) LANG_NAME="hebrew"     ;;
    swe_latn) LANG_NAME="swedish"    ;;
    tam_taml) LANG_NAME="tamil"      ;;
    arb_arab) LANG_NAME="arabic"     ;;
    nor_latn) LANG_NAME="norwegian"  ;;
    *) echo "Unknown language code: $LANG_CODE"; exit 1 ;;
esac

# Seeds trained together in one train.py call (train.py loops seed_list
# internally and auto-suffixes hub_model_id with _seed{N} per seed — same
# pattern 03_prepretrain.sh uses with SEEDS="[3407,455,10]").
SEEDS_STR="${SEEDS:-455 10}"
SEEDS_JSON="[$(echo "$SEEDS_STR" | tr ' ' ',')]"

HUB_NAMESPACE="francesca9805"

LR="5e-4"
WARMUP_STEPS=1000
GRAD_ACCUM=2
MAX_SEQ_LEN=512
PACKING_STRATEGY="wrapped"
# Must match 04_train_packed_dp.sh's PPT_SUBFOLDER="checkpoint-500" — that
# checkpoint has to exist.
MAX_STEPS=500
SAVE_STEPS=500

PYTHON="${PYTHON:-.venv/bin/python}"

echo "Language        : $LANG_NAME  ($LANG_HYPHEN)"
echo "Seeds           : $SEEDS_STR  (single train.py call per pair, seeds looped internally)"
echo "Packing         : $PACKING_STRATEGY (max_length=$MAX_SEQ_LEN) — normal attention, no flash-attn (see header)"
echo "Hub namespace   : $HUB_NAMESPACE"
echo ""

ppt_run() {
    local MODEL_SIZE="$1"
    local DATA_SIZE="$2"

    local TOKENIZER="goldfish-models/${LANG_CODE}_${MODEL_SIZE}mb"
    local TOK="fpadovani/goldfish-tokenizer-${LANG_HYPHEN}-${MODEL_SIZE}mb"
    local DATA="fpadovani/goldfish-Dp-${LANG_NAME}-${DATA_SIZE}mb-tokenized"
    local RUN_NAME="${LANG_HYPHEN}-${MODEL_SIZE}mb-ppt-Dp-${DATA_SIZE}mb-packed"

    echo "$RUN_NAME  (seeds ${SEEDS_STR}, data=$DATA)"
    CUDA_VISIBLE_DEVICES=0 "$PYTHON" train.py \
        --model_name      "$TOKENIZER" \
        --tokenizer_name  "$TOK" \
        --data_dir        "$DATA" \
        --output_dir      "./output/${RUN_NAME}" \
        --hub_model_id    "${HUB_NAMESPACE}/${RUN_NAME}" \
        --reinit          True \
        --bsz             16 \
        --lr              "$LR" \
        --warmup_steps    "$WARMUP_STEPS" \
        --gradient_accumulation_steps "$GRAD_ACCUM" \
        --max_steps       "$MAX_STEPS" \
        --save_steps      "$SAVE_STEPS" \
        --packing         True \
        --packing_strategy "$PACKING_STRATEGY" \
        --max_seq_length  "$MAX_SEQ_LEN" \
        --wandb_project   "$WANDB_PROJECT" \
        --wandb_run_name  "$RUN_NAME" \
        --seeds           "$SEEDS_JSON"
    rm -rf "./output/${RUN_NAME}"*
    echo ""
}

# MODEL_SIZE DATA_SIZE combos, listed explicitly so any already trained can
# just be commented out. 100:100 already exists under fpadovani (older,
# flash-attn+container pipeline) — left commented below.
ppt_run 10  10
ppt_run 10  100
ppt_run 100 10
# ppt_run 100 100   # already on Hub: fpadovani/eng-latn-100mb-ppt-Dp-100mb-packed_seed{455,10,3407} — uncomment to redo
