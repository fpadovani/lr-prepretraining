"""
eval_flores.py  —  FLORES out-of-domain loss evaluation.

Stage 1 (tokenize): download FLORES dev+devtest for each language, tokenize with
                    the 10mb and 100mb goldfish tokenizers, and push to Hub as
                    fpadovani/flores-{lang}-tokenized-{size}mb.
                    Already-existing Hub repos are skipped automatically.

Stage 2 (evaluate): for every existing checkpoint directory under
                      results/{root}/{seed}/{lang}-{size}mb/{condition}/checkpoint-N/
                    (i.e. checkpoints the evaluation scripts have already evaluated), compute
                    per-sentence cross-entropy loss on the matching FLORES dataset
                    and save flores_loss.json alongside the other eval metrics.
                    Conditions (each same-size and cross-size), selected with --conditions
                    (default: all but "art"):
                      baseline        new_tokenizers  baseline-{size}mb / baseline-{cross}mb
                      shuff-dyck      new_tokenizers  after-shuff-dyck-{size}mb / ...-{cross}mb
                      bfdiso          new_tokenizers  after-in-domain-{size}mb-packed-bfdiso / ...
                      mp-struct       mp_struct       after-ppt-mp-struct-{size}mb / ...-{cross}mb
                      mp-struct-core  mp_struct_core  after-ppt-mp-struct-core-{size}mb / ...
                      art-uniform     art_lang_final  after-wc-uniform-newlex-{before|after}-{size}mb-packed-bfdiso
                      art-zipf        art_lang_final  after-wc-zipf-newlex-...
                      art-loglinear   art_lang_final  after-wc-loglinear-newlex-...
                      art             art_lang_final  every after-wc-* folder (not default)
                    The FLORES dataset used matches the tokenizer of each condition.
                    Already-existing flores_loss.json files are skipped.
                    Cached model weights are deleted from disk after each condition.

Usage:
    python eval_flores.py tokenize                     # all languages
    python eval_flores.py tokenize --lang eng-latn    # single language
    python eval_flores.py evaluate                     # all languages, seeds 10/455/3407
    python eval_flores.py evaluate --lang eng-latn    # single language
    python eval_flores.py evaluate --lang eng-latn --seeds 10 --step_multiple 12000
    python eval_flores.py evaluate --conditions baseline,shuff-dyck,bfdiso
    python eval_flores.py evaluate --conditions mp-struct,mp-struct-core
    python eval_flores.py evaluate --lang jpn-jpan --conditions art-uniform,art-zipf,art-loglinear
    python eval_flores.py evaluate --lang jpn-jpan --conditions art   # every artificial-language model
"""

import glob
import json
import os
import re
import shutil
import statistics

import datasets
import fire
import torch
import torch.nn.functional as F
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer

# ── Config ────────────────────────────────────────────────────────────────────

FLORES_HF_NAME = "facebook/flores"
MAX_LENGTH     = 128
BSZ            = 32

FLORES_LANG = {
    "eng-latn": "eng_Latn",
    "tur-latn": "tur_Latn",
    "nld-latn": "nld_Latn",
    "jpn-jpan": "jpn_Jpan",
    "dan-latn": "dan_Latn",
    "rus-cyrl": "rus_Cyrl",
    "hin-deva": "hin_Deva",
    "heb-hebr": "heb_Hebr",
    "isl-latn": "isl_Latn",
    "ind-latn": "ind_Latn",
    "urd-arab": "urd_Arab",
    "eus-latn": "eus_Latn",
    "swa-latn": "swh_Latn",   
    "ita-latn": "ita_Latn",
    "swe-latn": "swe_Latn",
    "zho-hans": "zho_Hans",
    "tam-taml": "tam_Taml",
    "arb-arab": "arb_Arab",
    "nor-latn": "nob_Latn",   
}


# (key, results root, condition folder, Hub repo, FLORES tokenizer size)
ALL_CONDITIONS = [
    ("baseline",       "new_tokenizers", "baseline-{size}mb",                       "fpadovani/{lang}-{size}mb-{size}mb_seed{seed}",                                          "{size}"),
    ("baseline",       "new_tokenizers", "baseline-{cross}mb",                      "fpadovani/{lang}-{size}mb-{cross}mb_seed{seed}",                                         "{cross}"),
    ("shuff-dyck",     "new_tokenizers", "after-shuff-dyck-{size}mb",               "fpadovani/{lang}-{size}mb-after-ppt-shuff-dyck-{size}mb-ckpt500_seed{seed}",            "{size}"),
    ("shuff-dyck",     "new_tokenizers", "after-shuff-dyck-{cross}mb",              "fpadovani/{lang}-{size}mb-after-ppt-shuff-dyck-{cross}mb-ckpt500_seed{seed}",           "{cross}"),
    ("bfdiso",         "new_tokenizers", "after-in-domain-{size}mb-packed-bfdiso",  "francesca9805/{lang}-{size}mb-after-ppt-Dp-{size}mb-packed-bfdiso-ckpt500_seed{seed}",  "{size}"),
    ("bfdiso",         "new_tokenizers", "after-in-domain-{cross}mb-packed-bfdiso", "francesca9805/{lang}-{size}mb-after-ppt-Dp-{cross}mb-packed-bfdiso-ckpt500_seed{seed}", "{cross}"),
    ("mp-struct",      "mp_struct",      "after-ppt-mp-struct-{size}mb",            "francesca9805/{lang}-{size}mb-after-ppt-mp-struct-{size}mb-ckpt500_seed{seed}",         "{size}"),
    ("mp-struct",      "mp_struct",      "after-ppt-mp-struct-{cross}mb",           "francesca9805/{lang}-{size}mb-after-ppt-mp-struct-{cross}mb-ckpt500_seed{seed}",        "{cross}"),
    ("mp-struct-core", "mp_struct_core", "after-ppt-mp-struct-core-{size}mb",       "francesca9805/{lang}-{size}mb-after-ppt-mp-struct-core-{size}mb-ckpt500_seed{seed}",    "{size}"),
    ("mp-struct-core", "mp_struct_core", "after-ppt-mp-struct-core-{cross}mb",      "francesca9805/{lang}-{size}mb-after-ppt-mp-struct-core-{cross}mb-ckpt500_seed{seed}",   "{cross}"),
]
# artificial-language models (results/art_lang_final), one key per vocabulary distribution;
# "art" = every after-wc-* folder (also e.g. the from-eng / from-jpn variants)
ART_VARIANTS = {"art-uniform": "uniform-newlex", "art-zipf": "zipf-newlex", "art-loglinear": "loglinear-newlex"}
DEFAULT_CONDITIONS = "baseline,shuff-dyck,bfdiso,mp-struct,mp-struct-core,art-uniform,art-zipf,art-loglinear"


# ── Helpers ───────────────────────────────────────────────────────────────────

def _hub_repo_exists(repo_id):
    try:
        HfApi().repo_info(repo_id)
        return True
    except Exception:
        return False


def _delete_hf_model_cache(hub_repo):
    """Delete local HuggingFace cache for a model repo to free disk space."""
    from huggingface_hub.constants import HF_HUB_CACHE   # honours HF_HOME
    model_cache = os.path.join(HF_HUB_CACHE, "models--" + hub_repo.replace("/", "--"))
    if os.path.isdir(model_cache):
        shutil.rmtree(model_cache)
        print(f"    cache deleted: {model_cache}")


@torch.inference_mode()
def _sentence_losses(model, ids, mask):
    """Per-sentence mean cross-entropy loss for a batch (padding excluded)."""
    logits  = model(input_ids=ids, attention_mask=mask, return_dict=True).logits
    lengths = mask.sum(dim=1)
    losses  = []
    for i in range(ids.shape[0]):
        n = lengths[i].item()
        if n < 2:
            continue
        loss = F.cross_entropy(
            logits[i, :n - 1], ids[i, 1:n], reduction="mean"
        ).item()
        losses.append(loss)
    return losses


def _compute_flores_loss(model, flores_ds, bsz=BSZ):
    """Return a list of per-sentence losses over the full tokenized FLORES dataset."""
    losses = []
    for start in range(0, len(flores_ds), bsz):
        batch = flores_ds[start : start + bsz]
        ids   = torch.tensor(batch["input_ids"]).cuda()
        mask  = torch.tensor(batch["attention_mask"]).cuda()
        losses.extend(_sentence_losses(model, ids, mask))
    return losses


# ── Stage 1: tokenize ─────────────────────────────────────────────────────────

def tokenize(lang=None):
    """Tokenize FLORES dev+devtest with 10mb and 100mb tokenizers and push to Hub."""
    langs = [lang] if lang else sorted(FLORES_LANG.keys())

    for lg in langs:
        flores_config = FLORES_LANG[lg]
        print(f"\n{'='*60}")
        print(f"  {lg}  ({flores_config})")
        print(f"{'='*60}")

        # Load and combine FLORES dev + devtest once per language
        print("  Loading FLORES dev + devtest ...")
        dev     = datasets.load_dataset(FLORES_HF_NAME, flores_config, split="dev")
        devtest = datasets.load_dataset(FLORES_HF_NAME, flores_config, split="devtest")
        combined = datasets.concatenate_datasets([dev, devtest])
        print(f"  {len(combined)} sentences (dev={len(dev)}, devtest={len(devtest)})")

        for size in ("10", "100"):
            out_repo = f"fpadovani/flores-{lg}-tokenized-{size}mb"
            tok_repo = f"fpadovani/goldfish-tokenizer-{lg}-{size}mb"

            if _hub_repo_exists(out_repo):
                print(f"\n  [{size}mb] {out_repo} already on Hub — skipping.")
                continue

            print(f"\n  [{size}mb] tokenizer: {tok_repo}")
            tokenizer = AutoTokenizer.from_pretrained(tok_repo, use_fast=False)

            def tokenize_batch(examples, tok=tokenizer):
                enc = tok(
                    examples["sentence"],
                    truncation=True,
                    max_length=MAX_LENGTH,
                    padding="max_length",
                )
                return {
                    "input_ids":      enc["input_ids"],
                    "attention_mask": enc["attention_mask"],
                }

            tok_ds = combined.map(tokenize_batch, batched=True)
            tok_ds = tok_ds.remove_columns(
                [c for c in tok_ds.column_names if c not in {"input_ids", "attention_mask"}]
            )

            print(f"  Pushing to {out_repo} ...")
            tok_ds.push_to_hub(out_repo)
            print(f"  Done → {out_repo}  ({len(tok_ds)} rows)")


# ── Stage 2: evaluate ─────────────────────────────────────────────────────────

def evaluate(lang=None, seeds=(10, 455, 3407), conditions=DEFAULT_CONDITIONS, step_multiple=None, data_sizes=(10, 100)):
    """Compute flores_loss.json for every evaluated checkpoint of the selected conditions.

    seeds         : one seed or several (e.g. --seeds 10 or --seeds 10,455,3407)
    data_sizes    : NL data sizes to evaluate (e.g. --data_sizes 100: only baseline-100mb,
                    after-shuff-dyck-100mb, ... for both model sizes); default both
    conditions    : comma-separated keys from ALL_CONDITIONS and ART_VARIANTS (default: all of
                    them), plus "art": every artificial-language NL model evaluated by
                    scripts_clean_colossus/art-lang/eval_art_lang.sh, under
                    results/art_lang_final/{seed}/{lang}-{size}mb/after-wc-*-{size}mb-packed-bfdiso
    step_multiple : if set, only checkpoints whose step is a multiple of it, plus the
                    last one (same rule as eval_checkpoint.py / eval.sh)
    """
    langs = [lang] if lang else sorted(FLORES_LANG.keys())
    seeds = [seeds] if isinstance(seeds, int) else [int(s) for s in (seeds.split(",") if isinstance(seeds, str) else seeds)]
    wanted = set(conditions.split(",") if isinstance(conditions, str) else conditions)
    known = {c[0] for c in ALL_CONDITIONS} | {"art"} | set(ART_VARIANTS)
    unknown = wanted - known
    if unknown:
        raise ValueError(f"Unknown condition(s) {sorted(unknown)}; choose from {sorted(known)}")

    data_sizes = {str(data_sizes)} if isinstance(data_sizes, int) else {str(d) for d in (data_sizes.split(",") if isinstance(data_sizes, str) else data_sizes)}

    for seed in seeds:
        print(f"\n######## seed {seed} ########")
        _evaluate_seed(langs, seed, wanted, step_multiple, data_sizes)


def _art_entries(lg, size, seed, variants=None):
    """(cond name, results dir, Hub repo, FLORES tokenizer size) of the art-lang NL models of
    one language/model size/seed, one per word order (results/art_lang_final layout).
    variants: art-lang conditions to keep (e.g. {"uniform-newlex"}); None = all."""
    art_root = os.path.join("results", "art_lang_final", str(seed), f"{lg}-{size}mb")
    out = []
    for d in sorted(glob.glob(os.path.join(art_root, f"after-wc-*-{size}mb-packed-bfdiso"))):
        m = re.fullmatch(rf"after-wc-(.+)-(before|after)-{size}mb-packed-bfdiso", os.path.basename(d))
        if m and (variants is None or m.group(1) in variants):
            repo = f"francesca9805/{lg[:3]}-{size}mb-after-wc-{m.group(1)}-{m.group(2)}-ckpt500-packed-bfdiso_seed{seed}"
            out.append((os.path.basename(d), d, repo, size))   # same-size NL data -> same tokenizer
    return out


def _evaluate_seed(langs, seed, wanted, step_multiple, data_sizes):
    for lg in langs:
        for size in ("10", "100"):
            cross   = "100" if size == "10" else "10"
            entries = []
            for cond_key, root, cond_tpl, hub_tpl, tok_size_tpl in ALL_CONDITIONS:
                if cond_key in wanted:
                    cond = cond_tpl.format(size=size, cross=cross)
                    entries.append((cond, os.path.join("results", root, str(seed), f"{lg}-{size}mb", cond),
                                    hub_tpl.format(lang=lg, size=size, cross=cross, seed=seed),
                                    tok_size_tpl.format(size=size, cross=cross)))
            if "art" in wanted:
                entries.extend(_art_entries(lg, size, seed))
            else:
                variants = {v for k, v in ART_VARIANTS.items() if k in wanted}
                if variants:
                    entries.extend(_art_entries(lg, size, seed, variants))
            # e[3] = FLORES tokenizer size = NL data size of the condition
            entries = [e for e in entries if os.path.isdir(e[1]) and e[3] in data_sizes]
            if not entries:
                continue

            print(f"\n{'='*60}")
            print(f"  {lg}  {size}mb model directory")
            print(f"{'='*60}")

            # Cache for FLORES datasets keyed by tokenizer size ("10" or "100")
            flores_cache = {}

            for cond, cond_dir, hub_repo, tok_size in entries:

                ckpts = sorted(
                    [d for d in os.listdir(cond_dir) if d.startswith("checkpoint-")],
                    key=lambda x: int(x.split("-")[1]),
                )
                if step_multiple and ckpts:
                    last = ckpts[-1]
                    ckpts = [c for c in ckpts if int(c.split("-")[1]) % int(step_multiple) == 0]
                    if last not in ckpts:
                        ckpts.append(last)
                if not ckpts:
                    continue

                print(f"\n  ── {cond}")
                print(f"     {hub_repo}  (flores tokenizer: {tok_size}mb)")

                # Load FLORES for this tokenizer size, cached across conditions
                if tok_size not in flores_cache:
                    flores_repo = f"fpadovani/flores-{lg}-tokenized-{tok_size}mb"
                    print(f"  Loading {flores_repo} ...")
                    flores_cache[tok_size] = datasets.load_dataset(flores_repo, split="train")
                    print(f"  {len(flores_cache[tok_size])} sentences")
                flores_ds = flores_cache[tok_size]

                for ckpt in ckpts:
                    out_file = os.path.join(cond_dir, ckpt, "flores_loss.json")
                    if os.path.exists(out_file):
                        print(f"    {ckpt}: already done — skipping")
                        continue

                    print(f"    {ckpt}: loading from Hub ...")
                    try:
                        model = AutoModelForCausalLM.from_pretrained(
                            hub_repo,
                            subfolder=ckpt,
                            torch_dtype=torch.bfloat16,
                            use_safetensors=True,
                        ).cuda().eval()
                    except Exception as e:
                        print(f"    {ckpt}: ERROR — {e}")
                        continue

                    losses = _compute_flores_loss(model, flores_ds)
                    mean   = statistics.mean(losses) if losses else float("nan")
                    print(f"    {ckpt}: flores_loss = {mean:.4f}  ({len(losses)} sentences)")

                    with open(out_file, "w") as f:
                        json.dump(losses, f)

                    del model
                    torch.cuda.empty_cache()

                # Delete cached model weights after all checkpoints of this condition
                _delete_hf_model_cache(hub_repo)


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    fire.Fire({"tokenize": tokenize, "evaluate": evaluate})
