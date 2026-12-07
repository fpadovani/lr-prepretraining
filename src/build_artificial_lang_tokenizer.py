"""
Train a word-level tokenizer on one artificial language file and push to Hub.

All 32 artificial language files share the exact same 1375-token vocabulary,
so training on a single file is sufficient.

Special tokens match the goldfish NL tokenizer convention:
  bos=[CLS]  eos=[SEP]  pad=<pad>  unk=<unk>

Usage:
    python build_artificial_lang_tokenizer.py \
        --txt_file artificial_languages/English_complBefore_0111010.txt \
        --hub_repo fpadovani/artificial-lang-tokenizer
"""

import argparse
import os

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from tokenizers.trainers import WordLevelTrainer
from transformers import PreTrainedTokenizerFast


# Match goldfish NL tokenizer convention so SFTTrainer behaves consistently
# across Stage 1 and Stage 2. The embedding remap at transition discards
# these IDs anyway, but keeping names consistent avoids surprises.
SPECIAL_TOKENS = ["<unk>", "<pad>", "[CLS]", "[SEP]"]


def main(
    txt_file: str = "artificial_languages/new_lexicon/English_complBefore_0111010.txt",
    output_dir: str = "artificial_lang_tokenizer_new_lexicon",
    hub_repo: str = None,
):
    # ── 1. Train word-level tokenizer ─────────────────────────────────────
    tokenizer = Tokenizer(WordLevel(unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()

    trainer = WordLevelTrainer(
        special_tokens=SPECIAL_TOKENS,
        min_frequency=1,
    )
    tokenizer.train(files=[txt_file], trainer=trainer)

    vocab_size = tokenizer.get_vocab_size()
    print(f"Trained tokenizer — vocab size: {vocab_size}")

    # Add post-processor so that tokenizer(text) automatically prepends [CLS]
    # and appends [SEP], matching the goldfish NL tokenizer behaviour.
    cls_id = tokenizer.token_to_id("[CLS]")
    sep_id = tokenizer.token_to_id("[SEP]")
    tokenizer.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", cls_id), ("[SEP]", sep_id)],
    )

    # ── 2. Wrap as PreTrainedTokenizerFast (HuggingFace-compatible) ───────
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="<unk>",
        pad_token="<pad>",
        bos_token="[CLS]",
        eos_token="[SEP]",
    )

    # ── 3. Sanity check ────────────────────────────────────────────────────
    test_sent = " ".join(open(txt_file).readline().strip().split()[:6])
    ids = fast_tok.encode(test_sent)
    decoded = fast_tok.decode(ids)
    print(f"Test encode:  {test_sent!r}")
    print(f"  → token ids : {ids}")
    print(f"  → decoded   : {decoded!r}")

    unk_id = fast_tok.unk_token_id
    if unk_id in ids:
        print("WARNING: <unk> present — check tokenizer training")
    else:
        print("  OK — no <unk> tokens")

    print(f"\nSpecial tokens:")
    print(f"  bos=[CLS] id={fast_tok.bos_token_id}")
    print(f"  eos=[SEP] id={fast_tok.eos_token_id}")
    print(f"  pad=<pad> id={fast_tok.pad_token_id}")
    print(f"  unk=<unk> id={fast_tok.unk_token_id}")

    # ── 4. Save locally ────────────────────────────────────────────────────
    os.makedirs(output_dir, exist_ok=True)
    fast_tok.save_pretrained(output_dir)
    print(f"\nSaved to {output_dir}/")

    # ── 5. Push to Hub (optional) ──────────────────────────────────────────
    if hub_repo:
        fast_tok.push_to_hub(hub_repo)
        print(f"Pushed to Hub: {hub_repo}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--txt_file", default="artificial_languages/new_lexicon/English_complBefore_0111010.txt")
    parser.add_argument("--output_dir", default="artificial_lang_tokenizer_new_lexicon")
    parser.add_argument("--hub_repo", default=None)
    args = parser.parse_args()
    main(**vars(args))
