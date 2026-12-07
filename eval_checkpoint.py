from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)
import datasets

import torch
import numpy as np
from minicons.scorer import IncrementalLMScorer
from sklearn.metrics import matthews_corrcoef, f1_score
import os
import json
import fire
import glob

from pruning.modeling_ppt_neox import PPTNeoXForCausalLM
from src.utils import load_avg_activations


def compute_stats(
    model_dir,
    compute_loss=True,
    compute_weight_norm=True,
    sample_size=None,
    bsz=1,
    load_pruned_model=False,
    log_alpha_path=None,
    avg_activation_path=None,
    dataset=None,
    dataset_name=None,
    tokenizer_name=None,
    output_dir=None,
    revision=None,
    subfolder=None,
):
    if log_alpha_path is not None:
        log_alpha_name = log_alpha_path.split("/")[-1].split(".")[0]
    else:
        log_alpha_name = None

    out = output_dir or model_dir
    os.makedirs(out, exist_ok=True)

    weight_norm_output_path = os.path.join(
        out, f"weight_norm_{load_pruned_model}_{log_alpha_name}.json"
    )
    if os.path.exists(weight_norm_output_path):
        print(f"{weight_norm_output_path} already exists.")
        compute_weight_norm = False

    output_bool_vals = {
        "loss": compute_loss,
        "weight_norms": compute_weight_norm,
    }
    if not compute_loss and not compute_weight_norm:
        print("Not computing loss or weight norm. Returning...")
        return
    else:
        print(f"Computing {', '.join([k for k, v in output_bool_vals.items() if v])}.")

    if load_pruned_model:
        model = PPTNeoXForCausalLM.from_pretrained(model_dir).cuda().eval()
        log_alpha_heads = torch.tensor(
            np.load(log_alpha_path), dtype=torch.float32
        ).cuda()
        model.gpt_neox.set_log_alpha_params(log_alpha_heads)

        if avg_activation_path is None:
            avg_activation_path = os.path.join(model_dir, "avg_activations.pkl")
        load_avg_activations(model, avg_activation_path, "cuda")
    else:
        model = AutoModelForCausalLM.from_pretrained(model_dir, revision=revision, subfolder=subfolder or "", use_safetensors=True, torch_dtype=torch.bfloat16).cuda().eval()

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name or model_dir, revision=revision, subfolder=subfolder or "" if not tokenizer_name else "")

    def tokenize_examples(examples):
        return tokenizer(
            examples["text"],
            padding="max_length",
            truncation=True,
            max_length=512,
        )

    def pad_to_max_length(examples, max_len=512):
        """Pad pre-tokenized variable-length sequences to a fixed length."""
        pad_id = tokenizer.pad_token_id or 0
        result = {"input_ids": [], "attention_mask": []}
        for ids, mask in zip(examples["input_ids"], examples["attention_mask"]):
            pad_len = max_len - len(ids)
            if pad_len > 0:
                result["input_ids"].append(list(ids) + [pad_id] * pad_len)
                result["attention_mask"].append(list(mask) + [0] * pad_len)
            else:
                result["input_ids"].append(list(ids)[:max_len])
                result["attention_mask"].append(list(mask)[:max_len])
        return result

    def get_lengths_and_labels(examples):
        input_ids = examples["input_ids"]
        attention_mask = examples["attention_mask"]

        labels = []
        lengths = []

        for i in range(len(input_ids)):
            current_input_ids = input_ids[i]
            current_attention_mask = attention_mask[i]

            current_labels = [
                -100 if token == tokenizer.pad_token_id else token
                for token in current_input_ids
            ]
            labels.append(current_labels)

            length = sum(current_attention_mask) - 1
            lengths.append(length)

        examples["labels"] = labels
        examples["lengths"] = lengths
        return examples

    if dataset_name == "verbatim" or "input_ids" in dataset.column_names:
        collated = dataset.map(pad_to_max_length, batched=True).map(get_lengths_and_labels, batched=True)
    else:
        collated = dataset.map(tokenize_examples, batched=True).map(
            get_lengths_and_labels, batched=True
        )

    model_kwargs = {
        "return_dict": True,
    }

    @torch.inference_mode()
    def compute_outputs(
        model, model_kwargs, input_ids, attention_mask, labels=None, lengths=None
    ):
        output_dict = {}
        if compute_loss:
            model_kwargs["labels"] = torch.tensor(labels).cuda()

        outputs = model(
            input_ids=torch.tensor(input_ids).cuda(),
            attention_mask=torch.tensor(attention_mask).cuda(),
            **model_kwargs,
        )

        if compute_weight_norm:
            param_weights = []
            for name, param in model.named_parameters():
                if compute_weight_norm and param.data is not None:
                    param_weights.append(param.data.cpu().detach().float().numpy().flatten())
            if compute_weight_norm:
                output_dict["weight_norms"] = [
                    (np.linalg.norm(np.concatenate(param_weights)) ** 2).item()
                ]

        if compute_loss:
            if isinstance(outputs, dict):
                output_dict["loss"] = [outputs["loss"].item()]
            else:
                output_dict["loss"] = [outputs.loss.item()]

        return output_dict

    cols = collated.column_names
    collated = collated.map(
        lambda ex: compute_outputs(
            model,
            model_kwargs,
            ex["input_ids"],
            ex["attention_mask"],
            ex["labels"],
            ex["lengths"],
        ),
        batched=True,
        batch_size=bsz,
        remove_columns=cols,
    )

    if compute_loss:
        loss = list(collated["loss"])
        with open(
            os.path.join(
                out,
                f"loss_{load_pruned_model}_{log_alpha_name}_{dataset_name}.json",
            ),
            "w",
        ) as f:
            f.write(json.dumps(loss) + "\n")

    if compute_weight_norm:
        param_weights = []
        for _, param in model.named_parameters():
            param_weights.append(param.data.cpu().detach().float().numpy().flatten())
        weight_norms = (np.linalg.norm(np.concatenate(param_weights)) ** 2).item()
        with open(weight_norm_output_path, "w") as f:
            f.write(json.dumps(weight_norms) + "\n")


# ------------------------------------------------------------------------------- #
# Language configuration registry.
# To add a new language: add one entry here — nothing else needs to change.
#
# benchmark_id    : HuggingFace dataset id for the BLiMP-style benchmark
# benchmark_col   : if set, group the flat dataset by this column to get
#                   per-phenomenon splits (used for WillHeld/blimp which has a
#                   'UID' column instead of separate configs)
# good_col        : column name for the grammatical sentence (default: sentence_good)
# bad_col         : column name for the ungrammatical sentence (default: sentence_bad)
# benchmark_out   : output filename for the results json
# val_dataset_id  : HuggingFace id of the raw-text validation set
# val_dataset_name: key used in compute_stats output filenames
# ------------------------------------------------------------------------------- #
LANG_CONFIG = {
    "english": {
        "benchmark_id":      "WillHeld/blimp",
        "benchmark_col":     "UID",
        "good_col":          "sentence_good",
        "bad_col":           "sentence_bad",
        "benchmark_out":     "blimp.json",
        "val_dataset_id":    "fpadovani/goldfish-eng-latn-10mb",
        "val_tokenized_id":  "fpadovani/goldfish-eng-latn-10mb-tokenized",
        "val_dataset_name":  "goldfish",
        "multiblimp_lang":   "eng",
        "posh_out":          "posh.json",
    },
    "english_100mb": {
        "benchmark_id":      "WillHeld/blimp",
        "benchmark_col":     "UID",
        "good_col":          "sentence_good",
        "bad_col":           "sentence_bad",
        "benchmark_out":     "blimp.json",
        "val_dataset_id":    "fpadovani/goldfish-eng-latn-100mb",
        "val_tokenized_id":  "fpadovani/goldfish-eng-latn-100mb-tokenized",
        "val_dataset_name":  "goldfish",
        "multiblimp_lang":   "eng",
        "posh_out":          "posh.json",
    },
    "turkish": {
        "benchmark_id":     "juletxara/turblimp",
        "benchmark_col":    None,
        "good_col":         "sentence_good",
        "bad_col":          "sentence_bad",
        "benchmark_out":    "turblimp.json",
        "val_dataset_id":   "fpadovani/goldfish-tur-latn-10mb",
        "val_tokenized_id": "fpadovani/goldfish-tur-latn-10mb-tokenized",
        "val_dataset_name": "goldfish_tur",
        "multiblimp_lang":  "tur",
    },
    "turkish_100mb": {
        "benchmark_id":     "juletxara/turblimp",
        "benchmark_col":    None,
        "good_col":         "sentence_good",
        "bad_col":          "sentence_bad",
        "benchmark_out":    "turblimp.json",
        "val_dataset_id":   "fpadovani/goldfish-tur-latn-100mb",
        "val_tokenized_id": "fpadovani/goldfish-tur-latn-100mb-tokenized",
        "val_dataset_name": "goldfish_tur",
        "multiblimp_lang":  "tur",
    },
    "dutch": {
        "benchmark_id":     "juletxara/blimp-nl",
        "benchmark_col":    None,
        "good_col":         "sentence_good",
        "bad_col":          "sentence_bad",
        "benchmark_out":    "blimpnl.json",
        "val_dataset_id":   "fpadovani/goldfish-nld-latn-10mb",
        "val_tokenized_id": "fpadovani/goldfish-nld-latn-10mb-tokenized",
        "val_dataset_name": "goldfish_nld",
        "multiblimp_lang":  "nld",
    },
    "dutch_100mb": {
        "benchmark_id":     "juletxara/blimp-nl",
        "benchmark_col":    None,
        "good_col":         "sentence_good",
        "bad_col":          "sentence_bad",
        "benchmark_out":    "blimpnl.json",
        "val_dataset_id":   "fpadovani/goldfish-nld-latn-100mb",
        "val_tokenized_id": "fpadovani/goldfish-nld-latn-100mb-tokenized",
        "val_dataset_name": "goldfish_nld",
        "multiblimp_lang":  "nld",
    },
    "chinese": {
        "benchmark_id":     "chinese-babylm-org/zhoblimp",
        "benchmark_col":    "phenomenon",
        "good_col":         "sentence_good",
        "bad_col":          "sentence_bad",
        "benchmark_out":    "zhoblimp.json",
        "val_dataset_id":   "fpadovani/goldfish-zho-hans-10mb",
        "val_tokenized_id": "fpadovani/goldfish-zho-hans-10mb-tokenized",
        "val_dataset_name": "goldfish_zho",
        "multiblimp_lang":  None,   # not in MultiBLiMP
    },
    "chinese_100mb": {
        "benchmark_id":     "chinese-babylm-org/zhoblimp",
        "benchmark_col":    "phenomenon",
        "good_col":         "sentence_good",
        "bad_col":          "sentence_bad",
        "benchmark_out":    "zhoblimp.json",
        "val_dataset_id":   "fpadovani/goldfish-zho-hans-100mb",
        "val_tokenized_id": "fpadovani/goldfish-zho-hans-100mb-tokenized",
        "val_dataset_name": "goldfish_zho",
        "multiblimp_lang":  None,   # not in MultiBLiMP
    },
    # ZhoBLiMP with the paper's proposed SLLN-LP debiasing (arXiv 2411.06096, a=0.5),
    # instead of raw summed log-probability — evaluated independently into its own
    # zhoblimp_slln.json per checkpoint, alongside (not replacing) zhoblimp.json.
    "chinese_slln": {
        "benchmark_id":     "chinese-babylm-org/zhoblimp",
        "benchmark_col":    "phenomenon",
        "good_col":         "sentence_good",
        "bad_col":          "sentence_bad",
        "benchmark_out":    "zhoblimp_slln.json",
        "ll_reduction":     "slln_lp",
        "slln_alpha":       0.5,
        "val_dataset_id":   "fpadovani/goldfish-zho-hans-10mb",
        "val_tokenized_id": "fpadovani/goldfish-zho-hans-10mb-tokenized",
        "val_dataset_name": "goldfish_zho",
        "multiblimp_lang":  None,   # not in MultiBLiMP
    },
    "chinese_slln_100mb": {
        "benchmark_id":     "chinese-babylm-org/zhoblimp",
        "benchmark_col":    "phenomenon",
        "good_col":         "sentence_good",
        "bad_col":          "sentence_bad",
        "benchmark_out":    "zhoblimp_slln.json",
        "ll_reduction":     "slln_lp",
        "slln_alpha":       0.5,
        "val_dataset_id":   "fpadovani/goldfish-zho-hans-100mb",
        "val_tokenized_id": "fpadovani/goldfish-zho-hans-100mb-tokenized",
        "val_dataset_name": "goldfish_zho",
        "multiblimp_lang":  None,   # not in MultiBLiMP
    },
    # Same ZhoBLiMP items as above, but grouped by the dataset's 'UID' column
    # instead of 'phenomenon' — UID is finer-grained (e.g. "BA_BEI_subj_drop"
    # vs. phenomenon "BA"), so results.json has one entry per UID rather than
    # per phenomenon. Reuses the same generic benchmark_col grouping path —
    # only the grouping column and output filename differ. Written to its own
    # zhoblimp_uid[_slln].json, alongside (not replacing) the phenomenon-grouped ones.
    "chinese_uid": {
        "benchmark_id":     "chinese-babylm-org/zhoblimp",
        "benchmark_col":    "UID",
        "good_col":         "sentence_good",
        "bad_col":          "sentence_bad",
        "benchmark_out":    "zhoblimp_uid.json",
        "val_dataset_id":   "fpadovani/goldfish-zho-hans-10mb",
        "val_tokenized_id": "fpadovani/goldfish-zho-hans-10mb-tokenized",
        "val_dataset_name": "goldfish_zho",
        "multiblimp_lang":  None,   # not in MultiBLiMP
    },
    "chinese_uid_100mb": {
        "benchmark_id":     "chinese-babylm-org/zhoblimp",
        "benchmark_col":    "UID",
        "good_col":         "sentence_good",
        "bad_col":          "sentence_bad",
        "benchmark_out":    "zhoblimp_uid.json",
        "val_dataset_id":   "fpadovani/goldfish-zho-hans-100mb",
        "val_tokenized_id": "fpadovani/goldfish-zho-hans-100mb-tokenized",
        "val_dataset_name": "goldfish_zho",
        "multiblimp_lang":  None,   # not in MultiBLiMP
    },
    "chinese_uid_slln": {
        "benchmark_id":     "chinese-babylm-org/zhoblimp",
        "benchmark_col":    "UID",
        "good_col":         "sentence_good",
        "bad_col":          "sentence_bad",
        "benchmark_out":    "zhoblimp_uid_slln.json",
        "ll_reduction":     "slln_lp",
        "slln_alpha":       0.5,
        "val_dataset_id":   "fpadovani/goldfish-zho-hans-10mb",
        "val_tokenized_id": "fpadovani/goldfish-zho-hans-10mb-tokenized",
        "val_dataset_name": "goldfish_zho",
        "multiblimp_lang":  None,   # not in MultiBLiMP
    },
    "chinese_uid_slln_100mb": {
        "benchmark_id":     "chinese-babylm-org/zhoblimp",
        "benchmark_col":    "UID",
        "good_col":         "sentence_good",
        "bad_col":          "sentence_bad",
        "benchmark_out":    "zhoblimp_uid_slln.json",
        "ll_reduction":     "slln_lp",
        "slln_alpha":       0.5,
        "val_dataset_id":   "fpadovani/goldfish-zho-hans-100mb",
        "val_tokenized_id": "fpadovani/goldfish-zho-hans-100mb-tokenized",
        "val_dataset_name": "goldfish_zho",
        "multiblimp_lang":  None,   # not in MultiBLiMP
    },
    "japanese": {
        "benchmark_id":     "polm-stability/jblimp",
        "benchmark_col":    "phenomenon",
        "good_col":         "good_sentence",
        "bad_col":          "bad_sentence",
        "benchmark_out":    "jblimp.json",
        "val_dataset_id":   "fpadovani/goldfish-jpn-jpan-10mb",
        "val_tokenized_id": "fpadovani/goldfish-jpn-jpan-10mb-tokenized",
        "val_dataset_name": "goldfish_jpn",
        "multiblimp_lang":  None,       # not in MultiBLiMP
    },
    "japanese_100mb": {
        "benchmark_id":     "polm-stability/jblimp",
        "benchmark_col":    "phenomenon",
        "good_col":         "good_sentence",
        "bad_col":          "bad_sentence",
        "benchmark_out":    "jblimp.json",
        "val_dataset_id":   "fpadovani/goldfish-jpn-jpan-100mb",
        "val_tokenized_id": "fpadovani/goldfish-jpn-jpan-100mb-tokenized",
        "val_dataset_name": "goldfish_jpn",
        "multiblimp_lang":  None,       # not in MultiBLiMP
    },
    "danish": {
        # DaLA uses a single-sentence format (text + label) rather than sentence pairs.
        # benchmark_eval routes to dala_eval when benchmark_format == "dala".
        "benchmark_format": "dala",
        "benchmark_out":    "dala.json",
        "val_dataset_id":   "fpadovani/goldfish-dan-latn-10mb",
        "val_tokenized_id": "fpadovani/goldfish-dan-latn-10mb-tokenized",
        "val_dataset_name": "goldfish_dan",
        "multiblimp_lang":  "dan",
    },
    "danish_100mb": {
        "benchmark_format": "dala",
        "benchmark_out":    "dala.json",
        "val_dataset_id":   "fpadovani/goldfish-dan-latn-100mb",
        "val_tokenized_id": "fpadovani/goldfish-dan-latn-100mb-tokenized",
        "val_dataset_name": "goldfish_dan",
        "multiblimp_lang":  "dan",
    },
    # DaLA as minimal pairs: each corrupted sentence of the full_train + val + test
    # splits of giannor/dala paired with its correct original (3828 pairs, one per
    # correct sentence), accuracy per corruption_type.
    "danish_minpairs": {
        "benchmark_format":     "blimp_jsonl_flat",
        "benchmark_local_path": "eval_files/dala_all_pairs.json",
        "benchmark_col":        "corruption_type",
        "good_col":             "sentence_good",
        "bad_col":              "sentence_bad",
        "benchmark_out":        "dala_minpairs.json",
        "val_dataset_id":   "fpadovani/goldfish-dan-latn-10mb",
        "val_tokenized_id": "fpadovani/goldfish-dan-latn-10mb-tokenized",
        "val_dataset_name": "goldfish_dan",
        "multiblimp_lang":  "dan",
    },
    "danish_minpairs_100mb": {
        "benchmark_format":     "blimp_jsonl_flat",
        "benchmark_local_path": "eval_files/dala_all_pairs.json",
        "benchmark_col":        "corruption_type",
        "good_col":             "sentence_good",
        "bad_col":              "sentence_bad",
        "benchmark_out":        "dala_minpairs.json",
        "val_dataset_id":   "fpadovani/goldfish-dan-latn-100mb",
        "val_tokenized_id": "fpadovani/goldfish-dan-latn-100mb-tokenized",
        "val_dataset_name": "goldfish_dan",
        "multiblimp_lang":  "dan",
    },
    "russian": {
        "benchmark_id":     "RussianNLP/rublimp",
        "benchmark_col":    None,
        "good_col":         "source_sentence",
        "bad_col":          "target_sentence",
        "benchmark_out":    "rublimp.json",
        "val_dataset_id":   "fpadovani/goldfish-rus-cyrl-10mb",
        "val_tokenized_id": "fpadovani/goldfish-rus-cyrl-10mb-tokenized",
        "val_dataset_name": "goldfish_rus",
        "multiblimp_lang":  "rus",
    },
    "russian_100mb": {
        "benchmark_id":     "RussianNLP/rublimp",
        "benchmark_col":    None,
        "good_col":         "source_sentence",
        "bad_col":          "target_sentence",
        "benchmark_out":    "rublimp.json",
        "val_dataset_id":   "fpadovani/goldfish-rus-cyrl-100mb",
        "val_tokenized_id": "fpadovani/goldfish-rus-cyrl-100mb-tokenized",
        "val_dataset_name": "goldfish_rus",
        "multiblimp_lang":  "rus",
    },
    "hindi": {
        # Local JSON files from Jain & Vaidya (2025) — 4 variants, 56 pairs each.
        # Each file is treated as one phenomenon; overall = mean of the 4.
        # Additionally loads paradigms from syntactic_generalization_multilingual/suites.
        "benchmark_format":     "hindi_json",
        "benchmark_local_path": "eval_files/dataset_hindi",
        "benchmark_files": {
            "different_verb":      "dv.json",
            "same_verb":           "sv.json",
            "no_case_ergative":    "no_er.json",
            "no_case_instrumental":"no_inst.json",
        },
        "syngen_extra":     "eval_files/syntactic_generalization_multilingual/suites",
        "syngen_prefix":    "hindi",
        "good_col":         "sentence_good",
        "bad_col":          "sentence_bad",
        "benchmark_out":    "hindi_blimp.json",
        "val_dataset_id":   "fpadovani/goldfish-hin-deva-10mb",
        "val_tokenized_id": "fpadovani/goldfish-hin-deva-10mb-tokenized",
        "val_dataset_name": "goldfish_hin",
        "multiblimp_lang":  "hin",
    },
    "hindi_100mb": {
        "benchmark_format":     "hindi_json",
        "benchmark_local_path": "eval_files/dataset_hindi",
        "benchmark_files": {
            "different_verb":      "dv.json",
            "same_verb":           "sv.json",
            "no_case_ergative":    "no_er.json",
            "no_case_instrumental":"no_inst.json",
        },
        "syngen_extra":     "eval_files/syntactic_generalization_multilingual/suites",
        "syngen_prefix":    "hindi",
        "good_col":         "sentence_good",
        "bad_col":          "sentence_bad",
        "benchmark_out":    "hindi_blimp.json",
        "val_dataset_id":   "fpadovani/goldfish-hin-deva-100mb",
        "val_tokenized_id": "fpadovani/goldfish-hin-deva-100mb-tokenized",
        "val_dataset_name": "goldfish_hin",
        "multiblimp_lang":  "hin",
    },
    # Same as "hindi"/"hindi_100mb" but drops the 4 Jain & Vaidya (2025) local-file
    # phenomena (different_verb, same_verb, no_case_ergative, no_case_instrumental)
    # entirely — benchmark_files is empty, so only the 6 syngen-suite phenomena
    # are evaluated and "overall" is their pooled mean natively, with no offline
    # patching needed for any FUTURE (re-)run under this config.
    "hindi_excl4": {
        "benchmark_format":     "hindi_json",
        "benchmark_local_path": "eval_files/dataset_hindi",
        "benchmark_files": {},
        "syngen_extra":     "eval_files/syntactic_generalization_multilingual/suites",
        "syngen_prefix":    "hindi",
        "good_col":         "sentence_good",
        "bad_col":          "sentence_bad",
        "benchmark_out":    "hindi_blimp_excl4.json",
        "val_dataset_id":   "fpadovani/goldfish-hin-deva-10mb",
        "val_tokenized_id": "fpadovani/goldfish-hin-deva-10mb-tokenized",
        "val_dataset_name": "goldfish_hin",
        "multiblimp_lang":  "hin",
    },
    "hindi_excl4_100mb": {
        "benchmark_format":     "hindi_json",
        "benchmark_local_path": "eval_files/dataset_hindi",
        "benchmark_files": {},
        "syngen_extra":     "eval_files/syntactic_generalization_multilingual/suites",
        "syngen_prefix":    "hindi",
        "good_col":         "sentence_good",
        "bad_col":          "sentence_bad",
        "benchmark_out":    "hindi_blimp_excl4.json",
        "val_dataset_id":   "fpadovani/goldfish-hin-deva-100mb",
        "val_tokenized_id": "fpadovani/goldfish-hin-deva-100mb-tokenized",
        "val_dataset_name": "goldfish_hin",
        "multiblimp_lang":  "hin",
    },
    "hebrew": {
        # HeCLiMP: 4 plain-text files under htberman/ and wikipedia/.
        # Each file has alternating lines: odd (1-indexed) = grammatical,
        # even = ungrammatical. Phenomenon name = source/paradigm subfolder.
        "benchmark_format":     "heclim_txt",
        "benchmark_local_path": "eval_files/hebrew_HeCLIMP",
        "good_col":             "sentence_good",
        "bad_col":              "sentence_bad",
        "benchmark_out":        "heclim.json",
        "val_dataset_id":       "fpadovani/goldfish-heb-hebr-10mb",
        "val_tokenized_id":  "fpadovani/goldfish-heb-hebr-10mb-tokenized",
        "val_dataset_name":     "goldfish_heb",
        "multiblimp_lang":      "heb",
    },
    "hebrew_100mb": {
        "benchmark_format":     "heclim_txt",
        "benchmark_local_path": "eval_files/hebrew_HeCLIMP",
        "good_col":             "sentence_good",
        "bad_col":              "sentence_bad",
        "benchmark_out":        "heclim.json",
        "val_dataset_id":       "fpadovani/goldfish-heb-hebr-100mb",
        "val_tokenized_id":  "fpadovani/goldfish-heb-hebr-100mb-tokenized",
        "val_dataset_name":     "goldfish_heb",
        "multiblimp_lang":      "heb",
    },
    "icelandic": {
        # Icelandic minimal pairs v1 (eval_files/v1.jsonl, 885 pairs in 12 categories),
        # one local JSONL file grouped by the "category" column. Replaces the old
        # ice_minimal_pairs.jsonl (68 pairs) and its ice_blimp.json results.
        "benchmark_format":     "blimp_jsonl_flat",
        "benchmark_local_path": "eval_files/v1.jsonl",
        "benchmark_col":        "category",
        "good_col":             "good_item",
        "bad_col":              "bad_item",
        "benchmark_out":        "ice_blimp_v1.json",
        "val_dataset_id":       "fpadovani/goldfish-isl-latn-10mb",
        "val_tokenized_id":  "fpadovani/goldfish-isl-latn-10mb-tokenized",
        "val_dataset_name":     "goldfish_isl",
        "multiblimp_lang":      "isl",
    },
    "icelandic_100mb": {
        "benchmark_format":     "blimp_jsonl_flat",
        "benchmark_local_path": "eval_files/v1.jsonl",
        "benchmark_col":        "category",
        "good_col":             "good_item",
        "bad_col":              "bad_item",
        "benchmark_out":        "ice_blimp_v1.json",
        "val_dataset_id":       "fpadovani/goldfish-isl-latn-100mb",
        "val_tokenized_id":  "fpadovani/goldfish-isl-latn-100mb-tokenized",
        "val_dataset_name":     "goldfish_isl",
        "multiblimp_lang":      "isl",
    },
    # Same as "icelandic" / "icelandic_100mb" (kept so older commands still work).
    "icelandic_v1": {
        "benchmark_format":     "blimp_jsonl_flat",
        "benchmark_local_path": "eval_files/v1.jsonl",
        "benchmark_col":        "category",
        "good_col":             "good_item",
        "bad_col":              "bad_item",
        "benchmark_out":        "ice_blimp_v1.json",
        "val_dataset_id":       "fpadovani/goldfish-isl-latn-10mb",
        "val_tokenized_id":  "fpadovani/goldfish-isl-latn-10mb-tokenized",
        "val_dataset_name":     "goldfish_isl",
        "multiblimp_lang":      "isl",
    },
    "icelandic_v1_100mb": {
        "benchmark_format":     "blimp_jsonl_flat",
        "benchmark_local_path": "eval_files/v1.jsonl",
        "benchmark_col":        "category",
        "good_col":             "good_item",
        "bad_col":              "bad_item",
        "benchmark_out":        "ice_blimp_v1.json",
        "val_dataset_id":       "fpadovani/goldfish-isl-latn-100mb",
        "val_tokenized_id":  "fpadovani/goldfish-isl-latn-100mb-tokenized",
        "val_dataset_name":     "goldfish_isl",
        "multiblimp_lang":      "isl",
    },
    "indonesian": {
        "benchmark_id":     "juletxara/lindsea-blimp",
        "benchmark_col":    None,
        "good_col":         "sentence_good",
        "bad_col":          "sentence_bad",
        "benchmark_out":    "lindsea.json",
        "val_dataset_id":   "fpadovani/goldfish-ind-latn-10mb",
        "val_tokenized_id": "fpadovani/goldfish-ind-latn-10mb-tokenized",
        "val_dataset_name": "goldfish_ind",
        "multiblimp_lang":  None,       # not in MultiBLiMP
    },
    "indonesian_100mb": {
        "benchmark_id":     "juletxara/lindsea-blimp",
        "benchmark_col":    None,
        "good_col":         "sentence_good",
        "bad_col":          "sentence_bad",
        "benchmark_out":    "lindsea.json",
        "val_dataset_id":   "fpadovani/goldfish-ind-latn-100mb",
        "val_tokenized_id": "fpadovani/goldfish-ind-latn-100mb-tokenized",
        "val_dataset_name": "goldfish_ind",
        "multiblimp_lang":  None,       # not in MultiBLiMP
    },
    "urdu": {
        # UrBLiMP — 19 local JSONL files, one per phenomenon.
        # benchmark_eval auto-loads all *.jsonl from the folder.
        "benchmark_format":     "blimp_jsonl",
        "benchmark_local_path": "eval_files/UrBLiMP",
        "good_col":             "sentence_good",
        "bad_col":              "sentence_bad",
        "benchmark_out":        "urblimp.json",
        "val_dataset_id":       "fpadovani/goldfish-urd-arab-10mb",
        "val_tokenized_id":  "fpadovani/goldfish-urd-arab-10mb-tokenized",
        "val_dataset_name":     "goldfish_urd",
        "multiblimp_lang":      "urd",
    },
    "urdu_100mb": {
        "benchmark_format":     "blimp_jsonl",
        "benchmark_local_path": "eval_files/UrBLiMP",
        "good_col":             "sentence_good",
        "bad_col":              "sentence_bad",
        "benchmark_out":        "urblimp.json",
        "val_dataset_id":       "fpadovani/goldfish-urd-arab-100mb",
        "val_tokenized_id":  "fpadovani/goldfish-urd-arab-100mb-tokenized",
        "val_dataset_name":     "goldfish_urd",
        "multiblimp_lang":      "urd",
    },
    "basque": {
        # Syntactic generalization suite (Ravfogel et al.) — local JSON files,
        # one per paradigm, in the [[prefix_pair], [suffix_pair]] format.
        "benchmark_format":     "syngen_json",
        "benchmark_local_path": "eval_files/syntactic_generalization_multilingual/suites",
        "benchmark_prefix":     "basque",
        "good_col":             "sentence_good",
        "bad_col":              "sentence_bad",
        "benchmark_out":        "basque_syngen.json",
        "val_dataset_id":       "fpadovani/goldfish-eus-latn-10mb",
        "val_tokenized_id":  "fpadovani/goldfish-eus-latn-10mb-tokenized",
        "val_dataset_name":     "goldfish_eus",
        "multiblimp_lang":      "eus",
    },
    "basque_100mb": {
        "benchmark_format":     "syngen_json",
        "benchmark_local_path": "eval_files/syntactic_generalization_multilingual/suites",
        "benchmark_prefix":     "basque",
        "good_col":             "sentence_good",
        "bad_col":              "sentence_bad",
        "benchmark_out":        "basque_syngen.json",
        "val_dataset_id":       "fpadovani/goldfish-eus-latn-100mb",
        "val_tokenized_id":  "fpadovani/goldfish-eus-latn-100mb-tokenized",
        "val_dataset_name":     "goldfish_eus",
        "multiblimp_lang":      "eus",
    },
    "swahili": {
        # Syntactic generalization suite (Ravfogel et al.) — local JSON files,
        # one per paradigm, in the [[prefix_pair], [suffix_pair]] format.
        "benchmark_format":     "syngen_json",
        "benchmark_local_path": "eval_files/syntactic_generalization_multilingual/suites",
        "benchmark_prefix":     "swahili",
        "good_col":             "sentence_good",
        "bad_col":              "sentence_bad",
        "benchmark_out":        "swahili_syngen.json",
        "val_dataset_id":       "fpadovani/goldfish-swa-latn-10mb",
        "val_tokenized_id":  "fpadovani/goldfish-swa-latn-10mb-tokenized",
        "val_dataset_name":     "goldfish_swa",
        "multiblimp_lang":      None,   # not in MultiBLiMP
    },
    "swahili_100mb": {
        "benchmark_format":     "syngen_json",
        "benchmark_local_path": "eval_files/syntactic_generalization_multilingual/suites",
        "benchmark_prefix":     "swahili",
        "good_col":             "sentence_good",
        "bad_col":              "sentence_bad",
        "benchmark_out":        "swahili_syngen.json",
        "val_dataset_id":       "fpadovani/goldfish-swa-latn-100mb",
        "val_tokenized_id":  "fpadovani/goldfish-swa-latn-100mb-tokenized",
        "val_dataset_name":     "goldfish_swa",
        "multiblimp_lang":      None,   # not in MultiBLiMP
    },
    "italian": {
        # BLIMP-IT is a local Excel file (not on HuggingFace).
        "benchmark_format":     "blimp_xlsx",
        "benchmark_local_path": "eval_files/Blimp_It_automatically_expanded.xlsx",
        "benchmark_sheet":      "Items per phenomenon and bigram",
        "benchmark_col":        "Micro-phenomenon",
        "good_col":             "Good Generated Sentence",
        "bad_col":              "Bad Generated Sentence",
        "benchmark_out":        "blimp_it.json",
        "val_dataset_id":       "fpadovani/goldfish-ita-latn-10mb",
        "val_tokenized_id":  "fpadovani/goldfish-ita-latn-10mb-tokenized",
        "val_dataset_name":     "goldfish_ita",
        "multiblimp_lang":      "ita",
    },
    "italian_100mb": {
        "benchmark_format":     "blimp_xlsx",
        "benchmark_local_path": "eval_files/Blimp_It_automatically_expanded.xlsx",
        "benchmark_sheet":      "Items per phenomenon and bigram",
        "benchmark_col":        "Micro-phenomenon",
        "good_col":             "Good Generated Sentence",
        "bad_col":              "Bad Generated Sentence",
        "benchmark_out":        "blimp_it.json",
        "val_dataset_id":       "fpadovani/goldfish-ita-latn-100mb",
        "val_tokenized_id":  "fpadovani/goldfish-ita-latn-100mb-tokenized",
        "val_dataset_name":     "goldfish_ita",
        "multiblimp_lang":      "ita",
    },
    "swedish": {
        # SweBLiMP: local semicolon-separated CSV with phenomenon;sentence_good;sentence_bad
        "benchmark_format":     "blimp_csv",
        "benchmark_local_path": "eval_files/swe_blimp_v1.csv",
        "benchmark_col":        "phenomenon",
        "benchmark_sep":        ";",
        "good_col":             "sentence_good",
        "bad_col":              "sentence_bad",
        "benchmark_out":        "scala_swe.json",
        "val_dataset_id":       "fpadovani/goldfish-swe-latn-10mb",
        "val_tokenized_id":  "fpadovani/goldfish-swe-latn-10mb-tokenized",
        "val_dataset_name":     "goldfish_swe",
        "multiblimp_lang":      "swe",
    },
    "swedish_100mb": {
        "benchmark_format":     "blimp_csv",
        "benchmark_local_path": "eval_files/swe_blimp_v1.csv",
        "benchmark_col":        "phenomenon",
        "benchmark_sep":        ";",
        "good_col":             "sentence_good",
        "bad_col":              "sentence_bad",
        "benchmark_out":        "scala_swe.json",
        "val_dataset_id":       "fpadovani/goldfish-swe-latn-100mb",
        "val_tokenized_id":  "fpadovani/goldfish-swe-latn-100mb-tokenized",
        "val_dataset_name":     "goldfish_swe",
        "multiblimp_lang":      "swe",
    },
    "tamil": {
        # Local directory of JSONL files (Tamil syntax minimal pairs); rows from every
        # file are merged and grouped by the "linguistic_phenomenon" column, which
        # equals the source filename stem (argument_structure, filler-gap_dependencies,
        # morphology, NPIs_and_negation) — i.e. one score per general phenomenon / file,
        # summing all that file's minimal pairs. Use "category" for the finer-grained
        # per-paradigm breakdown instead.
        "benchmark_format":     "blimp_jsonl_flat",
        "benchmark_local_path": "eval_files/ta/syntax",
        "benchmark_col":        "linguistic_phenomenon",
        "good_col":             "correct",
        "bad_col":              "wrong",
        "benchmark_out":        "tamil_blimp.json",
        "val_dataset_id":       "fpadovani/goldfish-tam-taml-10mb",
        "val_tokenized_id":  "fpadovani/goldfish-tam-taml-10mb-tokenized",
        "val_dataset_name":     "goldfish_tam",
        "multiblimp_lang":      "tam",
    },
    "tamil_100mb": {
        "benchmark_format":     "blimp_jsonl_flat",
        "benchmark_local_path": "eval_files/ta/syntax",
        "benchmark_col":        "linguistic_phenomenon",
        "good_col":             "correct",
        "bad_col":              "wrong",
        "benchmark_out":        "tamil_blimp.json",
        "val_dataset_id":       "fpadovani/goldfish-tam-taml-100mb",
        "val_tokenized_id":  "fpadovani/goldfish-tam-taml-100mb-tokenized",
        "val_dataset_name":     "goldfish_tam",
        "multiblimp_lang":      "tam",
    },
    "arabic": {
        # Local CSV (good-score, good, bad-score, bad, linguistics_term). ~625/2125 rows
        # are blank placeholder rows (empty good/bad/linguistics_term) — benchmark_require_pair
        # drops those; the rest are grouped by linguistics_term (whitespace-stripped).
        "benchmark_format":        "blimp_csv",
        "benchmark_local_path":    "eval_files/Arabic_eval_data.csv",
        "benchmark_col":           "linguistics_term",
        "benchmark_require_pair":  True,
        "good_col":                "good",
        "bad_col":                 "bad",
        "benchmark_out":           "arabic_blimp.json",
        "val_dataset_id":          "fpadovani/goldfish-arb-arab-10mb",
        "val_tokenized_id":     "fpadovani/goldfish-arb-arab-10mb-tokenized",
        "val_dataset_name":        "goldfish_arb",
        "multiblimp_lang":         "arb",
    },
    "arabic_100mb": {
        "benchmark_format":        "blimp_csv",
        "benchmark_local_path":    "eval_files/Arabic_eval_data.csv",
        "benchmark_col":           "linguistics_term",
        "benchmark_require_pair":  True,
        "good_col":                "good",
        "bad_col":                 "bad",
        "benchmark_out":           "arabic_blimp.json",
        "val_dataset_id":          "fpadovani/goldfish-arb-arab-100mb",
        "val_tokenized_id":     "fpadovani/goldfish-arb-arab-100mb-tokenized",
        "val_dataset_name":        "goldfish_arb",
        "multiblimp_lang":         "arb",
    },
    "norwegian": {
        # HF dataset ltg/nocola (learner-corpus grammaticality pairs), single "test"
        # split, grouped by the "error" column. Full 99,116 pairs used (no subsampling).
        "benchmark_format":  "hf_pair_dataset",
        "benchmark_id":      "ltg/nocola",
        "benchmark_split":   "test",
        "benchmark_col":     "error",
        "good_col":          "correct_text",
        "bad_col":           "incorrect_text",
        "benchmark_out":     "norwegian_blimp.json",
        "val_dataset_id":    "fpadovani/goldfish-nor-latn-10mb",
        "val_tokenized_id":  "fpadovani/goldfish-nor-latn-10mb-tokenized",
        "val_dataset_name":  "goldfish_nor",
        "multiblimp_lang":   None,   # not in MultiBLiMP
    },
    "norwegian_100mb": {
        "benchmark_format":  "hf_pair_dataset",
        "benchmark_id":      "ltg/nocola",
        "benchmark_split":   "test",
        "benchmark_col":     "error",
        "good_col":          "correct_text",
        "bad_col":           "incorrect_text",
        "benchmark_out":     "norwegian_blimp.json",
        "val_dataset_id":    "fpadovani/goldfish-nor-latn-100mb",
        "val_tokenized_id":  "fpadovani/goldfish-nor-latn-100mb-tokenized",
        "val_dataset_name":  "goldfish_nor",
        "multiblimp_lang":   None,   # not in MultiBLiMP
    },
    # Capped variant: every paradigm above 2000 pairs is truncated to its first 2000
    # (dataset order, not random) — derivation (547) and miscellaneous (67) are already
    # under 2000 so are left whole. 18,614 pairs total instead of 99,116. Evaluated
    # independently into norwegian_blimp_capped.json, alongside (not replacing)
    # norwegian_blimp.json.
    "norwegian_capped": {
        "benchmark_format":  "hf_pair_dataset",
        "benchmark_id":      "ltg/nocola",
        "benchmark_split":   "test",
        "benchmark_col":     "error",
        "benchmark_max_per_category": 2000,
        "good_col":          "correct_text",
        "bad_col":           "incorrect_text",
        "benchmark_out":     "norwegian_blimp_capped.json",
        "val_dataset_id":    "fpadovani/goldfish-nor-latn-10mb",
        "val_tokenized_id":  "fpadovani/goldfish-nor-latn-10mb-tokenized",
        "val_dataset_name":  "goldfish_nor",
        "multiblimp_lang":   None,   # not in MultiBLiMP
    },
    "norwegian_capped_100mb": {
        "benchmark_format":  "hf_pair_dataset",
        "benchmark_id":      "ltg/nocola",
        "benchmark_split":   "test",
        "benchmark_col":     "error",
        "benchmark_max_per_category": 2000,
        "good_col":          "correct_text",
        "bad_col":           "incorrect_text",
        "benchmark_out":     "norwegian_blimp_capped.json",
        "val_dataset_id":    "fpadovani/goldfish-nor-latn-100mb",
        "val_tokenized_id":  "fpadovani/goldfish-nor-latn-100mb-tokenized",
        "val_dataset_name":  "goldfish_nor",
        "multiblimp_lang":   None,   # not in MultiBLiMP
    },
}


def dala_eval(model_dir, output_dir, bsz=128, revision=None, subfolder=None):
    """Evaluate on DaLA (Danish) with MCC + macro-F1 (mirrors the paper's metric).

    Computes per-token mean cross-entropy loss for every sentence in the test
    split (1024 correct, 1024 incorrect — perfectly balanced).  Uses the
    global median loss as the decision threshold: sentences below the median
    are predicted 'correct', above are predicted 'incorrect'.  Reports MCC
    and macro-F1 overall and per corruption type using the same threshold.

    'overall' key in the JSON holds the MCC so that eval_all_checkpoints can
    track it as the benchmark accuracy (best-checkpoint selection still works).
    """
    load_kwargs = dict(revision=revision, subfolder=subfolder or "")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, **load_kwargs)
    model = AutoModelForCausalLM.from_pretrained(model_dir, use_safetensors=True, **load_kwargs).cuda().eval()

    ds = datasets.load_dataset("giannor/dala", split="test")

    lm = IncrementalLMScorer(model, device="cuda", tokenizer=tokenizer)
    all_texts = list(ds["text"])
    losses = []
    for i in range(0, len(all_texts), bsz):
        scores = lm.sequence_score(all_texts[i:i+bsz], reduction=lambda x: x.mean(0).item())
        losses.extend(-s for s in scores)

    df = ds.add_column("sent_loss", losses).to_pandas()

    def _mcc(y_true, y_pred):
        tp = int(((y_true == 1) & (y_pred == 1)).sum())
        tn = int(((y_true == 0) & (y_pred == 0)).sum())
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        fn = int(((y_true == 1) & (y_pred == 0)).sum())
        denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        return float((tp * tn - fp * fn) / denom) if denom else 0.0

    def _macro_f1(y_true, y_pred):
        f1s = []
        for c in [0, 1]:
            tp = int(((y_true == c) & (y_pred == c)).sum())
            fp = int(((y_true != c) & (y_pred == c)).sum())
            fn = int(((y_true == c) & (y_pred != c)).sum())
            denom = 2 * tp + fp + fn
            f1s.append(2 * tp / denom if denom else 0.0)
        return float(np.mean(f1s))

    # Median loss over all 2048 sentences is the decision threshold.
    # Because the test split is exactly balanced (1024 vs 1024) this is
    # equivalent to ranking by probability and predicting the top half as
    # 'correct' — no arbitrary cutoff needed.
    threshold  = float(df["sent_loss"].median())
    y_true_all = (df["label"] == "correct").astype(int).values
    y_pred_all = (df["sent_loss"] < threshold).astype(int).values  # lower loss = more probable = correct

    overall_mcc = _mcc(y_true_all, y_pred_all)
    overall_f1  = _macro_f1(y_true_all, y_pred_all)
    results     = {"overall": overall_mcc, "overall_f1": overall_f1}

    corruption_types = sorted(df[df["label"] == "incorrect"]["corruption_type"].unique())
    for ct in corruption_types:
        mask   = (df["label"] == "correct") | (df["corruption_type"] == ct)
        sub    = df[mask]
        y_t    = sub["label"].eq("correct").astype(int).values
        y_p    = (sub["sent_loss"] < threshold).astype(int).values
        ct_mcc = _mcc(y_t, y_p)
        results[ct] = ct_mcc
        print(f"  {ct}: MCC={ct_mcc:.4f}  ({int((df['corruption_type'] == ct).sum())} sentences)")

    print(f"\nOverall DaLA  MCC={overall_mcc:.4f}  macro-F1={overall_f1:.4f}")

    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "dala.json"), "w") as f:
        json.dump(results, f, indent=2)

    return results


def multiblimp_eval(model_dir, lang, bsz=128, output_dir=None, revision=None, subfolder=None):
    """Evaluate a model on MultiBLiMP (jumelet/multiblimp) for the given language.

    Scores each (sen, wrong_sen) pair with the summed log-likelihood and computes
    accuracy = fraction where ll(good) > ll(bad), overall and per phenomenon.

    Results are saved to <output_dir>/multiblimp.json.
    Silently skips languages not covered by MultiBLiMP (multiblimp_lang is None).
    """
    cfg = LANG_CONFIG[lang]
    multiblimp_lang = cfg.get("multiblimp_lang")
    if not multiblimp_lang:
        print(f"  MultiBLiMP: no coverage for '{lang}' — skipping.")
        return None

    if output_dir is None:
        output_dir = model_dir
    os.makedirs(output_dir, exist_ok=True)

    out_file = os.path.join(output_dir, "multiblimp.json")
    if os.path.exists(out_file):
        print(f"  Already evaluated: {out_file} — skipping.")
        return json.load(open(out_file))

    load_kwargs = dict(revision=revision, subfolder=subfolder or "")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, **load_kwargs)
    model = AutoModelForCausalLM.from_pretrained(model_dir, use_safetensors=True, **load_kwargs).cuda().eval()

    print(f"  Loading jumelet/multiblimp [{multiblimp_lang}]...")
    ds = datasets.load_dataset("jumelet/multiblimp", multiblimp_lang, split="train")

    lm = IncrementalLMScorer(model, device="cuda", tokenizer=tokenizer)
    good_sentences = list(ds["sen"])
    bad_sentences  = list(ds["wrong_sen"])
    phenomena      = ds["phenomenon"]

    reduce_fn = lambda x: x.sum(0).item()
    correct_list = []
    for i in range(0, len(good_sentences), bsz):
        lg = lm.sequence_score(good_sentences[i:i+bsz], reduction=reduce_fn)
        lb = lm.sequence_score(bad_sentences[i:i+bsz],  reduction=reduce_fn)
        correct_list.extend(int(g > b) for g, b in zip(lg, lb))
    correct_arr = np.array(correct_list)

    # Per-phenomenon accuracy
    results = {}
    for ph in sorted(set(phenomena)):
        mask = np.array([p == ph for p in phenomena])
        results[ph] = float(np.mean(correct_arr[mask]))
        print(f"  {ph}: {results[ph]:.4f}  ({mask.sum()} pairs)")

    results["overall"] = float(np.mean(correct_arr))
    print(f"\n  MultiBLiMP [{multiblimp_lang}] overall: {results['overall']:.4f}")

    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Saved → {out_file}")

    return results


def posh_eval(model_dir, output_dir=None, bsz=128, revision=None, subfolder=None):
    """Evaluate on POSh-bench (English): 9 .txt files with alternating ungram/gram lines, lowercased."""
    if output_dir is None:
        output_dir = model_dir
    os.makedirs(output_dir, exist_ok=True)

    out_file = os.path.join(output_dir, "posh.json")
    if os.path.exists(out_file):
        print(f"  Already evaluated: {out_file} — skipping.")
        return json.load(open(out_file))

    load_kwargs = dict(revision=revision, subfolder=subfolder or "")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, **load_kwargs)
    model = AutoModelForCausalLM.from_pretrained(model_dir, use_safetensors=True, **load_kwargs).cuda().eval()

    lm = IncrementalLMScorer(model, device="cuda", tokenizer=tokenizer)
    reduce_fn = lambda x: x.sum(0).item()

    def eval_subset(ds):
        good_sents = list(ds["sentence_good"])
        bad_sents  = list(ds["sentence_bad"])
        correct = []
        for i in range(0, len(good_sents), bsz):
            lg = lm.sequence_score(good_sents[i:i+bsz], reduction=reduce_fn)
            lb = lm.sequence_score(bad_sents[i:i+bsz],  reduction=reduce_fn)
            correct.extend(int(g > b) for g, b in zip(lg, lb))
        return correct

    posh_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_files/posh")
    txt_files = sorted(f for f in os.listdir(posh_dir) if f.endswith(".txt"))

    results = {}
    all_correct = []

    for fname in txt_files:
        phenomenon = os.path.splitext(fname)[0]
        lines = [l.strip().lower() for l in open(os.path.join(posh_dir, fname)) if l.strip()]
        # even indices (0-based) = ungrammatical; odd = grammatical
        pairs = [
            {"sentence_good": lines[i + 1], "sentence_bad": lines[i]}
            for i in range(0, len(lines) - 1, 2)
        ]
        subset = datasets.Dataset.from_list(pairs)
        print(f"Evaluating {phenomenon} ({len(pairs)} pairs)...")
        correct = eval_subset(subset)
        accuracy = float(np.mean(correct))
        results[phenomenon] = accuracy
        all_correct.extend(correct)
        print(f"  {phenomenon}: {accuracy:.4f}")

    results["overall"] = float(np.mean(all_correct))
    print(f"\nPOSh overall: {results['overall']:.4f}")

    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Saved → {out_file}")

    return results



def _lang_with_reduction(lang, reduction):
    """Return a LANG_CONFIG key for `lang` scored with `reduction`.

    reduction=None (default) keeps the language's own config (summed log-prob
    unless the config says otherwise). Otherwise a derived config is registered
    with the same benchmark, ll_reduction set, and the output file suffixed:
        "mean"    -> blimp_it_mean.json, ...; for the syngen suites (Basque,
                     Swahili, Hindi) the mean of P(target | prefix), as in their
                     paper; otherwise the mean log-prob per token of the sentence
        "sum"     -> the summed log-prob, written to the usual file name
        "slln_lp" -> sum / length^0.5 (ZhoBLiMP), suffix "_slln"
    """
    if reduction is None or reduction == LANG_CONFIG[lang].get("ll_reduction", "sum"):
        return lang
    if reduction not in ("sum", "mean", "slln_lp"):
        raise ValueError(f"reduction must be 'sum', 'mean' or 'slln_lp', got {reduction!r}")
    if reduction == "sum":
        return lang
    base = LANG_CONFIG[lang]
    syngen = base.get("benchmark_format") == "syngen_json" or "syngen_extra" in base
    suffix = {"mean": "_mean", "slln_lp": "_slln"}[reduction]
    key = f"{lang}__{reduction}"
    LANG_CONFIG[key] = {
        **base,
        "ll_reduction":  "conditional_mean" if (reduction == "mean" and syngen) else reduction,
        "benchmark_out": base.get("benchmark_out", "benchmark.json").replace(".json", f"{suffix}.json"),
    }
    return key

def benchmark_eval(model_dir, lang, bsz=128, output_dir=None, revision=None, subfolder=None, save_items=False,
                   reduction=None):
    """Evaluate a model on the BLiMP-style benchmark for the given language.

    reduction: None (config default, usually the summed log-prob) or "mean" /
    "slln_lp" -- see _lang_with_reduction; the result file gets a matching suffix.
    """
    from datasets import get_dataset_config_names

    lang = _lang_with_reduction(lang, reduction)
    cfg = LANG_CONFIG[lang]
    if output_dir is None:
        output_dir = model_dir
    os.makedirs(output_dir, exist_ok=True)

    # Route DaLA (Danish) to its own evaluation function
    if cfg.get("benchmark_format") == "dala":
        return dala_eval(model_dir, output_dir, bsz=bsz, revision=revision, subfolder=subfolder)

    load_kwargs = dict(revision=revision, subfolder=subfolder or "")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, **load_kwargs)
    model = AutoModelForCausalLM.from_pretrained(model_dir, use_safetensors=True, **load_kwargs).cuda().eval()

    good_col = cfg["good_col"]
    bad_col  = cfg["bad_col"]

    ll_reduction = cfg.get("ll_reduction", "sum")
    if ll_reduction == "sum":
        reduce_fn = lambda x: x.sum(0).item()
    elif ll_reduction == "slln_lp":
        # Sub-Linear Length-Normalized Log-Probability (Liu et al. 2024, ZhoBLiMP paper,
        # https://arxiv.org/pdf/2411.06096): SLLN-LP(x; a) = LP(x) / |x|^a, with LP(x) the
        # raw summed log-probability and |x| the token count. a=0 reduces to raw LP, a=1
        # to mean LP; the paper reports a=0.5 as the best debiasing trade-off (Delta_acc=3.89).
        slln_alpha = cfg.get("slln_alpha", 0.5)
        reduce_fn = lambda x: (x.sum(0) / (x.shape[0] ** slln_alpha)).item()
    else:
        # "mean", and "conditional_mean" (mean over the TARGET tokens only, see below)
        reduce_fn = lambda x: x.mean(0).item()
    # "conditional_mean": for the syngen suites (Basque / Swahili / Hindi), score
    # P(target | prefix) averaged over the target tokens, as in the suites' paper
    # (arXiv 2411.07474, minicons conditional_score with its default mean
    # reduction). Pairs without prefix/target columns fall back to the plain
    # mean over the whole sentence.
    conditional = ll_reduction == "conditional_mean"
    lm = IncrementalLMScorer(model, device="cuda", tokenizer=tokenizer)

    def eval_subset(ds, paradigm):
        """Score a dataset of minimal pairs; returns a dict of parallel lists."""
        good_sentences = list(ds[good_col])
        bad_sentences  = list(ds[bad_col])
        ll_good_list, ll_bad_list, correct_list = [], [], []
        use_cond = conditional and "_prefix_good" in ds.column_names   # else: plain sentence mean
        if use_cond:
            pre_g, pre_b = list(ds["_prefix_good"]), list(ds["_prefix_bad"])
            tgt_g, tgt_b = list(ds["_target_good"]), list(ds["_target_bad"])
        for i in range(0, len(good_sentences), bsz):
            if use_cond:
                lg = lm.conditional_score(pre_g[i:i+bsz], tgt_g[i:i+bsz], reduction=reduce_fn)
                lb = lm.conditional_score(pre_b[i:i+bsz], tgt_b[i:i+bsz], reduction=reduce_fn)
            else:
                lg = lm.sequence_score(good_sentences[i:i+bsz], reduction=reduce_fn)
                lb = lm.sequence_score(bad_sentences[i:i+bsz],  reduction=reduce_fn)
            ll_good_list.extend(lg)
            ll_bad_list.extend(lb)
            correct_list.extend(int(g > b) for g, b in zip(lg, lb))
        n = len(good_sentences)
        return {
            "paradigm":      [paradigm] * n,
            "sentence_good": good_sentences,
            "sentence_bad":  bad_sentences,
            "ll_good":       ll_good_list,
            "ll_bad":        ll_bad_list,
            "correct":       correct_list,
        }

    def _collect(result):
        """Convert eval_subset result dict → list of row dicts for CSV writing."""
        keys = ["paradigm", "sentence_good", "sentence_bad", "ll_good", "ll_bad", "correct"]
        return [dict(zip(keys, row)) for row in zip(*[result[k] for k in keys])]

    results = {}
    all_correct = []
    all_items = []

    if cfg.get("benchmark_format") == "hindi_json":
        # Four local JSON files, one per experimental variant (phenomenon).
        import json as _json
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)), cfg["benchmark_local_path"])
        for phenomenon, filename in cfg["benchmark_files"].items():
            with open(os.path.join(base, filename)) as f:
                rows = _json.load(f)
            # Keep only the good/bad columns; drop any extra keys
            subset = datasets.Dataset.from_list([
                {good_col: r[good_col], bad_col: r[bad_col]} for r in rows
            ])
            print(f"Evaluating {phenomenon} ({len(subset)} examples)...")
            result = eval_subset(subset, phenomenon)
            accuracy = float(np.mean(result["correct"]))
            results[phenomenon] = accuracy
            all_correct.extend(result["correct"])
            all_items.extend(_collect(result))
            print(f"  {phenomenon}: {accuracy:.4f}")
        if "syngen_extra" in cfg:
            syngen_base = os.path.join(os.path.dirname(os.path.abspath(__file__)), cfg["syngen_extra"])
            prefix = cfg["syngen_prefix"]
            files = sorted(f for f in os.listdir(syngen_base) if f.startswith(prefix + "-") and f.endswith(".json"))
            for fname in files:
                phenomenon = os.path.splitext(fname)[0][len(prefix) + 1:]
                with open(os.path.join(syngen_base, fname)) as f:
                    items = _json.load(f)
                pairs = [
                    {good_col: p[0][0] + " " + p[1][0], bad_col: p[0][1] + " " + p[1][1],
                     "_prefix_good": p[0][0], "_prefix_bad": p[0][1],
                     "_target_good": p[1][0], "_target_bad": p[1][1]}
                    for p in items
                ]
                subset = datasets.Dataset.from_list(pairs)
                print(f"Evaluating {phenomenon} ({len(subset)} examples)...")
                result = eval_subset(subset, phenomenon)
                accuracy = float(np.mean(result["correct"]))
                results[phenomenon] = accuracy
                all_correct.extend(result["correct"])
                all_items.extend(_collect(result))
                print(f"  {phenomenon}: {accuracy:.4f}")
    elif cfg.get("benchmark_format") == "heclim_txt":
        # Walk the directory: each test.txt is one phenomenon.
        # Lines alternate: line[0]=good, line[1]=bad, line[2]=good, ...
        # Phenomenon name = "{source}/{paradigm}" (the two parent folder names).
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)), cfg["benchmark_local_path"])
        txt_files = sorted(
            os.path.join(root, "test.txt")
            for root, _, files in os.walk(base)
            if "test.txt" in files
        )
        for fpath in txt_files:
            # e.g. .../htberman/agreement_determiner_noun-.../test.txt
            parts = os.path.relpath(fpath, base).split(os.sep)
            phenomenon = "/".join(parts[:-1])   # "htberman/agreement_..."
            lines = [l.rstrip("\n") for l in open(fpath) if l.strip()]
            # HeCLiMP format: odd lines (1-indexed) = UNgrammatical, even = grammatical
            # i.e. line[0]=bad, line[1]=good in 0-indexed pairs
            pairs = [
                {good_col: lines[i + 1], bad_col: lines[i]}
                for i in range(0, len(lines) - 1, 2)
            ]
            subset = datasets.Dataset.from_list(pairs)
            print(f"Evaluating {phenomenon} ({len(subset)} pairs)...")
            result = eval_subset(subset, phenomenon)
            accuracy = float(np.mean(result["correct"]))
            results[phenomenon] = accuracy
            all_correct.extend(result["correct"])
            all_items.extend(_collect(result))
            print(f"  {phenomenon}: {accuracy:.4f}")
    elif cfg.get("benchmark_format") == "blimp_jsonl_flat":
        # Single local JSONL file (e.g. Icelandic), a directory of JSONL files whose
        # rows are merged (e.g. Tamil), or a .json list of rows (DaLA minimal pairs)
        # — either way grouped by a category column.
        import json as _json
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), cfg["benchmark_local_path"])
        if os.path.isdir(path):
            rows = []
            for fname in sorted(f for f in os.listdir(path) if f.endswith(".jsonl")):
                rows.extend(_json.loads(line) for line in open(os.path.join(path, fname)))
        elif path.endswith(".json"):
            with open(path) as f:
                rows = _json.load(f)
        else:
            rows = [_json.loads(line) for line in open(path)]
        col  = cfg["benchmark_col"]
        categories = sorted(set(r[col] for r in rows))
        for category in categories:
            subset = datasets.Dataset.from_list([
                {good_col: r[good_col], bad_col: r[bad_col]}
                for r in rows if r[col] == category
            ])
            print(f"Evaluating {category} ({len(subset)} examples)...")
            result = eval_subset(subset, category)
            accuracy = float(np.mean(result["correct"]))
            results[category] = accuracy
            all_correct.extend(result["correct"])
            all_items.extend(_collect(result))
            print(f"  {category}: {accuracy:.4f}")
    elif cfg.get("benchmark_format") == "blimp_jsonl":
        # Folder of JSONL files (e.g. UrBLiMP): each file = one phenomenon.
        # Phenomenon name is derived from the filename by stripping the prefix and
        # trailing punctuation (e.g. "UBLiMP - AspectAgreement.jsonl" → "AspectAgreement").
        import json as _json
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)), cfg["benchmark_local_path"])
        files = sorted(f for f in os.listdir(base) if f.endswith(".jsonl"))
        for fname in files:
            phenomenon = os.path.splitext(fname)[0].split(" - ", 1)[-1].strip().rstrip(")")
            rows = [_json.loads(line) for line in open(os.path.join(base, fname))]
            subset = datasets.Dataset.from_list([
                {good_col: r[good_col], bad_col: r[bad_col]} for r in rows
            ])
            print(f"Evaluating {phenomenon} ({len(subset)} examples)...")
            result = eval_subset(subset, phenomenon)
            accuracy = float(np.mean(result["correct"]))
            results[phenomenon] = accuracy
            all_correct.extend(result["correct"])
            all_items.extend(_collect(result))
            print(f"  {phenomenon}: {accuracy:.4f}")
    elif cfg.get("benchmark_format") == "syngen_json":
        # Folder of JSON files in [[prefix_pair], [suffix_pair]] format.
        # good = prefix_good + " " + suffix_good; bad = prefix_bad + " " + suffix_bad.
        # Files are filtered by benchmark_prefix; phenomenon = filename minus prefix.
        import json as _json
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)), cfg["benchmark_local_path"])
        prefix = cfg["benchmark_prefix"]
        files = sorted(f for f in os.listdir(base) if f.startswith(prefix + "-") and f.endswith(".json"))
        for fname in files:
            phenomenon = os.path.splitext(fname)[0][len(prefix) + 1:]
            with open(os.path.join(base, fname)) as f:
                items = _json.load(f)
            pairs = [
                {good_col: p[0][0] + " " + p[1][0], bad_col: p[0][1] + " " + p[1][1],
                 "_prefix_good": p[0][0], "_prefix_bad": p[0][1],
                 "_target_good": p[1][0], "_target_bad": p[1][1]}
                for p in items
            ]
            subset = datasets.Dataset.from_list(pairs)
            print(f"Evaluating {phenomenon} ({len(subset)} examples)...")
            result = eval_subset(subset, phenomenon)
            accuracy = float(np.mean(result["correct"]))
            results[phenomenon] = accuracy
            all_correct.extend(result["correct"])
            all_items.extend(_collect(result))
            print(f"  {phenomenon}: {accuracy:.4f}")
    elif cfg.get("benchmark_format") == "sling_local":
        # Local SLING data: top-level dirs are phenomena, JSONL files inside are paradigms.
        # Results are grouped by phenomenon (mean over paradigms within each phenomenon).
        import json as _json
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)), cfg["benchmark_local_path"])
        phenomenon_correct = {}
        for root, dirs, files in os.walk(base):
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            for fname in sorted(f for f in files if f.endswith(".jsonl")):
                phenomenon = os.path.relpath(root, base).split(os.sep)[0]
                paradigm = os.path.splitext(fname)[0]
                rows = [_json.loads(line) for line in open(os.path.join(root, fname))]
                subset = datasets.Dataset.from_list([
                    {good_col: r[good_col], bad_col: r[bad_col]} for r in rows
                ])
                print(f"Evaluating {phenomenon}/{paradigm} ({len(subset)} examples)...")
                result = eval_subset(subset, f"{phenomenon}/{paradigm}")
                accuracy = float(np.mean(result["correct"]))
                phenomenon_correct.setdefault(phenomenon, []).extend(result["correct"])
                all_correct.extend(result["correct"])
                all_items.extend(_collect(result))
                print(f"  {phenomenon}/{paradigm}: {accuracy:.4f}")
        for phenomenon, correct in sorted(phenomenon_correct.items()):
            results[phenomenon] = float(np.mean(correct))
    elif cfg.get("benchmark_format") == "blimp_csv":
        # Local semicolon- (or comma-) delimited CSV with phenomenon + good/bad columns.
        # benchmark_require_pair=True drops rows with an empty good/bad cell (e.g. Arabic,
        # which has blank placeholder rows). "utf-8-sig" strips a leading BOM if present.
        import csv
        sep = cfg.get("benchmark_sep", ",")
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), cfg["benchmark_local_path"])
        col = cfg["benchmark_col"]
        require_pair = cfg.get("benchmark_require_pair", False)
        rows_by_phenomenon = {}
        with open(path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f, delimiter=sep)
            for row in reader:
                if require_pair and not (row.get(good_col, "").strip() and row.get(bad_col, "").strip()):
                    continue
                phenomenon = row[col].strip() or "unknown"
                rows_by_phenomenon.setdefault(phenomenon, []).append(row)
        for phenomenon, rows in sorted(rows_by_phenomenon.items()):
            subset = datasets.Dataset.from_list([
                {good_col: r[good_col], bad_col: r[bad_col]} for r in rows
            ])
            print(f"Evaluating {phenomenon} ({len(subset)} examples)...")
            result = eval_subset(subset, phenomenon)
            accuracy = float(np.mean(result["correct"]))
            results[phenomenon] = accuracy
            all_correct.extend(result["correct"])
            all_items.extend(_collect(result))
            print(f"  {phenomenon}: {accuracy:.4f}")
    elif cfg.get("benchmark_format") == "hf_pair_dataset":
        # Plain HuggingFace dataset with good/bad text columns and a grouping column
        # (e.g. ltg/nocola for Norwegian) — no per-phenomenon subconfigs, single split.
        # benchmark_max_per_category caps each category at its first N rows (dataset
        # order, not a random sample) — categories with fewer rows are left untouched.
        ds = datasets.load_dataset(cfg["benchmark_id"], split=cfg.get("benchmark_split", "train"))
        col = cfg["benchmark_col"]
        max_per_category = cfg.get("benchmark_max_per_category")
        categories = sorted(set(ds[col]))
        for category in categories:
            subset = ds.filter(lambda r: r[col] == category)
            if max_per_category is not None and len(subset) > max_per_category:
                subset = subset.select(range(max_per_category))
            print(f"Evaluating {category} ({len(subset)} examples)...")
            result = eval_subset(subset, category)
            accuracy = float(np.mean(result["correct"]))
            results[category] = accuracy
            all_correct.extend(result["correct"])
            all_items.extend(_collect(result))
            print(f"  {category}: {accuracy:.4f}")
    elif cfg.get("benchmark_format") == "blimp_xlsx":
        # Local Excel file (e.g. BLIMP-IT). Reuses the same tokenize_pair / eval_subset
        # logic as the HuggingFace path — only the data source differs.
        import pandas as pd
        xlsx_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), cfg["benchmark_local_path"])
        df = pd.read_excel(xlsx_path, sheet_name=cfg["benchmark_sheet"])
        col = cfg["benchmark_col"]
        phenomena = sorted(df[col].dropna().unique())
        for phenomenon in phenomena:
            subset_df = df[df[col] == phenomenon][[good_col, bad_col]].dropna().reset_index(drop=True)
            subset = datasets.Dataset.from_pandas(subset_df)
            print(f"Evaluating {phenomenon} ({len(subset)} examples)...")
            result = eval_subset(subset, phenomenon)
            accuracy = float(np.mean(result["correct"]))
            results[phenomenon] = accuracy
            all_correct.extend(result["correct"])
            all_items.extend(_collect(result))
            print(f"  {phenomenon}: {accuracy:.4f}")
    elif cfg["benchmark_col"] is not None:
        # Flat dataset grouped by a column (e.g. English BLiMP with UID column).
        # Convert to pandas to avoid scanning 67k rows once per phenomenon.
        full_ds = datasets.load_dataset(cfg["benchmark_id"], split="train")
        col = cfg["benchmark_col"]
        df = full_ds.to_pandas()
        phenomena = sorted(df[col].unique())
        for phenomenon in phenomena:
            subset = datasets.Dataset.from_pandas(df[df[col] == phenomenon].reset_index(drop=True))
            print(f"Evaluating {phenomenon} ({len(subset)} examples)...")
            result = eval_subset(subset, phenomenon)
            accuracy = float(np.mean(result["correct"]))
            results[phenomenon] = accuracy
            all_correct.extend(result["correct"])
            all_items.extend(_collect(result))
            print(f"  {phenomenon}: {accuracy:.4f}")
    else:
        # Separate config per phenomenon (TurBLiMP, BLiMP-NL style)
        phenomena = get_dataset_config_names(cfg["benchmark_id"])
        for phenomenon in phenomena:
            print(f"Evaluating {phenomenon}...")
            ds = datasets.load_dataset(cfg["benchmark_id"], phenomenon, split="train")
            result = eval_subset(ds, phenomenon)
            accuracy = float(np.mean(result["correct"]))
            results[phenomenon] = accuracy
            all_correct.extend(result["correct"])
            all_items.extend(_collect(result))
            print(f"  {phenomenon}: {accuracy:.4f}")

    results["overall"] = float(np.mean(all_correct))
    print(f"\nOverall {lang} benchmark accuracy: {results['overall']:.4f}")

    with open(os.path.join(output_dir, cfg["benchmark_out"]), "w") as f:
        json.dump(results, f, indent=2)

    if save_items and all_items:
        import csv as _csv
        items_path = os.path.join(output_dir, cfg["benchmark_out"].replace(".json", "_items.csv"))
        with open(items_path, "w", newline="", encoding="utf-8") as f:
            writer = _csv.DictWriter(
                f, fieldnames=["paradigm", "sentence_good", "sentence_bad",
                               "ll_good", "ll_bad", "correct"])
            writer.writeheader()
            writer.writerows(all_items)
        print(f"  Saved per-item log-likelihoods → {items_path}")

    return results


def eval_checkpoint(
    model_dir,
    lang,
    output_dir=None,
    bsz=32,
    sample_size=None,
    do_benchmark=True,
    do_loss=True,
    do_multiblimp=True,
    do_posh=True,
    revision=None,
    subfolder=None,
    reduction=None,
):
    """Evaluate a single model: BLiMP-style benchmark + validation loss + MultiBLiMP + POSh.

    reduction: benchmark scoring, see _lang_with_reduction (e.g. --reduction mean).
    """
    lang = _lang_with_reduction(lang, reduction)
    cfg = LANG_CONFIG[lang]
    if output_dir is None:
        output_dir = model_dir
    os.makedirs(output_dir, exist_ok=True)

    if do_benchmark:
        benchmark_eval(model_dir, lang, bsz=bsz, output_dir=output_dir,
                       revision=revision, subfolder=subfolder)

    if do_loss:
        val_dataset = datasets.load_dataset(cfg["val_dataset_id"], split="validation")
        if sample_size is not None:
            val_dataset = val_dataset.select(range(sample_size))
        compute_stats(
            model_dir, bsz=bsz, sample_size=sample_size,
            dataset=val_dataset, dataset_name=cfg["val_dataset_name"],
            compute_weight_norm=False,
            output_dir=output_dir, revision=revision, subfolder=subfolder,
        )

    if do_multiblimp:
        multiblimp_eval(model_dir, lang, bsz=bsz, output_dir=output_dir,
                        revision=revision, subfolder=subfolder)

    if do_posh and cfg.get("posh_out"):
        posh_eval(model_dir, output_dir=output_dir, bsz=bsz,
                  revision=revision, subfolder=subfolder)


def eval_all_checkpoints(
    model_dir,
    lang,
    base_output_dir=None,
    bsz=32,
    sample_size=None,
    do_benchmark=True,
    do_loss=True,
    do_multiblimp=True,
    do_posh=True,
    only_steps=None,
    step_multiple=None,
    reduction=None,
):
    """Evaluate every checkpoint stored in a HuggingFace repo.

    reduction: benchmark scoring, see _lang_with_reduction. E.g. --reduction mean
    writes blimp_it_mean.json (Italian) / *_mean.json next to the summed-score
    files; checkpoints that already have that file are skipped.
    """
    from huggingface_hub import HfApi

    lang = _lang_with_reduction(lang, reduction)
    cfg = LANG_CONFIG[lang]
    if base_output_dir is None:
        base_output_dir = f"results/{model_dir.split('/')[-1]}"

    os.makedirs(base_output_dir, exist_ok=True)
    api = HfApi()
    files = api.list_repo_files(model_dir)
    checkpoints = sorted(
        {f.split("/")[0] for f in files if f.startswith("checkpoint-")},
        key=lambda x: int(x.split("-")[1]),
    )
    if not checkpoints:
        from huggingface_hub import list_repo_refs
        refs = list_repo_refs(model_dir)
        checkpoints = sorted(
            [b.name for b in refs.branches if b.name.startswith("checkpoint-")],
            key=lambda x: int(x.split("-")[1]),
        )

    if only_steps is not None:
        only_steps_set = set(int(s) for s in only_steps)
        checkpoints = [c for c in checkpoints if int(c.split("-")[1]) in only_steps_set]

    if step_multiple is not None and checkpoints:
        last = checkpoints[-1]
        checkpoints = [
            c for c in checkpoints if int(c.split("-")[1]) % step_multiple == 0
        ]
        if last not in checkpoints:
            checkpoints.append(last)

    use_subfolder = bool(checkpoints)
    print(f"Found {len(checkpoints)} checkpoints: {checkpoints}")
    print(f"Loading via {'subfolder' if use_subfolder else 'revision'}")

    loss_filename       = f"loss_False_None_{cfg['val_dataset_name']}.json"
    benchmark_filename  = cfg.get("benchmark_out", "benchmark.json")
    items_filename      = benchmark_filename.replace(".json", "_items.csv")
    multiblimp_filename = "multiblimp.json"
    has_multiblimp      = bool(cfg.get("multiblimp_lang"))
    has_posh            = bool(cfg.get("posh_out"))
    dala_format         = cfg.get("benchmark_format") == "dala"

    val_dataset = None

    for ckpt in checkpoints:
        output_dir       = os.path.join(base_output_dir, ckpt)
        loss_path        = os.path.join(output_dir, loss_filename)
        benchmark_path   = os.path.join(output_dir, benchmark_filename)
        items_path       = os.path.join(output_dir, items_filename)
        multiblimp_path  = os.path.join(output_dir, multiblimp_filename)
        posh_path        = os.path.join(output_dir, "posh.json")

        items_done      = dala_format or os.path.exists(items_path)
        need_benchmark  = do_benchmark and not os.path.exists(benchmark_path)
        need_loss       = do_loss                       and not os.path.exists(loss_path)
        need_multiblimp = do_multiblimp and has_multiblimp and not os.path.exists(multiblimp_path)
        need_posh       = do_posh       and has_posh       and not os.path.exists(posh_path)

        if not need_benchmark and not need_loss and not need_multiblimp and not need_posh:
            print(f"\n=== Skipping {ckpt} (already evaluated) ===")
            continue

        print(f"\n=== Evaluating {ckpt} ===")
        if not need_benchmark:
            print(f"  benchmark already done, skipping")
        if not need_loss:
            print(f"  loss already done, skipping")
        if not need_multiblimp and has_multiblimp:
            print(f"  multiblimp already done, skipping")
        if not need_posh and has_posh:
            print(f"  posh already done, skipping")

        subfolder = ckpt if use_subfolder else None
        revision  = ckpt if not use_subfolder else None

        if need_benchmark:
            benchmark_eval(model_dir, lang, bsz=bsz, output_dir=output_dir,
                           revision=revision, subfolder=subfolder)

        if need_loss:
            if val_dataset is None:
                tokenized_id = cfg.get("val_tokenized_id")
                load_id = tokenized_id if tokenized_id else cfg["val_dataset_id"]
                val_dataset = datasets.load_dataset(load_id, split="validation")
                if sample_size is not None:
                    val_dataset = val_dataset.select(range(sample_size))
            compute_stats(
                model_dir, bsz=bsz, sample_size=sample_size,
                dataset=val_dataset, dataset_name=cfg["val_dataset_name"],
                compute_weight_norm=False,
                output_dir=output_dir, revision=revision, subfolder=subfolder,
            )

        if need_multiblimp:
            multiblimp_eval(model_dir, lang, bsz=bsz, output_dir=output_dir,
                            revision=revision, subfolder=subfolder)

        if need_posh:
            posh_eval(model_dir, output_dir=output_dir, bsz=bsz,
                      revision=revision, subfolder=subfolder)



def build_logprob_matrix(results_dir):
    """
    Aggregate per-checkpoint *_items.csv files into a single wide-format CSV.

    Scans results_dir/<subfolder>/checkpoint-<step>/*_items.csv, then writes
    results_dir/logprob_matrix.csv with one row per minimal pair and columns:
      paradigm, sentence_good, sentence_bad,
      {subfolder}-{step}_ll_good, {subfolder}-{step}_ll_bad, {subfolder}-{step}_correct
    sorted by subfolder then step number.
    """
    import csv as _csv

    pattern = os.path.join(results_dir, "*", "checkpoint-*", "*_items.csv")
    csv_files = sorted(
        glob.glob(pattern),
        key=lambda p: (
            p.split(os.sep)[-3],                           # subfolder name
            int(p.split(os.sep)[-2].split("-")[1]),        # checkpoint step
        ),
    )

    if not csv_files:
        print(f"No *_items.csv files found under {results_dir}")
        return

    all_rows = {}   # (paradigm, sentence_good, sentence_bad) -> row dict
    col_order = []  # extra column names in encounter order

    for fpath in csv_files:
        parts = fpath.replace("\\", "/").split("/")
        step = subfolder = None
        for i, part in enumerate(parts):
            if part.startswith("checkpoint-"):
                step      = part.split("-", 1)[1]
                subfolder = parts[i - 1]
                break
        if step is None:
            continue
        col_key = f"{subfolder}-{step}"

        with open(fpath, newline="", encoding="utf-8") as f:
            for row in _csv.DictReader(f):
                key = (row["paradigm"], row["sentence_good"], row["sentence_bad"])
                if key not in all_rows:
                    all_rows[key] = {
                        "paradigm":      row["paradigm"],
                        "sentence_good": row["sentence_good"],
                        "sentence_bad":  row["sentence_bad"],
                    }
                all_rows[key][f"{col_key}_ll_good"] = row["ll_good"]
                all_rows[key][f"{col_key}_ll_bad"]  = row["ll_bad"]
                all_rows[key][f"{col_key}_correct"] = row["correct"]

        for suffix in ("_ll_good", "_ll_bad", "_correct"):
            colname = f"{col_key}{suffix}"
            if colname not in col_order:
                col_order.append(colname)

    if not all_rows:
        print("No rows found in any items CSV file.")
        return

    out_path = os.path.join(results_dir, "logprob_matrix.csv")
    fieldnames = ["paradigm", "sentence_good", "sentence_bad"] + col_order
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = _csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows.values())

    n_models = len(col_order) // 3
    print(f"Saved logprob matrix: {len(all_rows)} pairs × {n_models} model-checkpoints → {out_path}")


def build_significance_matrix(
    results_dir,
    lang,
    model_dirs=None,
    subfolders=None,
    bsz=32,
    out_filename="significance_matrix.csv",
    seed=3407,
    ckpt_rule="best-loss",
):
    """
    For each subfolder in results_dir, select one checkpoint, load that model
    from the Hub, score the benchmark, and combine per-sentence
    log-likelihoods into a single significance_matrix.csv.

    ckpt_rule:
      "best-loss" (default): the checkpoint with the lowest validation loss
                  among those that also have the benchmark result -- the same
                  checkpoint compute_efficiency_new.py uses for benchmark scores.
      "max-acc":  the checkpoint with the highest benchmark accuracy (the
                  original behaviour; optimistic, selected on the test data).

    Rows are interleaved: even rows = grammatical sentence, odd rows = ungrammatical.
    One column per model named {subfolder}-{best_step}.

    Args:
        results_dir:  local results dir (e.g. results/new_tokenizers/3407/eng-latn-10mb)
        lang:         language config key (e.g. "english")
        model_dirs:   comma-separated Hub repo IDs (optional; derived from folder name if omitted)
        subfolders:   comma-separated subfolder names; if omitted, auto-discover sorted
        bsz:          batch size for inference
        seed:         seed used in Hub repo naming convention
    """
    import csv as _csv

    cfg = LANG_CONFIG[lang]
    benchmark_out  = cfg.get("benchmark_out", "benchmark.json")
    items_filename = benchmark_out.replace(".json", "_items.csv")
    dala_format = cfg.get("benchmark_format") == "dala"

    if subfolders is not None:
        subfolder_list = [s.strip() for s in subfolders.split(",")]
    else:
        subfolder_list = sorted(
            d for d in os.listdir(results_dir)
            if os.path.isdir(os.path.join(results_dir, d))
        )

    if model_dirs is not None:
        model_dir_list = [m.strip() for m in model_dirs.split(",")]
        if len(model_dir_list) != len(subfolder_list):
            raise ValueError(
                f"model_dirs has {len(model_dir_list)} entries but found "
                f"{len(subfolder_list)} subfolders: {subfolder_list}"
            )
    else:
        model_folder = os.path.basename(os.path.abspath(results_dir))
        model_dir_list = []
        valid_subfolder_list = []
        for sf in subfolder_list:
            hub_repo = _subfolder_to_hub_repo(sf, model_folder, seed)
            if hub_repo:
                model_dir_list.append(hub_repo)
                valid_subfolder_list.append(sf)
            else:
                print(f"  WARNING: cannot derive Hub repo for '{sf}' — skipping")
        subfolder_list = valid_subfolder_list

    # ── Step 1: select one checkpoint per subfolder (see ckpt_rule) ───────────
    if ckpt_rule not in ("best-loss", "max-acc"):
        raise ValueError(f"ckpt_rule must be 'best-loss' or 'max-acc', got {ckpt_rule!r}")
    loss_filename = f"loss_False_None_{cfg['val_dataset_name']}.json"
    print(f"Selecting checkpoints ({ckpt_rule}) from existing evaluation results...")
    best_info = {}  # subfolder -> {"step": int, "acc": float, "model_dir": str}

    for subfolder, model_dir in zip(subfolder_list, model_dir_list):
        subfolder_dir = os.path.join(results_dir, subfolder)
        if not os.path.isdir(subfolder_dir):
            print(f"  WARNING: {subfolder_dir} not found — skipping")
            continue

        ckpt_dirs = sorted(
            [d for d in os.listdir(subfolder_dir) if d.startswith("checkpoint-")],
            key=lambda x: int(x.split("-")[1]),
        )
        best_acc  = -1
        best_step = None
        best_loss = float("inf")

        for ckpt in ckpt_dirs:
            # Read only the benchmark file matching this `lang`'s own config
            # (cfg["benchmark_out"]) — some languages (e.g. Chinese) write
            # several benchmark variants (zhoblimp.json, zhoblimp_slln.json,
            # zhoblimp_uid.json, zhoblimp_uid_slln.json) into the same
            # checkpoint dir, and scanning every *.json here would silently
            # pick the best step by whichever variant happened to score
            # highest, not the one this `lang` was actually asked for.
            jf = os.path.join(subfolder_dir, ckpt, benchmark_out)
            if not os.path.isfile(jf):
                continue
            try:
                with open(jf) as f:
                    data = json.load(f)
                if "overall" not in data:
                    continue
                if ckpt_rule == "max-acc":
                    if data["overall"] > best_acc:
                        best_acc  = data["overall"]
                        best_step = int(ckpt.split("-")[1])
                else:
                    with open(os.path.join(subfolder_dir, ckpt, loss_filename)) as f:
                        losses = json.load(f)
                    loss = sum(losses) / len(losses) if isinstance(losses, list) else float(losses)
                    if loss < best_loss:
                        best_loss = loss
                        best_acc  = data["overall"]
                        best_step = int(ckpt.split("-")[1])
            except (OSError, json.JSONDecodeError, ValueError, ZeroDivisionError):
                continue

        if best_step is None:
            print(f"  WARNING: no benchmark JSON in {subfolder_dir} — skipping")
            continue

        best_info[subfolder] = {"step": best_step, "acc": best_acc, "model_dir": model_dir}
        extra = f", val loss = {best_loss:.4f}" if ckpt_rule == "best-loss" else ""
        print(f"  {subfolder}: selected step = {best_step} (acc = {best_acc:.4f}{extra})")

    if not best_info:
        print("No subfolders with benchmark results found.")
        return

    # ── Step 2: score each best checkpoint (run benchmark_eval → *_items.csv) ──
    scored = {}  # subfolder -> list of item dicts {paradigm, sentence_good, sentence_bad, ll_good, ll_bad}

    for subfolder, info in best_info.items():
        step      = info["step"]
        model_dir = info["model_dir"]
        ckpt_name = f"checkpoint-{step}"
        output_dir = os.path.join(results_dir, subfolder, ckpt_name)
        items_path = os.path.join(output_dir, items_filename)

        if os.path.exists(items_path):
            print(f"\n{subfolder} checkpoint-{step}: items CSV already exists, reading...")
        elif dala_format:
            print(f"\n{subfolder}: DaLA format does not produce per-item scores — skipping")
            continue
        else:
            print(f"\nScoring {subfolder} checkpoint-{step} from {model_dir}...")
            os.makedirs(output_dir, exist_ok=True)
            benchmark_eval(
                model_dir, lang, bsz=bsz,
                output_dir=output_dir,
                subfolder=ckpt_name,
                save_items=True,
            )

        if not os.path.exists(items_path):
            print(f"  WARNING: items CSV not found after eval — skipping {subfolder}")
            continue

        with open(items_path, newline="", encoding="utf-8") as f:
            scored[subfolder] = list(_csv.DictReader(f))
        print(f"  Read {len(scored[subfolder])} pairs from {items_path}")

    if not scored:
        print("No scored subfolders — nothing to write.")
        return

    # ── Step 3: combine into interleaved significance matrix ────────────────────
    # Align by (paradigm, sentence_good, sentence_bad); use first subfolder as anchor
    anchor_subfolder = next(sf for sf in subfolder_list if sf in scored)
    anchor_rows = scored[anchor_subfolder]

    col_names = []
    lookups   = {}   # col_name -> {(paradigm, sent_good, sent_bad): (ll_good, ll_bad)}

    for subfolder in subfolder_list:
        if subfolder not in scored:
            continue
        step     = best_info[subfolder]["step"]
        col_name = f"{subfolder}-{step}"
        col_names.append(col_name)
        lookups[col_name] = {
            (r["paradigm"], r["sentence_good"], r["sentence_bad"]):
                (float(r["ll_good"]), float(r["ll_bad"]))
            for r in scored[subfolder]
        }

    out_rows = []
    for item in anchor_rows:
        key      = (item["paradigm"], item["sentence_good"], item["sentence_bad"])
        good_row = {"paradigm": item["paradigm"], "sentence": item["sentence_good"]}
        bad_row  = {"paradigm": item["paradigm"], "sentence": item["sentence_bad"]}
        for col_name in col_names:
            if key in lookups[col_name]:
                ll_good, ll_bad = lookups[col_name][key]
                good_row[col_name] = ll_good
                bad_row[col_name]  = ll_bad
            else:
                good_row[col_name] = ""
                bad_row[col_name]  = ""
        out_rows.append(good_row)
        out_rows.append(bad_row)

    out_path = os.path.join(results_dir, out_filename)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = _csv.DictWriter(
            f, fieldnames=["paradigm", "sentence"] + col_names, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(out_rows)

    print(
        f"\nSaved significance matrix: {len(anchor_rows)} pairs "
        f"({len(out_rows)} rows) × {len(col_names)} models → {out_path}"
    )


# ── Naming-convention helpers for auto-discovery ─────────────────────────────

_LANG_FOLDER_MAP = {
    "eng-latn": ("english",     "english_100mb"),
    "dan-latn": ("danish",      "danish_100mb"),
    "tur-latn": ("turkish",     "turkish_100mb"),
    "isl-latn": ("icelandic",   "icelandic_100mb"),
    "nld-latn": ("dutch",       "dutch_100mb"),
    "zho-hans": ("chinese",     "chinese_100mb"),
    "jpn-jpan": ("japanese",    "japanese_100mb"),
    "ita-latn": ("italian",     "italian_100mb"),
    "rus-cyrl": ("russian",     "russian_100mb"),
    "hin-deva": ("hindi",       "hindi_100mb"),
    "urd-arab": ("urdu",        "urdu_100mb"),
    "ind-latn": ("indonesian",  "indonesian_100mb"),
    "eus-latn": ("basque",      "basque_100mb"),
    "swa-latn": ("swahili",     "swahili_100mb"),
    "swe-latn": ("swedish",     "swedish_100mb"),
    "heb-hebr": ("hebrew",      "hebrew_100mb"),
}


def _subfolder_to_hub_repo(subfolder, model_folder, seed):
    """
    Derive Hub repo ID from subfolder name using the standard naming convention.
    model_folder = e.g. "eng-latn-10mb"
    """
    if subfolder.startswith("baseline-") and subfolder.endswith("mb"):
        data_size_mb = subfolder[len("baseline-"):]
        return f"fpadovani/{model_folder}-{data_size_mb}_seed{seed}"
    if subfolder.startswith("after-shuff-dyck-") and subfolder.endswith("mb"):
        data_size_mb = subfolder[len("after-shuff-dyck-"):]
        return f"fpadovani/{model_folder}-after-ppt-shuff-dyck-{data_size_mb}-ckpt500_seed{seed}"
    if subfolder.startswith("after-in-domain-") and subfolder.endswith("mb-packed-bfdiso"):
        data_size_mb = subfolder[len("after-in-domain-"):-len("-packed-bfdiso")]
        return f"francesca9805/{model_folder}-after-ppt-Dp-{data_size_mb}-packed-bfdiso-ckpt500_seed{seed}"
    if subfolder.startswith("after-in-domain-") and subfolder.endswith("mb"):
        data_size_mb = subfolder[len("after-in-domain-"):]
        return f"fpadovani/{model_folder}-after-ppt-Dp-{data_size_mb}-ckpt500_seed{seed}"
    return None


def _folder_to_lang(lang_prefix, data_size):
    """Map lang prefix + data size string to LANG_CONFIG key."""
    mapping = _LANG_FOLDER_MAP.get(lang_prefix)
    if mapping is None:
        return None
    return mapping[0] if data_size == "10" else mapping[1]


def build_dala_matrix(
    results_dir,
    model_dirs=None,
    subfolders=None,
    bsz=32,
    out_filename="dala_matrix.csv",
    seed=3407,
):
    """
    For each Danish model subfolder, find the best-MCC checkpoint from the
    existing dala.json files, load that checkpoint, score the DaLA test set,
    and combine per-sentence losses into one wide CSV.

    No intermediate files are written — scoring happens in memory.

    Output columns:
        text | label | corruption_type | {subfolder}-{best_step}_loss | ...

    Rows are the 2048 DaLA test sentences (1024 correct + 1024 incorrect),
    in the order returned by the dataset.

    Args:
        results_dir:  local results dir (e.g. results/new_tokenizers/3407/dan-latn-10mb)
        model_dirs:   comma-separated Hub repo IDs, one per subfolder in order.
                      If omitted, .meta files written by eval_all are used.
        subfolders:   comma-separated subfolder names; if omitted, auto-discover sorted.
        bsz:          batch size for inference.
        out_filename: output filename written inside results_dir.
    """
    import csv as _csv

    if subfolders is not None:
        subfolder_list = [s.strip() for s in subfolders.split(",")]
    else:
        subfolder_list = sorted(
            d for d in os.listdir(results_dir)
            if os.path.isdir(os.path.join(results_dir, d))
        )

    if model_dirs is not None:
        model_dir_list = [m.strip() for m in model_dirs.split(",")]
        if len(model_dir_list) != len(subfolder_list):
            raise ValueError(
                f"model_dirs has {len(model_dir_list)} entries but found "
                f"{len(subfolder_list)} subfolders: {subfolder_list}"
            )
    else:
        model_folder = os.path.basename(os.path.abspath(results_dir))
        model_dir_list = []
        valid_subfolder_list = []
        for sf in subfolder_list:
            hub_repo = _subfolder_to_hub_repo(sf, model_folder, seed)
            if hub_repo:
                model_dir_list.append(hub_repo)
                valid_subfolder_list.append(sf)
            else:
                print(f"  WARNING: cannot derive Hub repo for '{sf}' — skipping")
        subfolder_list = valid_subfolder_list

    # ── Step 1: find best checkpoint per subfolder from existing dala.json ────
    print("Finding best checkpoints from dala.json results...")
    best_info = {}

    for subfolder, model_dir in zip(subfolder_list, model_dir_list):
        subfolder_dir = os.path.join(results_dir, subfolder)
        if not os.path.isdir(subfolder_dir):
            print(f"  WARNING: {subfolder_dir} not found — skipping")
            continue

        ckpt_dirs = sorted(
            [d for d in os.listdir(subfolder_dir) if d.startswith("checkpoint-")],
            key=lambda x: int(x.split("-")[1]),
        )
        best_mcc  = -2.0
        best_step = None

        for ckpt in ckpt_dirs:
            dala_path = os.path.join(subfolder_dir, ckpt, "dala.json")
            if not os.path.exists(dala_path):
                continue
            try:
                with open(dala_path) as f:
                    data = json.load(f)
                if "overall" in data and float(data["overall"]) > best_mcc:
                    best_mcc  = float(data["overall"])
                    best_step = int(ckpt.split("-")[1])
            except (json.JSONDecodeError, ValueError):
                continue

        if best_step is None:
            print(f"  WARNING: no dala.json found under {subfolder_dir} — skipping")
            continue

        best_info[subfolder] = {"step": best_step, "mcc": best_mcc, "model_dir": model_dir}
        print(f"  {subfolder}: best step = {best_step}  (MCC = {best_mcc:.4f})")

    if not best_info:
        print("No subfolders with DaLA results found.")
        return

    # ── Step 2: score each best checkpoint in memory ──────────────────────────
    # Load the DaLA test set once; all models score the same sentences.
    print("\nLoading DaLA test set...")
    ds = datasets.load_dataset("giannor/dala", split="test")
    anchor_texts       = list(ds["text"])
    anchor_labels      = list(ds["label"])
    anchor_corruptions = [c if c is not None else "" for c in ds["corruption_type"]]

    col_names   = []   # column headers in output order
    loss_cols   = {}   # col_name -> list[float] aligned to anchor_texts

    for subfolder in subfolder_list:
        if subfolder not in best_info:
            continue

        info      = best_info[subfolder]
        step      = info["step"]
        model_dir = info["model_dir"]
        ckpt_name = f"checkpoint-{step}"
        col_name  = f"{subfolder}-{step}"

        print(f"\nScoring {subfolder} checkpoint-{step} from {model_dir}...")
        load_kwargs = dict(subfolder=ckpt_name)
        tokenizer = AutoTokenizer.from_pretrained(model_dir, **load_kwargs)
        model     = AutoModelForCausalLM.from_pretrained(
            model_dir, use_safetensors=True, **load_kwargs
        ).cuda().eval()

        lm = IncrementalLMScorer(model, device="cuda", tokenizer=tokenizer)
        losses = []
        for i in range(0, len(anchor_texts), bsz):
            scores = lm.sequence_score(anchor_texts[i:i+bsz], reduction=lambda x: x.mean(0).item())
            losses.extend(-s for s in scores)
        loss_cols[col_name] = losses
        col_names.append(col_name)

        # free GPU memory before loading the next model
        del model, lm
        torch.cuda.empty_cache()

    if not col_names:
        print("No models scored — nothing to write.")
        return

    # ── Step 3: write wide CSV ────────────────────────────────────────────────
    out_path   = os.path.join(results_dir, out_filename)
    fieldnames = ["text", "label", "corruption_type"] + col_names
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = _csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i, (text, label, ct) in enumerate(zip(anchor_texts, anchor_labels, anchor_corruptions)):
            row = {"text": text, "label": label, "corruption_type": ct}
            for col_name in col_names:
                row[col_name] = loss_cols[col_name][i]
            writer.writerow(row)

    print(
        f"\nSaved DaLA matrix: {len(anchor_texts)} sentences "
        f"× {len(col_names)} models → {out_path}"
    )


def build_all_significance_matrices(
    base_results_dir,
    seed=3407,
    bsz=32,
    conditions="baseline,shuff-dyck,bfdiso",
    ckpt_rule="best-loss",
    out_prefix="significance_matrix_bestloss",
    lang_filter=None,
):
    """
    Build significance matrices for every language-model folder under base_results_dir.

    For each folder (e.g. eng-latn-10mb) and each NL data size (10, 100) it
    collects the result subfolders of the selected conditions and builds one
    matrix:  {out_prefix}_{model_size}_{data_size}_{seed}.csv

    conditions (comma-separated):
      baseline   -> baseline-{d}mb
      shuff-dyck -> after-shuff-dyck-{d}mb
      bfdiso     -> after-in-domain-{d}mb-packed-bfdiso
      in-domain  -> after-in-domain-{d}mb          (plain, obsolete; not default)
    ckpt_rule: "best-loss" (lowest validation loss, default) or "max-acc";
               see build_significance_matrix.
    out_prefix: the default "significance_matrix_bestloss" keeps the older
               best-accuracy "significance_matrix_*" files untouched.
    lang_filter: e.g. "eng-latn" to process one language only.

    Example:
        python eval_checkpoint.py build_all_significance_matrices \\
            results/new_tokenizers/3407 --seed 3407
    """
    templates = {
        "baseline":   "baseline-{d}mb",
        "shuff-dyck": "after-shuff-dyck-{d}mb",
        "bfdiso":     "after-in-domain-{d}mb-packed-bfdiso",
        "in-domain":  "after-in-domain-{d}mb",
    }
    wanted = conditions.split(",") if isinstance(conditions, str) else list(conditions)
    unknown = [c for c in wanted if c not in templates]
    if unknown:
        raise ValueError(f"unknown condition(s) {unknown}; choose from {sorted(templates)}")

    model_folders = sorted(
        d for d in os.listdir(base_results_dir)
        if os.path.isdir(os.path.join(base_results_dir, d))
    )

    for model_folder in model_folders:
        model_folder_path = os.path.join(base_results_dir, model_folder)

        # Parse lang prefix and model size from folder name: "eng-latn-10mb"
        parts = model_folder.rsplit("-", 1)
        if len(parts) != 2 or not parts[1].endswith("mb"):
            print(f"\nSkipping {model_folder}: cannot parse model size from name")
            continue
        model_size  = parts[1][:-len("mb")]   # "10" or "100"
        lang_prefix = parts[0]                 # "eng-latn"
        if lang_filter and lang_prefix != lang_filter:
            continue

        print(f"\n{'='*60}")
        print(f"Processing {model_folder}  (model_size={model_size}mb)")

        for data_size in ("10", "100"):
            size_subfolders = [
                templates[c].format(d=data_size) for c in wanted
                if os.path.isdir(os.path.join(model_folder_path, templates[c].format(d=data_size)))
            ]
            if len(size_subfolders) < 2:
                print(f"\n  {data_size}mb data: fewer than 2 of the selected conditions present — skipping")
                continue
            print(f"\n  Data size group: {data_size}mb  ({', '.join(size_subfolders)})")

            lang = _folder_to_lang(lang_prefix, data_size)
            if lang is None:
                print(f"    WARNING: unknown lang prefix '{lang_prefix}' — skipping")
                continue
            if LANG_CONFIG[lang].get("benchmark_format") == "dala":
                print(f"    {lang}: DaLA format has no minimal pairs — skipping")
                continue

            model_dirs_list = [_subfolder_to_hub_repo(sf, model_folder, seed) for sf in size_subfolders]
            out_filename = f"{out_prefix}_{model_size}_{data_size}_{seed}.csv"
            print(f"  → {out_filename}  (lang={lang}, checkpoints: {ckpt_rule})")

            build_significance_matrix(
                results_dir=model_folder_path,
                lang=lang,
                model_dirs=",".join(model_dirs_list),
                subfolders=",".join(size_subfolders),
                bsz=bsz,
                out_filename=out_filename,
                seed=seed,
                ckpt_rule=ckpt_rule,
            )


if __name__ == "__main__":
    fire.Fire(
        {
            "benchmark":                    benchmark_eval,
            "multiblimp":                   multiblimp_eval,
            "posh":                         posh_eval,
            "eval":                         eval_checkpoint,
            "eval_all":                     eval_all_checkpoints,
            "compute_stats":                compute_stats,
            "build_logprob_matrix":         build_logprob_matrix,
            "build_significance_matrix":    build_significance_matrix,
            "build_dala_matrix":            build_dala_matrix,
            "build_all_significance_matrices": build_all_significance_matrices,
        }
    )
