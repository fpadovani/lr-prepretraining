
import argparse
import copy
import json
import os
import re
import shutil
from pathlib import Path

import datasets
import pandas as pd
import torch
from huggingface_hub import HfApi
from lm_eval.api.instance import Instance
from lm_eval.models.huggingface import HFLM
from tqdm import tqdm

#benchmarks from HF hub
BENCHMARKS = {
    "eng-latn": dict(dataset="WillHeld/blimp",              good="sentence_good",   bad="sentence_bad",     group="UID",        split="train", name="blimp",
                     # PoSH (local, eval_files/posh/), always evaluated for English, as posh.json
                     extra=[dict(format="posh_txt", path="posh", name="posh")]),
    "tur-latn": dict(dataset="juletxara/turblimp",          good="sentence_good",   bad="sentence_bad",     group=None,         split="train", name="turblimp"),
    "nld-latn": dict(dataset="juletxara/blimp-nl",          good="sentence_good",   bad="sentence_bad",     group=None,         split="train", name="blimpnl"),
    "zho-hans": dict(dataset="chinese-babylm-org/zhoblimp", good="sentence_good",   bad="sentence_bad",     group="UID", split="train", name="zhoblimp",
                     variants=[dict(name="zhoblimp_uid_slln", group="UID", slln_alpha=0.5)]),
    "jpn-jpan": dict(dataset="polm-stability/jblimp",       good="good_sentence",   bad="bad_sentence",     group="phenomenon", split="train", name="jblimp"),
    "rus-cyrl": dict(dataset="RussianNLP/rublimp",          good="source_sentence", bad="target_sentence",  group=None,         split="train", name="rublimp"),
    "ind-latn": dict(dataset="juletxara/lindsea-blimp",     good="sentence_good",   bad="sentence_bad",     group=None,         split="train", name="lindsea"),
    "nor-latn": dict(dataset="ltg/nocola",                  good="correct_text",    bad="incorrect_text",   group="error",      split="test", name="norwegian_blimp"),
    "ita-latn": dict(dataset="NeTSlab/BLiMP-IT",            good="sentence_good",   bad="sentence_bad",     group=None,         split="test", name="blimp_it_hf",
                     configs="blimp_it_",
                     extra=[dict(dataset="NeTSlab/BLiMP-IT", good="sentence_good", bad="sentence_bad", group=None,
                                 split="test", name="conversa_it_hf", configs="conversa_")]),
}


# benchmarks stored locally
EVAL = Path(__file__).resolve().parent / "eval_files"
LOCAL_BENCHMARKS = {
    "dan-latn": dict(format="jsonl_flat",  path="dala_all_pairs.json",                good="sentence_good",           bad="sentence_bad",           group="corruption_type",       name="dala_minpairs"),
    "isl-latn": dict(format="jsonl_flat",  path="isl_v1.jsonl",                           good="good_item",               bad="bad_item",               group="category",              name="ice_blimp_v1"),
    "tam-taml": dict(format="jsonl_flat",  path="ta/syntax",                          good="correct",                 bad="wrong",                  group="linguistic_phenomenon", name="tamil_blimp"),
    "urd-arab": dict(format="jsonl_files", path="UrBLiMP",                            good="sentence_good",           bad="sentence_bad",                                          name="urblimp"),
    "heb-hebr": dict(format="heclim_txt",  path="hebrew_HeCLIMP",                                                                                                                  name="heclim"),
    "eus-latn": dict(format="syngen_json", path="syntactic_generalization_multilingual/suites", prefix="basque",                                                                    name="basque_syngen"),
    "swa-latn": dict(format="syngen_json", path="syntactic_generalization_multilingual/suites", prefix="swahili",                                                                   name="swahili_syngen"),
    "hin-deva": dict(format="syngen_json", path="syntactic_generalization_multilingual/suites", prefix="hindi",                                                                     name="hindi_blimp_excl4"),
    "swe-latn": dict(format="csv",         path="swe_blimp_v1.csv",                   good="sentence_good",           bad="sentence_bad",           group="phenomenon",            name="scala_swe", sep=";"),
    "arb-arab": dict(format="csv",         path="Arabic_eval_data.csv",               good="good",                    bad="bad",                    group="linguistics_term",      name="arabic_blimp", sep=",",
                     require_pair=True),
}


# Language code -> its MultiBLiMP config (jumelet/multiblimp)
MULTIBLIMP = {
    "eng-latn": "eng", "tur-latn": "tur", "dan-latn": "dan", "nld-latn": "nld", "isl-latn": "isl",
    "rus-cyrl": "rus", "ita-latn": "ita", "swe-latn": "swe", "hin-deva": "hin", "urd-arab": "urd",
    "eus-latn": "eus", "heb-hebr": "heb", "tam-taml": "tam", "arb-arab": "arb",
}


# mb_wordorder (word-order MultiBLiMP, unpublished, from a collaborator): sen_str (grammatical) /
# swapped_sen_str (one dependent moved), grouped by UD relation (deprel). All 19 languages; codes = lang[:3]
# except Norwegian (nob).
MB_WORDORDER = EVAL / "new_multiblimp" / "word_order_subset_19langs.parquet"


def load_mb_wordorder(lang: str) -> pd.DataFrame:
    df = pd.read_parquet(MB_WORDORDER)
    df = df[df["lang"] == ("nob" if lang == "nor-latn" else lang[:3])]
    df = df.rename(columns={"sen_str": "sentence_good", "swapped_sen_str": "sentence_bad", "deprel": "phenomenon"})
    df = df[["sentence_good", "sentence_bad", "phenomenon"]].sort_values("phenomenon", kind="stable")
    return df.assign(doc_id=df.groupby("phenomenon").cumcount()).reset_index(drop=True)


def load_multiblimp(code: str) -> pd.DataFrame:
    """MultiBLiMP pairs of one language: sen (grammatical) / wrong_sen (ungrammatical) / phenomenon."""
    df = datasets.load_dataset("jumelet/multiblimp", code, split="train").to_pandas()
    df = df.rename(columns={"sen": "sentence_good", "wrong_sen": "sentence_bad"})
    df = df[["sentence_good", "sentence_bad", "phenomenon"]].reset_index(drop=True)
    return df.assign(doc_id=df.groupby("phenomenon").cumcount())


def _syngen_pairs(folder: Path, prefix: str) -> list[dict]:
    """syntactic-generalization suites: <prefix>-<phenomenon>.json, items [[prefix_good, prefix_bad],
    [target_good, target_bad]]; a sentence is prefix + " " + target."""
    rows = []
    for f in sorted(x for x in os.listdir(folder) if x.startswith(prefix + "-") and x.endswith(".json")):
        ph = os.path.splitext(f)[0][len(prefix) + 1:]
        for p in json.load(open(folder / f)):
            rows.append(dict(sentence_good=p[0][0] + " " + p[1][0], sentence_bad=p[0][1] + " " + p[1][1], phenomenon=ph))
    return rows


def load_local_pairs(bench: dict) -> pd.DataFrame:
    """Read a local benchmark into rows sentence_good / sentence_bad / phenomenon."""
    path, fmt = EVAL / bench["path"], bench["format"]
    good, bad, group = bench.get("good"), bench.get("bad"), bench.get("group")
    rows = []
    if fmt == "jsonl_flat":            # one .jsonl/.json file, or a folder of .jsonl files; phenomenon in a column
        if path.is_dir():
            recs = [json.loads(l) for f in sorted(path.glob("*.jsonl")) for l in open(f)]
        elif path.suffix == ".json":
            recs = json.load(open(path))
        else:
            recs = [json.loads(l) for l in open(path)]
        rows = [dict(sentence_good=r[good], sentence_bad=r[bad], phenomenon=r[group]) for r in recs]
    elif fmt == "jsonl_files":         # one .jsonl per phenomenon, e.g. "UBLiMP - AspectAgreement.jsonl"
        for f in sorted(path.glob("*.jsonl")):
            ph = f.stem.split(" - ", 1)[-1].strip().rstrip(")")
            rows += [dict(sentence_good=r[good], sentence_bad=r[bad], phenomenon=ph) for r in map(json.loads, open(f))]
    elif fmt == "posh_txt":            # one <phenomenon>.txt per phenomenon, lines alternate ungrammatical, grammatical; lowercased
        for f in sorted(path.glob("*.txt")):
            lines = [l.strip().lower() for l in open(f) if l.strip()]
            rows += [dict(sentence_good=lines[i + 1], sentence_bad=lines[i], phenomenon=f.stem) for i in range(0, len(lines) - 1, 2)]
    elif fmt == "heclim_txt":          # <source>/<paradigm>/test.txt, lines alternate ungrammatical, grammatical
        for root, _, files in sorted(os.walk(path)):
            if "test.txt" in files:
                ph = os.path.relpath(root, path).replace(os.sep, "/")
                lines = [l.rstrip("\n") for l in open(os.path.join(root, "test.txt")) if l.strip()]
                rows += [dict(sentence_good=lines[i + 1], sentence_bad=lines[i], phenomenon=ph) for i in range(0, len(lines) - 1, 2)]
    elif fmt == "syngen_json":
        rows = _syngen_pairs(path, bench["prefix"])
    elif fmt == "xlsx":
        df = pd.read_excel(path, sheet_name=bench["sheet"])
        df = df[[group, good, bad]].dropna()
        rows = [dict(sentence_good=r[good], sentence_bad=r[bad], phenomenon=r[group]) for _, r in df.iterrows()]
    elif fmt == "csv":
        import csv
        with open(path, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f, delimiter=bench["sep"]):
                if bench.get("require_pair") and not (r.get(good, "").strip() and r.get(bad, "").strip()):
                    continue
                rows.append(dict(sentence_good=r[good], sentence_bad=r[bad], phenomenon=r[group].strip() or "unknown"))
    else:
        raise ValueError(f"unknown local format {fmt!r}")
    df = pd.DataFrame(rows).sort_values("phenomenon", kind="stable")
    return df.assign(doc_id=df.groupby("phenomenon").cumcount()).reset_index(drop=True)


def load_pairs(bench: dict) -> pd.DataFrame:
    """All minimal pairs of the benchmark as columns good / bad / phenomenon / doc_id."""
    if "format" in bench:       # local file(s) in eval_files/
        return load_local_pairs(bench)
    dfs = []
    if bench["group"]:          # one dataset, phenomenon in a column
        df = datasets.load_dataset(bench["dataset"], split=bench["split"]).to_pandas()
        if bench["group"] != "phenomenon":   # e.g. ZhoBLiMP grouped by UID also has its own 'phenomenon' column
            df = df.drop(columns=["phenomenon"], errors="ignore")
        df["phenomenon"] = df[bench["group"]]   # copy, not rename: a variant may group by the same column
        for ph, g in df.groupby("phenomenon", sort=True):
            dfs.append(g.assign(doc_id=range(len(g))))
    else:                        # one dataset config per phenomenon
        names = [c for c in datasets.get_dataset_config_names(bench["dataset"]) if c.startswith(bench.get("configs", ""))]
        for ph in tqdm(names, desc="loading pairs"):
            g = datasets.load_dataset(bench["dataset"], ph, split=bench["split"]).to_pandas()
            dfs.append(g.assign(phenomenon=ph, doc_id=range(len(g))))
    df = pd.concat(dfs, ignore_index=True)
    extra = [v["group"] for v in bench.get("variants", []) if v.get("group") and v["group"] in df.columns]
    return df[[bench["good"], bench["bad"], "phenomenon", "doc_id", *extra]].rename(
        columns={bench["good"]: "sentence_good", bench["bad"]: "sentence_bad"})


def score_sentences(lm: HFLM, sentences: list[str]) -> dict[str, float]:
    """Log-probability of each unique sentence, conditioned only on the start token ([CLS]) and
    including the end-of-sentence token ([SEP]): the probability of the complete sentence, as original minicons application
      computes it and as the models saw every text in training."""
    unique_sentences = list(dict.fromkeys(sentences))
    eos = lm.tokenizer.eos_token                # [SEP] for our tokenizers
    requests = [
        Instance(request_type="loglikelihood", doc={}, arguments=("", sen + eos), idx=0)
        for sen in unique_sentences
    ]
    logprobs = [logprob for logprob, _ in lm.loglikelihood(requests)]
    return dict(zip(unique_sentences, logprobs))


def count_tokens(lm: HFLM, sentences: list[str]) -> dict[str, int]:
    """Number of scored tokens per sentence (its tokens + [SEP], i.e. everything after [CLS]),
    as the token count minicons uses for SLLN."""
    eos = lm.tokenizer.eos_token
    return {sen: len(lm.tok_encode(sen + eos, add_special_tokens=False)) for sen in dict.fromkeys(sentences)}


def load_val_set(lang: str, data_size: str) -> tuple[list[list[int]], str]:
    """Load validation set to compute the validation loss."""
    ds = datasets.load_dataset(f"fpadovani/goldfish-{lang}-{data_size}mb-tokenized",
                               data_files={"validation": "data/validation-*"}, split="validation",
                               verification_mode="no_checks")
    return [ids[:512] for ids in ds["input_ids"]], ("goldfish" if lang == "eng-latn" else f"goldfish_{lang[:3]}")


@torch.inference_mode()
def val_loss(lm: HFLM, val_ids: list[list[int]], bsz: int = 32) -> list[float]:
    """Mean token loss of every batch of `bsz` consecutive validation texts."""
    model = copy.deepcopy(lm.model).to(torch.bfloat16).eval()
    pad = lm.tokenizer.pad_token_id or 0
    losses = []
    for i in tqdm(range(0, len(val_ids), bsz), desc="validation loss"):
        batch = val_ids[i:i + bsz]
        width = max(len(ids) for ids in batch)
        input_ids = torch.tensor([ids + [pad] * (width - len(ids)) for ids in batch], device=lm.device)
        attention_mask = torch.tensor([[1] * len(ids) + [0] * (width - len(ids)) for ids in batch], device=lm.device)
        labels = input_ids.masked_fill(input_ids == pad, -100)
        losses.append(model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss.item())
    del model
    return losses


def build_tasks(lang: str, bench: dict, verbose: bool = False) -> list[tuple]:
    """Outputs to write at every checkpoint: (file name, pairs, SLLN alpha or None = summed log-prob)."""
    tasks = []
    pairs = load_pairs(bench)
    tasks.append((bench["name"], pairs, None))
    if verbose:
        source = bench.get("dataset") or f"eval_files/{bench['path']}"
        print(f"{lang}: {source} -> {len(pairs)} pairs in {pairs.phenomenon.nunique()} phenomena")
    for v in bench.get("variants", []):
        vp = pairs.assign(phenomenon=pairs[v["group"]]) if v.get("group") else pairs
        tasks.append((v["name"], vp, v.get("slln_alpha")))
        if verbose:
            print(f"{lang}: + {v['name']} ({vp.phenomenon.nunique()} groups by {v.get('group', 'phenomenon')}, "
                  f"SLLN alpha {v.get('slln_alpha')})")
    for x in bench.get("extra", []):
        xp = load_pairs(x)
        tasks.append((x["name"], xp, None))
        if verbose:
            src = f"{x['dataset']} [{x.get('configs', '')}*]" if "dataset" in x else f"eval_files/{x['path']}"
            print(f"{lang}: + {x['name']}: {src} -> {len(xp)} pairs in {xp.phenomenon.nunique()} phenomena")
    if lang in MULTIBLIMP:      # languages not in MultiBLiMP (see MULTIBLIMP) get only their own benchmark
        mb = load_multiblimp(MULTIBLIMP[lang])
        tasks.append(("multiblimp", mb, None))
        if verbose:
            print(f"{lang}: jumelet/multiblimp [{MULTIBLIMP[lang]}] -> {len(mb)} pairs in {mb.phenomenon.nunique()} phenomena")
    wo = load_mb_wordorder(lang)
    if len(wo):
        tasks.append(("mb_wordorder", wo, None))
        if verbose:
            print(f"{lang}: + mb_wordorder -> {len(wo)} pairs in {wo.phenomenon.nunique()} relations")
    return tasks


def score_tasks(lm: HFLM, todo: list[tuple]) -> list[tuple]:
    """[(name, items DataFrame, {phenomenon: accuracy, "overall": accuracy})] for the tasks in todo; every
    sentence is scored once (variants share the sentences)."""
    all_sents = [s for _, prs, _ in todo for s in (*prs["sentence_good"], *prs["sentence_bad"])]
    sen2logprob = score_sentences(lm, all_sents) if all_sents else {}
    sen2ntok = count_tokens(lm, all_sents) if any(a for _, _, a in todo) else {}
    out = []
    for n, pairs, alpha in todo:
        df = pairs.copy()
        score = (lambda s, a=alpha: sen2logprob[s] / sen2ntok[s] ** a) if alpha else sen2logprob.get
        df["grammatical_logprob"] = df["sentence_good"].map(score)
        df["ungrammatical_logprob"] = df["sentence_bad"].map(score)
        df["correct"] = df["grammatical_logprob"] > df["ungrammatical_logprob"]
        results = df.groupby("phenomenon")["correct"].mean().astype(float).to_dict()
        results["overall"] = float(df["correct"].mean())
        out.append((n, df, results))
    return out


def load_lm(repo: str, ckpt: str) -> HFLM:
    return HFLM(
        pretrained=repo,
        subfolder=ckpt,
        batch_size=BATCH_SIZE,
        dtype="float32",            # as eval_checkpoint.py (from_pretrained default), not the checkpoint's bfloat16
        use_fast_tokenizer=False,   # same SentencePiece tokenizer as in training
    )


def free_hub_cache(repo: str):
    """Delete the downloaded weights of repo (keeps the disk quota in check)."""
    hub_cache = os.environ.get("HF_HUB_CACHE") or os.path.join(
        os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
    shutil.rmtree(os.path.join(hub_cache, "models--" + repo.replace("/", "--")), ignore_errors=True)


RESULTS = Path(__file__).resolve().parent / "results"
BATCH_SIZE = 32


# Results folders of the models used in the paper (as compute_efficiency_new._cond_dirs reads them): baseline,
# Shuffle-Dyck, In-Domain packed-bfdiso, MP-STRUCT(-CORE/-BCC) and the art-lang newlex runs. Older variants
# (unpacked or packed-only In-Domain, packed NL data, cross-language art-lang) are not evaluated any more.
PAPER_FOLDER = re.compile(r"^(baseline-\d+mb|after-shuff-dyck-\d+mb|after-in-domain-\d+mb-packed-bfdiso"
                          r"|after-ppt-mp-struct(-core|-bcc)?-\d+mb"
                          r"|after-wc-(uniform|zipf|loglinear)-newlex-(before|after)-\d+mb-packed-bfdiso)$")


def used_in_paper(repo: str) -> bool:
    try:
        return bool(PAPER_FOLDER.match(parse_model(repo)[0].name))
    except (Exception, SystemExit):   # parse_model exits on names it does not know (e.g. PPT-only models)
        return False


def parse_model(repo: str) -> tuple[Path, str, str, str]:
    """From a Hub repo name, (results folder without seed and checkpoint, language, NL data size, seed):
         {lang}-{m}mb-{d}mb_seed{N}                                -> new_tokenizers/{N}/{lang}-{m}mb/baseline-{d}mb
         {lang}-{m}mb-after-ppt-shuff-dyck-{d}mb-ckpt500_seed{N}       -> new_tokenizers/.../after-shuff-dyck-{d}mb
         {lang}-{m}mb-after-ppt-Dp-{d}mb-packed-bfdiso-ckpt500_seed{N} -> new_tokenizers/.../after-in-domain-{d}mb-packed-bfdiso
         {lang}-{m}mb-after-ppt-Dp-{d}mb-ckpt500_seed{N}               -> new_tokenizers/.../after-in-domain-{d}mb
         {lang}-{m}mb-after-ppt-mp-struct-core-{d}mb-ckpt500_seed{N}   -> mp_struct_core/.../after-ppt-mp-struct-core-{d}mb
         {lang}-{m}mb-after-ppt-mp-struct-bcc-{d}mb-ckpt500_seed{N}    -> mp_struct_bcc/.../after-ppt-mp-struct-bcc-{d}mb
         {lang}-{m}mb-after-ppt-mp-struct-{d}mb-ckpt500_seed{N}        -> mp_struct/.../after-ppt-mp-struct-{d}mb
         {lang3}-{m}mb-after-wc-{cond}-{before|after}-ckpt500-packed-bfdiso_seed{N}
                                                    -> art_lang_final/.../after-wc-{cond}-{before|after}-{m}mb-packed-bfdiso
       (art-lang models train on same-size NL data, so their data size is the model size).
       Runs on packed NL data (train_packed_nl.sh, names ending in "-nlpacked_seed{N}") all go to
       new_tokenizers/{N}/{lang}-{m}mb/<the folder above>-nlpacked, e.g. baseline-100mb-nlpacked;
       their art-lang runs are {lang}-{m}mb-after-ppt-wc-{lex}-newlex-{wo}-{d}mb-ckpt500-nlpacked_seed{N}
       -> after-wc-{lex}-newlex-{wo}-{d}mb-nlpacked. A non-default warmup ("-nlpacked-wu{P}pct_seed{N}",
       WARMUP_PCT of train_packed_nl.sh) keeps its tag in the folder: baseline-100mb-nlpacked-wu1pct."""
    name = repo.split("/")[-1]
    nl = re.search(r"-(nlpacked(?:-wu[\d.]+pct)?)_seed\d+$", name)
    nlpacked = nl is not None
    if nlpacked:
        tag = "-" + nl.group(1)                      # "-nlpacked" or "-nlpacked-wu137"
        name = name.replace(tag + "_seed", "_seed")
        m = re.match(r"^([a-z]{3}-[a-z]{4})-(\d+)mb-after-ppt-wc-(.+)-(before|after)-(\d+)mb-ckpt500_seed(\d+)$", name)
        if m:
            lang, size, cond, wo, d, seed = m.groups()
            return (RESULTS / "new_tokenizers" / seed / f"{lang}-{size}mb" / f"after-wc-{cond}-{wo}-{d}mb{tag}",
                    lang, d, seed)
    m = re.match(r"^([a-z]{3})-(\d+)mb-after-wc-(.+)-(before|after)-ckpt500-packed-bfdiso_seed(\d+)$", name)
    if m:
        lang3, size, cond, wo, seed = m.groups()
        langs = {k[:3]: k for k in [*BENCHMARKS, *LOCAL_BENCHMARKS, *MULTIBLIMP]}
        if lang3 not in langs:
            raise SystemExit(f"Unknown language {lang3!r} in {repo}")
        lang = langs[lang3]
        return (RESULTS / "art_lang_final" / seed / f"{lang}-{size}mb" / f"after-wc-{cond}-{wo}-{size}mb-packed-bfdiso",
                lang, size, seed)
    m = re.match(r"^([a-z]{3}-[a-z]{4})-(\d+)mb-(.+?)(?:-ckpt\d+)?_seed(\d+)$", name)
    if not m:
        raise SystemExit(f"Cannot parse the model name {repo}")
    lang, size, cond, seed = m.groups()
    for pattern, root, folder in [
        (r"(\d+)mb",                         "new_tokenizers", "baseline-{d}mb"),
        (r"after-ppt-shuff-dyck-(\d+)mb",    "new_tokenizers", "after-shuff-dyck-{d}mb"),
        (r"after-ppt-Dp-(\d+)mb-packed-bfdiso", "new_tokenizers", "after-in-domain-{d}mb-packed-bfdiso"),
        (r"after-ppt-Dp-(\d+)mb",            "new_tokenizers", "after-in-domain-{d}mb"),
        (r"after-ppt-mp-struct-bcc-(\d+)mb",  "mp_struct_bcc",  "after-ppt-mp-struct-bcc-{d}mb"),
        (r"after-ppt-mp-struct-core-(\d+)mb", "mp_struct_core", "after-ppt-mp-struct-core-{d}mb"),
        (r"after-ppt-mp-struct-(\d+)mb",     "mp_struct",      "after-ppt-mp-struct-{d}mb"),
    ]:
        c = re.fullmatch(pattern, cond)
        if c:
            d = c.group(1)
            if nlpacked:   # all packed-NL runs live in new_tokenizers, folder + "-nlpacked[-wu<W>]"
                return (RESULTS / "new_tokenizers" / seed / f"{lang}-{size}mb" / (folder.format(d=d) + tag),
                        lang, d, seed)
            return RESULTS / root / seed / f"{lang}-{size}mb" / folder.format(d=d), lang, d, seed
    raise SystemExit(f"Unknown condition {cond!r} in {repo}")


# ── Significance matrices ─────────────────────────────────────────────────────
#
# One matrix per (language, model size, NL data size, seed): for every condition the per-pair scores of the
# language's benchmark at the run's lowest-validation-loss checkpoint (among those with the benchmark
# result, as compute_efficiency_new.py), in eval_checkpoint.py's layout (rows alternate grammatical /
# ungrammatical sentence; one column per condition, "<condition folder>-<step>"), so
# post_hoc_analysis/significance_test.py reads it unchanged. The per-pair scores come from the
# <bench>_items.parquet eval_harness.py writes at every checkpoint; a checkpoint without it (evaluated with
# the old pipeline) is loaded once and scored here, so all columns of a matrix use the same scoring.

SEEDS = ["10", "455", "3407"]
SETUPS = [("10", "10"), ("10", "100"), ("100", "10"), ("100", "100")]
ART_VARIANTS = {"artu": "uniform-newlex", "artz": "zipf-newlex", "artl": "loglinear-newlex"}
# key -> (results root, condition folder, Hub repo name without account, setups; None = all four)
SIG_CONDS = {
    "baseline": ("new_tokenizers", "baseline-{d}mb", "{lang}-{m}mb-{d}mb_seed{s}", None),
    "dyck":     ("new_tokenizers", "after-shuff-dyck-{d}mb", "{lang}-{m}mb-after-ppt-shuff-dyck-{d}mb-ckpt500_seed{s}", None),
    "id":       ("new_tokenizers", "after-in-domain-{d}mb-packed-bfdiso",
                 "{lang}-{m}mb-after-ppt-Dp-{d}mb-packed-bfdiso-ckpt500_seed{s}", None),
    "mp":       ("mp_struct", "after-ppt-mp-struct-{d}mb", "{lang}-{m}mb-after-ppt-mp-struct-{d}mb-ckpt500_seed{s}",
                 [("100", "100")]),
    "mpc":      ("mp_struct_core", "after-ppt-mp-struct-core-{d}mb",
                 "{lang}-{m}mb-after-ppt-mp-struct-core-{d}mb-ckpt500_seed{s}", [("100", "100")]),
    "mpb":      ("mp_struct_bcc", "after-ppt-mp-struct-bcc-{d}mb",
                 "{lang}-{m}mb-after-ppt-mp-struct-bcc-{d}mb-ckpt500_seed{s}", [("100", "100")]),
    **{k: ("art_lang_final", "after-wc-" + v + "-{wo}-{m}mb-packed-bfdiso",
           "{lang3}-{m}mb-after-wc-" + v + "-{wo}-ckpt500-packed-bfdiso_seed{s}", [("100", "100")])
       for k, v in ART_VARIANTS.items()},
}
SIG_BENCH = {"zho-hans": "zhoblimp_uid_slln"}   # the benchmark output used for a language (default: its own)
# art languages whose matrices get BOTH word orders ("before" and "after" columns); the paper reports their mean,
# and post_hoc_analysis/significance_test.py averages the two columns per item before testing
ART_BOTH_ORDERS = {"eus-latn", "zho-hans"}
COMPLETE_FRAC = 0.97   # a run counts once its last evaluated step is >= this x the longest baseline run


def _loss_file(lang: str) -> str:
    return "loss_False_None_" + ("goldfish" if lang == "eng-latn" else f"goldfish_{lang[:3]}") + ".json"


def _mean_loss(path: Path):
    try:
        d = json.loads(path.read_text())
        return sum(d) / len(d) if isinstance(d, list) else float(d)
    except (OSError, ValueError, ZeroDivisionError):
        return None


def _best_checkpoint(cond_dir: Path, bench_name: str, loss_file: str):
    """(step, last evaluated step) of the lowest-validation-loss checkpoint that has <bench_name>.json."""
    best, last = None, 0
    for c in cond_dir.glob("checkpoint-*"):
        loss = _mean_loss(c / loss_file)
        if loss is None:
            continue
        step = int(c.name.split("-")[1])
        last = max(last, step)
        if (c / f"{bench_name}.json").exists() and (best is None or loss < best[0]):
            best = (loss, step)
    return (best[1], last) if best else None


def _cond_dir(key: str, lang: str, m: str, d: str, seed: str):
    """(condition folder name, path); art languages: the word order present ("before" preferred)."""
    root, folder, _, _ = SIG_CONDS[key]
    base = RESULTS / root / seed / f"{lang}-{m}mb"
    for wo in (("before", "after") if "{wo}" in folder else (None,)):
        name = folder.format(d=d, m=m, wo=wo)
        if (base / name).is_dir():
            return name, base / name
    return None


def _cond_dirs(key: str, lang: str, m: str, d: str, seed: str):
    """[(condition folder name, path)]: one entry, or both word orders of an art language in ART_BOTH_ORDERS."""
    root, folder, _, _ = SIG_CONDS[key]
    if "{wo}" not in folder or lang not in ART_BOTH_ORDERS:
        found = _cond_dir(key, lang, m, d, seed)
        return [found] if found else []
    base = RESULTS / root / seed / f"{lang}-{m}mb"
    names = [folder.format(d=d, m=m, wo=wo) for wo in ("before", "after")]
    return [(n, base / n) for n in names if (base / n).is_dir()]


def _hub_repo(key: str, lang: str, m: str, d: str, seed: str, folder: str):
    """(repo, token) of the model on whichever account has it (HF_TOKEN_FPADOVANI / HF_TOKEN_FRANCESCA)."""
    wo = "before" if "-before-" in folder else "after"
    name = SIG_CONDS[key][2].format(lang=lang, lang3=lang[:3], m=m, d=d, s=seed, wo=wo)
    for account, var in (("fpadovani", "HF_TOKEN_FPADOVANI"), ("francesca9805", "HF_TOKEN_FRANCESCA")):
        token = os.environ.get(var) or os.environ.get("HF_TOKEN")
        try:
            HfApi(token=token).repo_info(f"{account}/{name}")
            return f"{account}/{name}", token
        except Exception:
            continue
    return None, None


def _items_at(cond_dir: Path, step: int, task: tuple, key, lang, m, d, seed) -> pd.DataFrame:
    """Per-pair scores of the task at checkpoint-<step>: read from <bench>_items.parquet, or (old
    evaluations) scored now with this file's scoring and saved there."""
    ckpt_dir = cond_dir / f"checkpoint-{step}"
    path = ckpt_dir / f"{task[0]}_items.parquet"
    if path.exists():
        return pd.read_parquet(path)
    repo, token = _hub_repo(key, lang, m, d, seed, cond_dir.name)
    if repo is None:
        raise RuntimeError(f"no Hub repo found for {cond_dir} (seed {seed})")
    print(f"    scoring {repo} checkpoint-{step} (no {path.name} yet)")
    if token:
        os.environ["HF_TOKEN"] = token
    lm = load_lm(repo, f"checkpoint-{step}")
    (_, df, _), = score_tasks(lm, [task])
    del lm
    free_hub_cache(repo)
    df.to_parquet(path, index=False)   # the json (old pipeline) is left as it is
    return df


def build_significance(langs, seeds, setups, conds, prefix):
    for lang in langs:
        bench = BENCHMARKS.get(lang) or LOCAL_BENCHMARKS.get(lang)
        if bench is None:
            print(f"{lang}: no benchmark configured, skipping")
            continue
        tasks = {t[0]: t for t in build_tasks(lang, bench)}
        task = tasks[SIG_BENCH.get(lang, bench["name"])]
        loss_file = _loss_file(lang)
        for m, d in setups:
            keys = [k for k in conds if SIG_CONDS[k][3] is None or (m, d) in SIG_CONDS[k][3]]
            # completeness reference: the longest baseline run of this language and setup over all seeds
            ref = max((b[1] for s in SEEDS if (c := _cond_dir("baseline", lang, m, d, s))
                       and (b := _best_checkpoint(c[1], task[0], loss_file))), default=0)
            for seed in seeds:
                print(f"\n=== {lang}  {m}mb model / {d}mb data  seed {seed}  ({task[0]})")
                cols = []   # (column name, items DataFrame)
                for key, (folder, cdir) in ((k, f) for k in keys for f in _cond_dirs(k, lang, m, d, seed)):
                    best = _best_checkpoint(cdir, task[0], loss_file)
                    if not best:
                        print(f"  {folder}: no evaluated checkpoint, skipping")
                        continue
                    step, last = best
                    if last < COMPLETE_FRAC * ref:
                        print(f"  {folder}: incomplete ({last}/{ref}), skipping")
                        continue
                    df = _items_at(cdir, step, task, key, lang, m, d, seed)
                    items = df.rename(columns={"phenomenon": "paradigm", "grammatical_logprob": "ll_good",
                                               "ungrammatical_logprob": "ll_bad"})[
                        ["paradigm", "sentence_good", "sentence_bad", "ll_good", "ll_bad", "correct"]]
                    items.to_csv(cdir / f"checkpoint-{step}" / f"{task[0]}_items.csv", index=False)
                    print(f"  {folder}: checkpoint-{step}, accuracy {items['correct'].mean():.4f}")
                    cols.append((f"{folder}-{step}", items))
                if len(cols) < 2:
                    print("  fewer than 2 conditions, no matrix")
                    continue
                # interleaved rows aligned on (paradigm, good, bad) of the first column
                keys_ = ["paradigm", "sentence_good", "sentence_bad"]
                anchor = cols[0][1][keys_].drop_duplicates()
                good, bad = anchor.rename(columns={"sentence_good": "sentence"}), anchor.rename(columns={"sentence_bad": "sentence"})
                good, bad = good[["paradigm", "sentence"]].copy(), bad[["paradigm", "sentence"]].copy()
                for name, items in cols:
                    merged = anchor.merge(items.drop_duplicates(keys_), on=keys_, how="left")
                    good[name], bad[name] = merged["ll_good"].values, merged["ll_bad"].values
                matrix = pd.concat([good, bad]).sort_index(kind="stable")   # row i good, then row i bad
                out = RESULTS / "new_tokenizers" / seed / f"{lang}-{m}mb" / f"{prefix}_{m}_{d}_{seed}.csv"
                out.parent.mkdir(parents=True, exist_ok=True)
                matrix.to_csv(out, index=False)
                print(f"  -> {out.relative_to(RESULTS.parent)}  ({len(cols)} conditions, {len(anchor)} pairs)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", help="Hub repo with checkpoint-<step> subfolders")
    p.add_argument("--seed", help="10, 455 or 3407; must match the _seed<N> of the model name")
    p.add_argument("--only_grid", action="store_true",
                   help="checkpoints without a results folder yet are evaluated only on the step grid "
                        "(every 1000 steps for 10mb NL data, 3000 for 100mb; Norwegian 3000 / 10000) "
                        "plus the last one; checkpoints that already have a folder are always completed")
    p.add_argument("--best_only", action="store_true",
                   help="evaluate only the checkpoint with the lowest validation loss (from the loss files already "
                        "in results/), e.g. to add a new benchmark quickly; run without it later for all checkpoints")
    p.add_argument("--any_model", action="store_true",
                   help="also evaluate models that are not used in the paper (older In-Domain variants, ...)")
    p.add_argument("--grid", type=int,
                   help="--only_grid: step spacing to use instead of the default, e.g. 9000 for the Norwegian "
                        "runs saved every 3000 steps")
    p.add_argument("--significance", action="store_true",
                   help="build significance matrices (and per-checkpoint <bench>_items.csv) instead of evaluating")
    p.add_argument("--langs", default="all", help="--significance: comma-separated codes (default: all)")
    p.add_argument("--seeds", default=",".join(SEEDS), help="--significance: seeds (default 10,455,3407)")
    p.add_argument("--setups", default="10:10,10:100,100:10,100:100",
                   help="--significance: model:data sizes (default all four)")
    p.add_argument("--conds", default=",".join(SIG_CONDS),
                   help=f"--significance: conditions (default all: {','.join(SIG_CONDS)})")
    p.add_argument("--prefix", default="significance_matrix_harness",
                   help="--significance: output name prefix (the old significance_matrix_bestloss_* stay untouched)")
    args = p.parse_args()
    if args.significance:
        # Hub tokens from secrets.env (KEY=value lines, optionally export-ed and quoted), unless already set
        secrets = Path(__file__).resolve().parent / "secrets.env"
        if secrets.exists():
            for line in secrets.read_text().splitlines():
                m = re.match(r'\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)', line)
                if m:
                    os.environ.setdefault(m.group(1), m.group(2).strip().strip('"').strip("'"))
        langs = [*BENCHMARKS, *LOCAL_BENCHMARKS] if args.langs == "all" else [l.strip().replace("_", "-")
                                                                            for l in args.langs.split(",")]
        conds = [c.strip() for c in args.conds.split(",")]
        unknown = [c for c in conds if c not in SIG_CONDS]
        if unknown:
            raise SystemExit(f"unknown condition(s) {unknown}; choose from {list(SIG_CONDS)}")
        build_significance(langs, [s.strip() for s in args.seeds.split(",")],
                           [tuple(x.split(":")) for x in args.setups.split(",")], conds, args.prefix)
        return
    if not (args.model and args.seed):
        p.error("--model and --seed are required (or use --significance)")

    # results/<root>/<seed>/<lang>-<m>mb/<condition>/checkpoint-<step>/, root and condition from the model name
    if not args.any_model and not used_in_paper(args.model):
        print(f"{args.model}: not a model of the paper (see PAPER_FOLDER), skipped; --any_model to evaluate it anyway")
        return
    base, lang, data_size, seed = parse_model(args.model)
    if str(args.seed) != seed:
        raise SystemExit(f"--seed {args.seed} does not match the model name {args.model} (seed {seed})")
    bench = BENCHMARKS.get(lang) or LOCAL_BENCHMARKS.get(lang)
    if bench is None:
        raise SystemExit(f"No benchmark configured for language {lang!r}; supported: {', '.join([*BENCHMARKS, *LOCAL_BENCHMARKS])}")

    files = HfApi().list_repo_files(args.model)
    ckpts = sorted({f.split("/")[0] for f in files if f.startswith("checkpoint-")}, key=lambda c: int(c.split("-")[1]))
    if args.only_grid and ckpts:
        grid = args.grid or ({"10": 3000, "100": 10000}[data_size] if lang == "nor-latn" else {"10": 1000, "100": 3000}[data_size])
        last = ckpts[-1]
        skipped = [c for c in ckpts if not (base / c).exists() and int(c.split("-")[1]) % grid and c != last]
        ckpts = [c for c in ckpts if c not in skipped]
        print(f"--only_grid: grid {grid} steps, {len(skipped)} new off-grid checkpoints skipped")
    if args.best_only:
        # the checkpoint with the lowest validation loss among those already evaluated in results/ (the one
        # compute_loss_ratio.py / plot_teaser_v2.py read); runs without any loss yet need a full evaluation first
        lf = "loss_False_None_" + ("goldfish" if lang == "eng-latn" else f"goldfish_{lang[:3]}") + ".json"
        losses = {}
        for f in base.glob(f"checkpoint-*/{lf}"):
            try:
                v = json.load(open(f))
                losses[f.parent.name] = sum(v) / len(v) if isinstance(v, list) else float(v)
            except (OSError, ValueError, ZeroDivisionError):
                pass
        if not losses:
            print(f"{args.model}: --best_only, but no {lf} in {base} yet; evaluate it without --best_only first")
            return
        best = min(losses, key=losses.get)
        if best not in ckpts:
            print(f"{args.model}: --best_only, but {best} (lowest loss) is not on the Hub; skipped")
            return
        ckpts = [best]
        print(f"--best_only: {best} (validation loss {losses[best]:.4f}, lowest of {len(losses)} evaluated)")
    print(f"{args.model}: {len(ckpts)} checkpoints -> {base}")

    tasks = build_tasks(lang, bench, verbose=True)

    val_ids, val_name = load_val_set(lang, data_size)
    loss_file = f"loss_False_None_{val_name}.json"        # same name as eval_checkpoint.py
    print(f"{lang}: validation loss on fpadovani/goldfish-{lang}-{data_size}mb-tokenized ({len(val_ids)} texts) -> {loss_file}")

    for ckpt in ckpts:
        out_dir = base / ckpt
        todo = [t for t in tasks if not (out_dir / f"{t[0]}.json").exists()]
        need_loss = not (out_dir / loss_file).exists()
        if not todo and not need_loss:
            print(f"{ckpt}: already done, skipping")
            continue
        print(f"\n=== {ckpt} ===")
        lm = load_lm(args.model, ckpt)
        # 1. validation loss, written in eval_checkpoint.py's format (list of per-batch losses)
        if need_loss:
            losses = val_loss(lm, val_ids)
            out_dir.mkdir(parents=True, exist_ok=True)
            with open(out_dir / loss_file, "w") as f:
                f.write(json.dumps(losses) + "\n")
            print(f"{ckpt}: validation loss {sum(losses) / len(losses):.4f}")
        # 2. benchmark accuracies
        out_dir.mkdir(parents=True, exist_ok=True)
        for n, df, results in score_tasks(lm, todo):
            print(f"{ckpt}: {n} overall accuracy {results['overall']:.4f}")
            df.to_parquet(out_dir / f"{n}_items.parquet", index=False)
            with open(out_dir / f"{n}.json", "w") as f:
                json.dump(results, f, indent=2)

        del lm
        free_hub_cache(args.model)   # free the downloaded checkpoint before the next one


if __name__ == "__main__":
    main()
