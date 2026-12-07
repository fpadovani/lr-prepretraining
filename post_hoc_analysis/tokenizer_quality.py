"""
tokenizer_quality.py — does tokenizer quality explain which languages benefit from pretraining?

1. For every language, measure its Goldfish tokenizer on FLORES dev + devtest (2,009 sentences with
   the SAME content in every language, so differences come from the tokenizer, not from the text):
     fertility    = tokens per word (words = whitespace-separated; not defined for Chinese and
                    Japanese, which do not separate words with spaces)        -> lower is better
     compression  = characters per token                                     -> higher is better
2. Take each language's efficiency of a pretraining condition (default Shuffle-Dyck, 100mb model /
   100mb data) from compute_efficiency_new.py: MRS and MRS_tok, mean over the seeds that reach the
   baseline's lowest loss.
3. Correlate each tokenizer metric with MRS and MRS_tok across languages (Spearman and Pearson).
   If better tokenization helps, expect fertility to correlate NEGATIVELY and compression
   POSITIVELY with MRS.

Usage:
    python post_hoc_analysis/tokenizer_quality.py
    python post_hoc_analysis/tokenizer_quality.py --cond id --model_size 100 --data_size 100
Writes results/tokenizer_quality/tokenizer_quality_<cond>_<m>_<d>.csv and a scatter plot (.png).
Needs access to the gated facebook/flores dataset (HF_TOKEN_FPADOVANI from secrets.env).
"""

import argparse
import os
import sys

import datasets
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import compute_efficiency_new as ce   # noqa: E402  (same MRS / MRS_tok as the paper tables)

SEEDS = ["10", "455", "3407"]
NO_SPACES = {"zho-hans", "jpn-jpan"}          # no whitespace between words: fertility undefined
FLORES_CODE = {
    "arb-arab": "arb_Arab", "dan-latn": "dan_Latn", "eng-latn": "eng_Latn", "eus-latn": "eus_Latn",
    "heb-hebr": "heb_Hebr", "hin-deva": "hin_Deva", "ind-latn": "ind_Latn", "isl-latn": "isl_Latn",
    "ita-latn": "ita_Latn", "jpn-jpan": "jpn_Jpan", "nld-latn": "nld_Latn", "nor-latn": "nob_Latn",
    "rus-cyrl": "rus_Cyrl", "swa-latn": "swh_Latn", "swe-latn": "swe_Latn", "tam-taml": "tam_Taml",
    "tur-latn": "tur_Latn", "urd-arab": "urd_Arab", "zho-hans": "zho_Hans",
}


# ── 1. tokenizer metrics ──────────────────────────────────────────────────────

def flores_sentences(lang):
    code = FLORES_CODE[lang]
    dev = datasets.load_dataset("facebook/flores", code, split="dev")["sentence"]
    devtest = datasets.load_dataset("facebook/flores", code, split="devtest")["sentence"]
    return list(dev) + list(devtest)


def tokenizer_metrics(lang, size):
    tokenizer = AutoTokenizer.from_pretrained(f"goldfish-models/{lang.replace('-', '_')}_{size}mb", use_fast=False)
    sentences = flores_sentences(lang)
    n_tokens = sum(len(tokenizer(s, add_special_tokens=False)["input_ids"]) for s in sentences)
    n_words = sum(len(s.split()) for s in sentences)
    n_chars = sum(len(s) for s in sentences)
    return {
        "fertility":   np.nan if lang in NO_SPACES else n_tokens / n_words,
        "compression": n_chars / n_tokens,
        "tokens_per_sentence": n_tokens / len(sentences),
    }


# ── 2. efficiency of the pretraining condition ────────────────────────────────

def efficiency(lang, cond, m, d):
    """Mean MRS and MRS_tok over the seeds that reach the baseline's lowest loss, and N."""
    res, _ = ce._collect(lang, m, d, SEEDS, conds=[cond])
    runs = [e for inst, r in res.items() if inst.split(":")[0] == cond for e in r["main"]]
    reached = [e for e in runs if e]
    return {
        "MRS":     np.mean([e["mrs"] for e in reached]) if reached else np.nan,
        "MRS_tok": np.mean([e["mrs_tok"] for e in reached]) if reached else np.nan,
        "N":       f"{len(reached)}/{len(runs)}",
    }


# ── 3. correlations ───────────────────────────────────────────────────────────

def correlate(table, metric, target):
    ok = table[[metric, target]].dropna()
    rho, p_rho = spearmanr(ok[metric], ok[target])
    r, p_r = pearsonr(ok[metric], ok[target])
    return {"metric": metric, "vs": target, "n_languages": len(ok),
            "spearman_rho": rho, "spearman_p": p_rho, "pearson_r": r, "pearson_p": p_r}


def scatter(table, out_png, cond):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), constrained_layout=True)
    for ax, metric, better in zip(axes, ["fertility", "compression"], ["lower is better", "higher is better"]):
        ok = table[[metric, "MRS_tok"]].dropna()
        ax.scatter(ok[metric], ok["MRS_tok"], color="#2166ac", s=28)
        for lang, row in ok.iterrows():
            ax.annotate(lang[:3], (row[metric], row["MRS_tok"]), xytext=(3, 3), textcoords="offset points", fontsize=8)
        rho = spearmanr(ok[metric], ok["MRS_tok"])[0]
        ax.set_xlabel(f"{metric} ({better})")
        ax.set_ylabel(f"MRS_tok ({cond})")
        ax.set_title(f"Spearman rho = {rho:+.2f}  (n = {len(ok)})", fontsize=10)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.savefig(out_png, dpi=200)


def main(cond, m, d, out_dir):
    rows = {}
    for lang in FLORES_CODE:
        print(f"{lang} ...", flush=True)
        rows[lang] = {**tokenizer_metrics(lang, m), **efficiency(lang, cond, m, d)}
    table = pd.DataFrame(rows).T
    for c in ["fertility", "compression", "tokens_per_sentence", "MRS", "MRS_tok"]:
        table[c] = table[c].astype(float)
    table = table.sort_values("MRS_tok", ascending=False)

    print(f"\nTokenizer metrics on FLORES ({m}mb tokenizers) and {cond} efficiency ({m}mb model / {d}mb data)")
    print(table.round(3).to_string())

    corr = pd.DataFrame([correlate(table, metric, target)
                         for metric in ["fertility", "compression"] for target in ["MRS", "MRS_tok"]])
    print("\nCorrelations across languages (expected if tokenization matters: fertility < 0, compression > 0)")
    print(corr.round(3).to_string(index=False))

    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, f"tokenizer_quality_{cond}_{m}_{d}")
    table.to_csv(stem + ".csv")
    corr.to_csv(stem + "_correlations.csv", index=False)
    scatter(table, stem + ".png", cond)
    print(f"\n-> {stem}.csv, {stem}_correlations.csv, {stem}.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", default="dyck", help="dyck, id, mp, mpc, artu, artz, artl")
    ap.add_argument("--model_size", default="100")
    ap.add_argument("--data_size", default="100")
    ap.add_argument("--out_dir", default="results/tokenizer_quality")
    a = ap.parse_args()
    main(a.cond, a.model_size, a.data_size, a.out_dir)
