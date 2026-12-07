"""
significance_table.py — LaTeX table (one column) of the Shuffle-Dyck vs baseline Wilcoxon results
of significance_test.py, for one model size / data size.

Per language: number of minimal pairs, Δ margin = mean over items of the seed-averaged
log P(good) - log P(bad) of Shuffle-Dyck minus that of the baseline, seeds where Shuffle-Dyck has
the larger mean margin, Holm-corrected p. Rows: green = robust gain for Shuffle-Dyck,
red = robust loss (significant and all seeds agree).

Usage:
    python post_hoc_analysis/significance_table.py                       # 100mb model, 100mb data
    python post_hoc_analysis/significance_table.py --model 10 --data 100
Writes results/significance_tests/table_dyck_vs_baseline_<m>_<d>.tex (needs booktabs and
\\usepackage[table]{xcolor} in the preamble).
"""

import argparse
import os

import pandas as pd

LANG_NAME = {
    "arb-arab": "Arabic", "dan-latn": "Danish", "eng-latn": "English", "eus-latn": "Basque",
    "heb-hebr": "Hebrew", "hin-deva": "Hindi", "ind-latn": "Indonesian", "isl-latn": "Icelandic",
    "ita-latn": "Italian", "jpn-jpan": "Japanese", "nld-latn": "Dutch", "nor-latn": "Norwegian",
    "rus-cyrl": "Russian", "swa-latn": "Swahili", "swe-latn": "Swedish", "tam-taml": "Tamil",
    "tur-latn": "Turkish", "urd-arab": "Urdu", "zho-hans": "Chinese",
}


def _p(p):
    return r"$<$.001" if p < 0.001 else f"{p:.3f}".lstrip("0") if p < 1 else "1"


def main(csv, model, data, out):
    d = pd.read_csv(csv)
    dyck, base = f"after-shuff-dyck-{data}mb", f"baseline-{data}mb"
    d = d[(d.model_size == model) & (d.data_size == data)
          & d.cond_a.isin([dyck, base]) & d.cond_b.isin([dyck, base])]
    rows = []
    for _, r in d.iterrows():
        sign = 1 if r.cond_a == dyck else -1          # orient everything as Dyck - baseline
        delta = sign * (r.mean_score_a - r.mean_score_b)
        seed_diffs = [sign * float(x.split(":")[1]) for x in r.seed_diffs.split(";")]
        rows.append(dict(lang=LANG_NAME.get(r.lang, r.lang), pairs=int(r.n_pairs), delta=delta,
                         wins=sum(v > 0 for v in seed_diffs), n=int(r.n_seeds),
                         p=r.p_corrected, sig=bool(r.significant), robust=bool(r.robust)))
    rows.sort(key=lambda x: x["lang"])

    lines = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{5pt}",
             r"\begin{tabular}{lrrcr}", r"\toprule",
             r"Language & Pairs & $\Delta$ margin & Seeds & $p_{\text{corr}}$ \\", r"\midrule"]
    for x in rows:
        color = (r"\rowcolor{green!15}" if x["delta"] > 0 else r"\rowcolor{red!15}") if x["robust"] else ""
        delta = f"{x['delta']:+.3f}".replace("-", "$-$")
        if x["robust"]:
            delta = rf"\textbf{{{delta}}}"
        lines.append(f"{color}{x['lang']} & {x['pairs']:,} & {delta} & {x['wins']}/{x['n']} & {_p(x['p'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              rf"\caption{{Shuffle-Dyck vs.\ baseline on BLiMP-style benchmarks ({model}MB model, {data}MB data). "
              r"$\Delta$ margin: change in $\log P(\text{good}) - \log P(\text{bad})$, averaged over seeds; "
              r"Seeds: seeds where Shuffle-Dyck is better; $p_{\text{corr}}$: Wilcoxon, Holm-corrected. "
              r"Green/red: robust gain/loss.}",
              rf"\label{{tab:sig_dyck_{model}_{data}}}", r"\end{table}"]
    tex = "\n".join(lines) + "\n"
    out = out or os.path.join(os.path.dirname(csv), f"table_dyck_vs_baseline_{model}_{data}.tex")
    with open(out, "w") as f:
        f.write(tex)
    print(tex)
    print(f"% {len(rows)} languages -> {out}")


# ── All conditions vs baseline: one row per language, one column per condition ────────────────────

# condition folder (without the step) -> column header; order of the columns
COND_COLS = [
    (r"after-shuff-dyck-{d}mb$", "Dyck"),
    (r"after-ppt-mp-struct-{d}mb$", "MP"),
    (r"after-ppt-mp-struct-core-{d}mb$", "MP-Core"),
    # "avg": mean of both word orders (Basque, Chinese), see significance_test.average_word_orders
    (r"after-wc-uniform-newlex-(before|after|avg)-{m}mb-packed-bfdiso$", "Unif."),
    (r"after-wc-zipf-newlex-(before|after|avg)-{m}mb-packed-bfdiso$", "Zipf."),
    (r"after-wc-loglinear-newlex-(before|after|avg)-{m}mb-packed-bfdiso$", "Log-lin."),
]


def main_all(csv, model, data, out):
    """languages x conditions: Δ margin of each condition vs the baseline, coloured by the test outcome."""
    import re
    d = pd.read_csv(csv)
    d = d[(d.model_size == model) & (d.data_size == data)]
    base = f"baseline-{data}mb"
    cols = [(re.compile(p.format(d=data, m=model)), h) for p, h in COND_COLS]
    cells, pairs = {}, {}   # (lang, header) -> dict; lang -> n pairs
    for _, r in d.iterrows():
        if base not in (r.cond_a, r.cond_b):
            continue
        cond, sign = (r.cond_a, 1) if r.cond_b == base else (r.cond_b, -1)   # orient as condition - baseline
        head = next((h for rx, h in cols if rx.fullmatch(cond)), None)
        if head is None:
            continue
        seed_diffs = [sign * float(x.split(":")[1]) for x in r.seed_diffs.split(";")]
        lang = LANG_NAME.get(r.lang, r.lang)
        cells[(lang, head)] = dict(delta=sign * (r.mean_score_a - r.mean_score_b), p=r.p_corrected,
                                   sig=bool(r.significant), robust=bool(r.robust),
                                   wins=sum(v > 0 for v in seed_diffs), n=int(r.n_seeds))
        pairs[lang] = int(r.n_pairs)
    heads = [h for _, h in COND_COLS if any(k[1] == h for k in cells)]
    langs = sorted(pairs)   # alphabetical

    def triple(c):
        """Δm, S, p_corr of one condition; Δm shaded and bold for a robust gain/loss."""
        if c is None:
            return "& &"
        v = f"{c['delta']:+.3f}".replace("-", "$-$")
        if c["robust"]:
            v = (r"\cellcolor{green!18}" if c["delta"] > 0 else r"\cellcolor{red!18}") + rf"\textbf{{{v}}}"
        return f"{v} & {c['wins']}/{c['n']} & {_p(c['p'])}"

    spec = "l" + "".join("rcr" for _ in heads)
    top = " & ".join(rf"\multicolumn{{3}}{{c}}{{{h}}}" for h in heads)
    rules = " ".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(heads)))
    sub = " & ".join(r"$\Delta m$ & $S$ & $p_{\text{corr}}$" for _ in heads)
    lines = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{2.5pt}",
             r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{" + spec + "}", r"\toprule",
             r" & " + top + r" \\", rules, r"Language & " + sub + r" \\", r"\midrule"]
    for l in langs:
        lines.append(f"{l} & " + " & ".join(triple(cells.get((l, h))) for h in heads) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}",
              rf"\caption{{Each pre-pretraining condition vs.\ the baseline on the language's BLiMP-style benchmark "
              rf"({model}MB model, {data}MB data). $\Delta m$: change in "
              r"$\log P(\text{good}) - \log P(\text{bad})$, averaged over items and seeds; $S$: seeds in which the "
              r"condition is better than the baseline; $p_{\text{corr}}$: Wilcoxon signed-rank test, Holm-corrected "
              r"over the conditions of the language. Green/red: robust gain/loss (significant and the same "
              r"direction in all seeds). Dyck: $k$-Shuffle-Dyck; MP, MP-Core: MP-STRUCT and MP-STRUCT-CORE; Unif., Zipf., Log-lin.: artificial "
              r"languages (Basque and Chinese: per-item mean of the two case-encoding word orders).}",
              rf"\label{{tab:sig_all_{model}_{data}}}", r"\end{table*}"]
    tex = "\n".join(lines) + "\n"
    out = out or os.path.join(os.path.dirname(csv), f"table_all_vs_baseline_{model}_{data}.tex")
    with open(out, "w") as f:
        f.write(tex)
    print(tex)
    print(f"% {len(langs)} languages x {len(heads)} conditions -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/significance_tests/"
                                     "significance_results_vs_baseline_significance_matrix_harness.csv",
                    help="output of significance_test.py --vs-baseline")
    ap.add_argument("--model", type=int, default=100)
    ap.add_argument("--data", type=int, default=100)
    ap.add_argument("--out", default=None)
    ap.add_argument("--all-conditions", action="store_true",
                    help="table of every condition vs the baseline (languages x conditions), from the output of "
                         "significance_test.py --vs-baseline -> table_all_vs_baseline_<m>_<d>.tex")
    a = ap.parse_args()
    (main_all if a.all_conditions else main)(a.csv, a.model, a.data, a.out)
