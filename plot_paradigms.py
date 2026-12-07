"""Per-paradigm effect of pre-pretraining vs. the baseline (135M model, 100MB data).

Each run is scored at its lowest-validation-loss checkpoint; Δ = acc(PPT) − acc(baseline) per seed.
One dot per condition at the mean Δ over seeds: filled = same sign in all seeds, hollow = seeds disagree.
Baseline accuracy (mean over seeds) on the right.
With --per-seed, no aggregation: one small dot per (condition, seed) at that seed's Δ, coloured by condition
(rows are still ordered, and --min-consistent still filters, by the seed-aggregated values).

    python plot_paradigms.py --langs rus-cyrl,swe-latn,tur-latn
    python plot_paradigms.py --langs eng-latn --conds dyck
    python plot_paradigms.py --langs rus-cyrl --min-consistent 5 --row-h 0.1
    python plot_paradigms.py --langs rus-cyrl,swe-latn,tur-latn --per-seed     # -> paradigms_{lang}_seeds*.png
"""

import argparse
import csv
import glob
import json
import os
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

RESULTS, OUT_DIR = "results", "results/plots"
SEEDS = ["10", "455", "3407"]

BENCHMARK_FILE = {
    "eng-latn": "blimp.json", "zho-hans": "zhoblimp_uid_slln.json", "nld-latn": "blimpnl.json",
    "tur-latn": "turblimp.json", "jpn-jpan": "jblimp.json", "rus-cyrl": "rublimp.json",
    "isl-latn": "ice_blimp_v1.json", "dan-latn": "dala_minpairs.json", "ita-latn": "blimp_it_hf.json",
    "hin-deva": "hindi_blimp_excl4.json", "urd-arab": "urblimp.json", "eus-latn": "basque_syngen.json",
    "swa-latn": "swahili_syngen.json", "swe-latn": "scala_swe.json", "heb-hebr": "heclim.json",
    "tam-taml": "tamil_blimp.json", "arb-arab": "arabic_blimp.json", "ind-latn": "lindsea.json",
    "nor-latn": "norwegian_blimp.json",
}
CONDITIONS = {"dyck": "k-Shuffle-Dyck", "mp": "MP-STRUCT", "mpc": "MP-STRUCT-CORE",
              "artu": "Uniform", "artz": "Zipfian", "artl": "Log-linear"}
ART_LEXICON = {"artu": "uniform", "artz": "zipf", "artl": "loglinear"}
# same colours as the teaser plots (MATRIX_CONDS / ROW_CONDS in plot_teaser_v2.py): keep the two in sync
COND_COLORS = {"dyck": "#6fa3e0", "mp": "#2f72c4", "mpc": "#2a9d6a",
               "artu": "#9b1d20", "artz": "#dcae1d", "artl": "#e8771a"}
GRID = "#dcdcdc"
# paper sizes (inches) and the font sizes they appear at in the PDF (supervisor's guideline: 6-8 pt, title 10)
COL_W, PAGE_W = 3.25, 6.875
FS_TICK, FS_LABEL = 6, 7

# abbreviations for long (RuBLiMP) paradigm names: S–P = subject–predicate, Q = quantifier, attr. = attractor
PHRASES = [("subj_predicate_agreement", "S–P_agr"), ("floating_quantifier", "float_Q"),
           ("change_", ""), ("add_", ""), ("_to_", "_→_")]
WORDS = {"agreement": "agr.", "agr": "agr.", "declension": "decl.", "conjugation": "conj.", "conj": "conj.",
         "genitive": "gen.", "gen": "gen.", "nominalization": "nominal.", "negative": "neg.",
         "indefinite": "indef.", "pronoun": "pron.", "transitive": "trans.", "attractor": "(attr.)",
         "object": "obj.", "iobject": "ind. obj.", "subject": "subj.", "aspect": "asp.",
         "prefixes": "prefix", "adposition": "adpos.", "government": "gov.", "imperative": "imp.",
         "duration": "durative", "repetition": "iterative", "number": "num.", "gender": "gend.",
         "person": "pers.", "acc": "acc.", "ins": "ins.", "has": "w/", "dep": "dep.", "np": "NP"}

MUTED = "#94928b"
plt.rcParams.update({
    "font.family": "Lato" if "Lato" in {f.name for f in font_manager.fontManager.ttflist} else "DejaVu Sans",
    "pdf.fonttype": 42, "axes.edgecolor": MUTED, "axes.labelcolor": "#55544f", "xtick.color": "#55544f",
    "ytick.color": "#1d1d1b"})


def run_dir(cond, seed, lang):
    model = f"{lang}-100mb"
    if cond == "baseline":
        return f"{RESULTS}/new_tokenizers/{seed}/{model}/baseline-100mb"
    if cond == "dyck":
        return f"{RESULTS}/new_tokenizers/{seed}/{model}/after-shuff-dyck-100mb"
    if cond == "mp":
        return f"{RESULTS}/mp_struct/{seed}/{model}/after-ppt-mp-struct-100mb"
    if cond == "mpc":
        return f"{RESULTS}/mp_struct_core/{seed}/{model}/after-ppt-mp-struct-core-100mb"
    # artificial languages: where both word orders exist, keep "before" (as compute_loss_ratio.py)
    hits = sorted(glob.glob(f"{RESULTS}/art_lang_final/{seed}/{model}/"
                            f"after-wc-{ART_LEXICON[cond]}-newlex-*-100mb-packed-bfdiso"))
    hits = [h for h in hits if "-newlex-before-" in h] if len(hits) > 1 else hits
    return hits[0] if hits else None


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def best_scores(path, lang):
    """{paradigm: accuracy %} at the lowest-validation-loss checkpoint that has the benchmark."""
    loss_file = "loss_False_None_goldfish" + ("" if lang == "eng-latn" else f"_{lang[:3]}") + ".json"
    best = None
    for ck in glob.glob(f"{path}/checkpoint-*") if path else []:
        loss, bench = read_json(f"{ck}/{loss_file}"), read_json(f"{ck}/{BENCHMARK_FILE[lang]}")
        if loss is not None and bench is not None:
            loss = statistics.mean(loss) if isinstance(loss, list) else float(loss)
            if best is None or loss < best[0]:
                best = (loss, bench)
    return {k: float(v) * 100 for k, v in best[1].items()} if best else None


def sd(xs):
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def collect(lang, conds):
    """Rows {paradigm, base, base_sd, <cond>: (mean Δ, sd Δ, consistent, n seeds)}; 'overall' first."""
    runs = {(c, s): best_scores(run_dir(c, s, lang), lang) for c in ["baseline", *conds] for s in SEEDS}
    runs = {k: v for k, v in runs.items() if v}
    missing = [k for k in ((c, s) for c in ["baseline", *conds] for s in SEEDS) if k not in runs]
    if missing:
        print(f"  missing runs (left out): {missing}")
    seeds = [s for s in SEEDS if ("baseline", s) in runs]
    if not seeds:
        raise SystemExit(f"{lang}: no baseline results")
    paradigms = ["overall"] + [p for p in runs[("baseline", seeds[0])] if p != "overall"]
    rows = []
    for p in paradigms:
        base = [runs[("baseline", s)][p] for s in seeds]
        row = {"paradigm": p, "base": statistics.mean(base), "base_sd": sd(base), "seeds": {}}
        for c in conds:
            d = [runs[(c, s)][p] - runs[("baseline", s)][p] for s in seeds if (c, s) in runs]
            if d:
                row["seeds"][c] = d
                row[c] = (statistics.mean(d), sd(d), len(d) > 1 and (all(x > 0 for x in d) or all(x < 0 for x in d)),
                          len(d))
        rows.append(row)
    return rows


def write_csv(rows, conds, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["paradigm", "baseline_mean", "baseline_sd"] +
                   [f"{CONDITIONS[c]}_{x}" for c in conds for x in ("delta_mean", "delta_sd", "consistent", "n")])
        for r in rows:
            cells = [r["paradigm"], f"{r['base']:.2f}", f"{r['base_sd']:.2f}"]
            for c in conds:
                m, s, ok, n = r.get(c, (None, None, None, 0))
                cells += ["" if m is None else f"{m:.2f}", "" if s is None else f"{s:.2f}", ok, n]
            w.writerow(cells)
    print(f"  wrote {path}")


def short(p):
    for a, b in PHRASES:
        p = p.replace(a, b)
    return " ".join(WORDS.get(w, w) for w in p.split("_") if w)


def plot(rows, conds, stem, ncols=1, width=None, color="#2f4b7c", row_h=0.115, per_seed=False):
    per = -(-len(rows) // ncols)                      # rows per panel
    if per_seed:
        xs = [x for r in rows for d in r["seeds"].values() for x in d]
    else:
        xs = [r[c][0] for r in rows for c in conds if c in r]
    xlim = (min(min(xs), 0) - 2, max(max(xs), 0) + 2)
    # The page is exactly the paper width (constrained layout, no tight crop), so the PDF goes into LaTeX
    # unscaled and FS_* are the real font sizes. The height adds room for the x label (and the legend).
    width = width or (COL_W if ncols == 1 else PAGE_W)
    height = 0.45 + (0.3 if per_seed else 0) + per * row_h
    fig, axes = plt.subplots(1, ncols, figsize=(width, height), squeeze=False, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.05)
    for i, ax in enumerate(axes[0]):
        chunk = rows[i * per:(i + 1) * per]
        ys = [per - 1 - j for j in range(len(chunk))]  # top-aligned across panels
        for r, y in zip(chunk, ys):
            for c in conds:
                if per_seed and c in r["seeds"]:
                    ax.scatter(r["seeds"][c], [y] * len(r["seeds"][c]), s=3, color=COND_COLORS[c],
                               linewidths=0, zorder=3)
                elif not per_seed and c in r:
                    m, _, ok, _ = r[c]
                    ax.scatter(m, y, s=9, color=color if ok else "white", edgecolors=color, linewidths=0.6,
                               alpha=0.85 if ok else 0.9, zorder=3)
            ax.text(1.015, y, f"{r['base']:.0f}", transform=ax.get_yaxis_transform(), va="center",
                    fontsize=FS_TICK, color=MUTED)
        ax.text(1.015, per - 0.45, "base", transform=ax.get_yaxis_transform(), va="bottom", fontsize=FS_TICK,
                color=MUTED)
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.6, per - 0.4)
        ax.set_yticks(ys, [short(r["paradigm"]) for r in chunk], fontsize=FS_TICK)
        ax.tick_params(axis="y", length=0, pad=1.5)
        ax.tick_params(axis="x", labelsize=FS_TICK, length=2, width=0.5, pad=1.5)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_linewidth(0.5)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, linewidth=0.3, zorder=0)
        ax.set_xlabel("Δ accuracy (PPT − Base)", fontsize=FS_LABEL, labelpad=1.5)
    if per_seed:
        handles = [plt.Line2D([], [], ls="", marker="o", ms=3, mew=0, color=COND_COLORS[c], label=CONDITIONS[c])
                   for c in conds]
        fig.legend(handles=handles, loc="outside upper center", ncol=min(len(conds), 3), fontsize=FS_TICK,
                   frameon=False, handletextpad=0.1, columnspacing=0.8, borderaxespad=0)
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT_DIR}/{stem}.{ext}", dpi=220, facecolor="white")
    plt.close(fig)
    print(f"  wrote {OUT_DIR}/{stem}.pdf/.png")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--langs", default="rus-cyrl,swe-latn,tur-latn", help="comma-separated language codes")
    p.add_argument("--conds", default=",".join(CONDITIONS), help=f"subset of {','.join(CONDITIONS)}")
    p.add_argument("--sort", choices=["effect", "name"], default="effect",
                   help="rows by mean Δ (most helped on top) or alphabetically")
    p.add_argument("--min-consistent", type=int, default=0,
                   help="keep only paradigms with at least k conditions consistent across seeds")
    p.add_argument("--ncols", type=int, default=1, help="split the rows into side-by-side panels")
    p.add_argument("--width", type=float, help="figure width in inches (default 3.25 = one column; 6.875 = full page with --ncols >= 2)")
    p.add_argument("--row-h", type=float, help="inches per paradigm row (default 0.115, with --per-seed 0.15)")
    p.add_argument("--color", default="#2f4b7c")
    p.add_argument("--per-seed", action="store_true",
                   help="one dot per (condition, seed), coloured by condition, instead of the mean over seeds")
    args = p.parse_args()

    conds = [c.strip() for c in args.conds.split(",")]
    if unknown := [c for c in conds if c not in CONDITIONS]:
        raise SystemExit(f"unknown condition(s) {unknown}; choose from {list(CONDITIONS)}")
    suffix = "" if conds == list(CONDITIONS) else "_" + "-".join(conds)
    os.makedirs(OUT_DIR, exist_ok=True)

    for lang in args.langs.split(","):
        print(f"{lang}:")
        rows = collect(lang, conds)
        overall, rows = rows[0], rows[1:]
        if args.sort == "name":
            rows.sort(key=lambda r: r["paradigm"].lower())
        else:
            rows.sort(key=lambda r: -statistics.mean(r[c][0] for c in conds if c in r))
        write_csv([overall] + rows, conds, f"{OUT_DIR}/paradigms_{lang}{suffix}.csv")
        k = args.min_consistent
        if k:
            rows = [r for r in rows if sum(r[c][2] for c in conds if c in r) >= k]
        kind = "seeds" if args.per_seed else "dot"
        plot(rows, conds, f"paradigms_{lang}_{kind}{suffix}" + (f"_top{k}" if k else ""),
             args.ncols, args.width, args.color, args.row_h or (0.15 if args.per_seed else 0.115), args.per_seed)


if __name__ == "__main__":
    main()
