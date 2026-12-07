"""
compute_loss_ratio.py

Final-loss comparison of every PPT condition vs the paired no-PPT baseline, for one language, and a
cross-language ranking of one condition. Replaces MRS / Gain of compute_efficiency_new.py, which
depend on the number of NL training steps (and so on the NL data size), with a step-free ratio of
the best validation losses. Folders, conditions, benchmarks and loss files are the ones of
compute_efficiency_new.py (imported from it).

Usage:
    python compute_loss_ratio.py <lang>                    # e.g. eng, eng-latn, eng_latn
    python compute_loss_ratio.py --compare [--cond dyck]   # all languages, Shuffle-Dyck and In-Domain side by side
    python compute_loss_ratio.py --table_main_comparison   # LaTeX table, Shuffle-Dyck vs In-Domain
    options: --seeds 10,455,3407 (default: all three)   --step-multiple N   --include-incomplete

Losses averaged over seeds first, then one ratio per condition (per model size and NL data size):
  L_base = mean over the baseline's seeds of each run's lowest validation loss
  L_cond = mean over the condition's seeds of each run's lowest validation loss
  R      = L_cond / L_base          < 1: the condition reaches a lower loss than the baseline
  Loss reduction (%) = (1 - R) * 100   > 0: the condition reaches a lower loss than the baseline
  (R and the loss reduction are one value each, also in the LaTeX tables; only the Δs get a ± std)
  N      = condition seeds / baseline seeds used in the two means
  Δ      = benchmark accuracy of condition − baseline, in pp, each at its own lowest-validation-loss
           checkpoint (as compute_efficiency_new.py), (k) = seeds with both scores
A run counts only once it is complete: its last evaluated checkpoint is at least 97% of the
longest baseline run of that language and setup (an unfinished run's lowest loss is not its
final one). --include-incomplete uses every run; incomplete ones are always listed.
Conditions per setup as in compute_efficiency_new.py: In-Domain and Shuffle-Dyck in all four setups
(10/10, 10/100, 100/10, 100/100 = model size / NL data size), MP-Struct, MP-Struct-Core and the
three art-lang lexicons in 100/100 only; for the art languages only the "before" word order is kept
where a language has both (Swahili, Basque, Chinese), "after" otherwise (Japanese, Tamil).
FLORES section: the same ratio on the FLORES loss (flores_loss.json) for every condition that has it.
"""

import argparse
import os
import statistics

import compute_efficiency_new as ce

COMPLETE_FRAC = 0.97


def _best_loss(cond_dir, loss_fname):
    """(lowest loss, last evaluated step), or None if the run has no loss yet."""
    curve = ce._loss_curve(cond_dir, loss_fname)
    if not curve:
        return None
    return min(curve.values()), max(curve)


def _ratio(base_losses, cond_losses):
    """Option A: mean of the per-seed lowest losses of each side, then one ratio."""
    if not base_losses or not cond_losses:
        return None
    lb, lc = statistics.mean(base_losses), statistics.mean(cond_losses)
    return {"lb": lb, "lc": lc, "r": lc / lb,
            "nb": len(base_losses), "nc": len(cond_losses)}


# conditions whose evaluation may still be running: their unfinished runs stay out of R and the deltas (a lowest
# loss "so far" is not a final loss), but get a progress check at equal steps under "Partial runs" (and a "*")
PARTIAL_OK = {"mpb"}


STRICT_METRICS = {"mbwo"}
ACC_NOTE = {False: "Accuracy: share of correct minimal pairs over all pairs. ",
            True: "Accuracy: unweighted mean of the per-paradigm accuracies. "}   # benchmarks still being evaluated: read only at the true lowest-loss checkpoint


def _score(run_dir, metric, json_file, loss_fname):
    """"overall" of json_file at the run's lowest-validation-loss checkpoint. For STRICT_METRICS that checkpoint
    must have the file (None otherwise, so a half-evaluated run is left out instead of read at another
    checkpoint); for the others, the lowest-loss checkpoint among those that have it."""
    if metric not in STRICT_METRICS:
        return ce._score_at_best_loss(run_dir, json_file, loss_fname)
    curve = ce._loss_curve(run_dir, loss_fname)
    if not curve:
        return None
    v = ce._load_overall(os.path.join(run_dir, f"checkpoint-{min(curve, key=curve.get)}", json_file))
    return None if v is None else float(v)


def _collect(lang, m, d, seeds, conds=None, include_incomplete=False, both_orders=False):
    """Per condition instance: {"main": ratio of the seed-averaged lowest losses, "flores": same on FLORES,
    "delta": {metric: [per seed]}, "incomplete": [seed labels]}, plus the number of complete baseline
    seeds and the list of incomplete ones. both_orders: keep both word orders of an art language
    ("artu:before" and "artu:after") instead of only "before" where a language has both."""
    model_dir, loss_fname = f"{lang}-{m}mb", ce._loss_filename(lang)
    metrics = {"bench": ce.BENCHMARK_FILE.get(lang, "blimp.json"), "mb": "multiblimp.json", "posh": "posh.json",
               "mbwo": "mb_wordorder.json"}
    allowed = [k for k, _, s in ce.CONDITIONS if (s is None or (m, d) in s) and (conds is None or k in conds)]

    bl_dirs = {s: os.path.join(ce.RESULTS, "new_tokenizers", s, model_dir, f"baseline-{d}mb") for s in seeds}
    bl_best = {s: _best_loss(p, loss_fname) for s, p in bl_dirs.items()}
    ref = max((b[1] for b in bl_best.values() if b), default=0)
    complete = lambda b: b is not None and (include_incomplete or b[1] >= COMPLETE_FRAC * ref)
    bl_incomplete = [s for s, b in bl_best.items() if b and not complete(b)]

    out = {}
    base_losses = [bl_best[s][0] for s in seeds if complete(bl_best[s])]
    base_flores = []
    for s in seeds:
        if not complete(bl_best[s]):
            continue
        bl_dir = bl_dirs[s]
        bl_flores = _best_loss(bl_dir, "flores_loss.json")
        if bl_flores:
            base_flores.append(bl_flores[0])
        bl_vals = {k: _score(bl_dir, k, f, loss_fname) for k, f in metrics.items()}
        for ckey in allowed:
            for inst, cdir in ce._cond_dirs(ckey, s, model_dir, d):
                cb = _best_loss(cdir, loss_fname)
                if cb is None:
                    continue
                r = out.setdefault(inst, {"cond": [], "cond_flores": [], "delta": {k: [] for k in metrics},
                                          "incomplete": [], "partial": []})
                if not complete(cb):
                    if ckey not in PARTIAL_OK:
                        r["incomplete"].append(f"{s} ({cb[1]}/{ref})")
                        continue
                    # progress check: condition vs baseline at the condition's last evaluated step
                    cc, bc = ce._loss_curve(cdir, loss_fname), ce._loss_curve(bl_dir, loss_fname)
                    t = cb[1]
                    cmp = (f"at step {t}: {cc[t]:.3f} vs baseline {bc[t]:.3f}, ratio {cc[t] / bc[t]:.4f}"
                           if t in bc else "no baseline checkpoint at that step")
                    r["partial"].append(f"seed {s} evaluated to step {t}/{ref} ({cmp})")
                    continue
                r["cond"].append(cb[0])
                fl = _best_loss(cdir, "flores_loss.json")
                if fl:
                    r["cond_flores"].append(fl[0])
                for k, f in metrics.items():
                    v = _score(cdir, k, f, loss_fname)
                    if v is not None and bl_vals[k] is not None:
                        r["delta"][k].append((v - bl_vals[k]) * 100)
    # art languages: where a language has both word orders (Swahili, Basque, Chinese), keep only "before"
    for inst in [i for i in out if i.endswith(":after") and not both_orders]:
        if out.get(inst.replace(":after", ":before"), {}).get("cond"):
            del out[inst]
    for r in out.values():
        r["main"] = _ratio(base_losses, r["cond"])
        r["flores"] = _ratio(base_flores, r["cond_flores"])
    return out, len(base_losses), bl_incomplete


RATIO_HEAD = ["N", "L_base", "L_cond", "R", "Loss red. %"]


def _loss_red(r):
    """Loss reduction in %: (1 - R) * 100 (> 0: the condition reaches a lower loss than the baseline)."""
    return (1 - r) * 100


def _ratio_cells(v):
    if not v:
        return ["", "", "", "", ""]
    return [f"{v['nc']}/{v['nb']}", f"{v['lb']:.4f}", f"{v['lc']:.4f}", f"{v['r']:.4f}", f"{_loss_red(v['r']):.2f}"]


def report_language(lang, seeds, include_incomplete=False):
    bench = ce.BENCHMARK_FILE.get(lang, "blimp.json").replace(".json", "")
    print(f"\n{ce.LANG_NAME.get(lang, lang)} ({lang}) — seeds {', '.join(seeds)}")
    print("L_base, L_cond = lowest validation loss averaged over seeds; R = L_cond / L_base"
          " (< 1: the condition ends lower); Loss red. % = (1 - R) * 100 (> 0: lower loss than the baseline);"
          " N = condition seeds / baseline seeds;"
          f" Δ in pp at each run's lowest-loss checkpoint, (k) = seeds with both scores (benchmark: {bench})")
    cols = [("bench", "Δ BLiMP"), ("mb", "Δ MB-SVA"), ("mbwo", "Δ MB-WO")] + ([("posh", "Δ PoSH")] if lang == "eng-latn" else [])
    flores_rows, notes, partial = [], [], []
    for m, d in ce.SETUPS:
        res, n_bl, bl_inc = _collect(lang, m, d, seeds, include_incomplete=include_incomplete)
        print(f"\n{ce._setup_label(m, d)}  (baseline: {n_bl} complete seed{'s' if n_bl != 1 else ''})")
        if bl_inc:
            notes.append(f"{ce._setup_label(m, d)}: baseline seed(s) {', '.join(bl_inc)} not complete, left out")
        if not n_bl:
            continue
        if not res:
            print("  no condition results")
            continue
        rows = []
        for inst, r in res.items():
            rows.append([ce._inst_label(inst) + (" *" if r["partial"] else "")] + _ratio_cells(r["main"])
                        + [(ce._ms(r["delta"][k], ".2f", True) + f" ({len(r['delta'][k])})") if r["delta"][k] else ""
                           for k, _ in cols])
            if r["partial"]:
                partial += [f"{ce._setup_label(m, d)}, {ce._inst_label(inst)}: {p}" for p in r["partial"]]
            if r["incomplete"]:
                notes.append(f"{ce._setup_label(m, d)}, {ce._inst_label(inst)}: seed(s) "
                             f"{', '.join(r['incomplete'])} not complete (last evaluated step / baseline's), left out")
            if r["flores"]:
                flores_rows.append([ce._setup_label(m, d), ce._inst_label(inst)] + _ratio_cells(r["flores"]))
        ce._print_table(["Condition"] + RATIO_HEAD + [c for _, c in cols], rows, 26)

    print("\nFLORES (out-of-domain loss; same ratio on the seed-averaged lowest FLORES losses)")
    if flores_rows:
        ce._print_table(["Setup", "Condition"] + RATIO_HEAD, flores_rows, n_left=2)
    else:
        print("  no FLORES results")
    if partial:
        print("\n* Runs still being evaluated, left out of R and the deltas; progress at equal steps:")
        for n in dict.fromkeys(partial):
            print(f"  {n}")
    if notes and not include_incomplete:
        print("\nIncomplete runs (use --include-incomplete to use them anyway):")
        for n in notes:
            print(f"  {n}")
    print()


COMPARE_CONDS = [("dyck", "Dyck"), ("id", "ID")]   # default of --compare; --conds picks others
SHORT_NAME = {"dyck": "Dyck", "id": "ID", "mp": "MP", "mpc": "MPcore", "mpb": "MPbcc",
              "artu": "ArtUni", "artz": "ArtZipf", "artl": "ArtLog"}


def _pick(r, c):
    """Result of condition c in a _collect() output: art languages are stored per word order
    ("artu:before"), of which _collect keeps one per language."""
    if r.get(c):
        return r[c]
    return next((v for k, v in r.items() if k.startswith(c + ":")), None)


def report_compare(seeds, sort_by="dyck", include_incomplete=False):
    """Shuffle-Dyck and In-Domain side by side for every language: losses, R and benchmark deltas."""
    print(f"\n{' / '.join(f'{ce.COND_LABEL[c]} ({n})' for c, n in COMPARE_CONDS)} vs baseline, all languages"
          f" — seeds {', '.join(seeds)}")
    print(f"Sorted by R of {dict(COMPARE_CONDS)[sort_by]} (smallest first). L = lowest validation loss averaged over"
          " seeds; R = L_cond / L_base (< 1: the condition ends lower); Red = loss reduction in %, (1 - R) * 100;"
          " Δ BLiMP (each language's own benchmark)"
          ", Δ MultiBLiMP-SVA (MB-SVA) and Δ MultiBLiMP-WO (MB-WO) in pp at each run's lowest-loss checkpoint,"
          " mean ± std over (k) seeds")
    delta = lambda v, k: (ce._ms(v["delta"][k], ".2f", True) + f" ({len(v['delta'][k])})") if v and v["delta"][k] else ""
    for m, d in ce.SETUPS:
        res = []
        for lang in ce.BENCHMARK_FILE:
            r, _, _ = _collect(lang, m, d, seeds, conds=[c for c, _ in COMPARE_CONDS],
                               include_incomplete=include_incomplete)
            v = {c: _pick(r, c) if _pick(r, c) and _pick(r, c)["main"] else None for c, _ in COMPARE_CONDS}
            if any(v.values()):
                res.append((ce.LANG_NAME[lang], v))
        print(f"\n{ce._setup_label(m, d)}")
        if not res:
            print("  no results")
            continue
        res.sort(key=lambda x: (x[1][sort_by] is None, x[1][sort_by]["main"]["r"] if x[1][sort_by] else 0))
        rows = []
        for i, (name, v) in enumerate(res):
            lb = next(x["main"]["lb"] for x in v.values() if x)
            rows.append([f"{i + 1}.", name, f"{lb:.4f}"]
                        + [f"{v[c]['main']['lc']:.4f}" if v[c] else "" for c, _ in COMPARE_CONDS]
                        + [f"{v[c]['main']['r']:.4f}" if v[c] else "" for c, _ in COMPARE_CONDS]
                        + [f"{_loss_red(v[c]['main']['r']):.2f}" if v[c] else "" for c, _ in COMPARE_CONDS]
                        + [delta(v[c], k) for k in ("bench", "mb", "mbwo") for c, _ in COMPARE_CONDS])
        head = (["#", "Language", "L_base"] + [f"L_{n}" for _, n in COMPARE_CONDS] + [f"R_{n}" for _, n in COMPARE_CONDS]
                + [f"Red% {n}" for _, n in COMPARE_CONDS]
                + [f"Δ BLiMP {n}" for _, n in COMPARE_CONDS] + [f"Δ MB-SVA {n}" for _, n in COMPARE_CONDS]
                + [f"Δ MB-WO {n}" for _, n in COMPARE_CONDS])
        ce._print_table(head, rows, n_left=2)
    print()


# ── LaTeX table: Shuffle-Dyck vs In-Domain, all languages and setups ───────────

MODEL_PARAMS = {"10": "39M", "100": "135M"}
# cell colours: neutral at 0 (R = 1), red below, blue above, saturating at each metric's cap
NEU, NEG, POS = (247, 247, 247), (204, 109, 121), (114, 157, 200)
CAP_PERCENTILE = 0.9     # cap = this percentile of |value| over the whole table, per metric


def _latex_num(v, fmt, sign):
    s = f"{v:{'+' if sign else ''}{fmt}}"
    return s.replace("-", "$-$", 1) if s.startswith("-") else s


def _latex_cell(vals, fmt, sign, center, higher_better, cap):
    """mean{±std} of vals with a background colour from (mean - center) / cap, blue on the better side of
    center; empty if no values."""
    if not vals:
        return ""
    m = statistics.mean(vals)
    t = min(abs(m - center) / cap, 1.0) if cap else 0.0
    end = POS if (m >= center) == higher_better else NEG
    rgb = ",".join(str(round(n + t * (e - n))) for n, e in zip(NEU, end))
    s = f"\\cellcolor[RGB]{{{rgb}}}{_latex_num(m, fmt, sign)}"
    if len(vals) > 1:
        s += f"{{\\tiny$\\,\\pm\\,${statistics.stdev(vals):{fmt}}}}"
    return s


def report_table_main_comparison(seeds, include_incomplete=False):
    """LaTeX table: R, ΔBLiMP, ΔMultiBLiMP-SVA, ΔMultiBLiMP-WO of Shuffle-Dyck and In-Domain, every language and setup,
    languages sorted by Shuffle-Dyck R in the 135M model / 100MB data setup (most benefited first)."""
    conds = ["dyck", "id"]
    # metric -> (format, signed, neutral value, higher is better). R and the loss reduction are one value
    # each (R = mean(L_cond) / mean(L_base), as in the per-language report); the deltas are per seed
    metrics = {"r": (".3f", False, 1.0, False), "red": (".1f", False, 0.0, True),
               "bench": (".1f", True, 0.0, True), "mb": (".1f", True, 0.0, True), "mbwo": (".1f", True, 0.0, True)}
    data = {}   # (m, d, lang, cond) -> {metric: [values]}
    for m, d in ce.SETUPS:
        for lang in ce.BENCHMARK_FILE:
            res, _, _ = _collect(lang, m, d, seeds, conds=conds, include_incomplete=include_incomplete)
            for c in conds:
                r = res.get(c)
                if not r or not r["main"]:
                    continue
                R = r["main"]["r"]
                data[(m, d, lang, c)] = {"r": [R], "red": [_loss_red(R)],
                                         "bench": r["delta"]["bench"], "mb": r["delta"]["mb"],
                                         "mbwo": r["delta"]["mbwo"]}
    caps = {}
    for k, (_, _, center, _) in metrics.items():
        dev = sorted(abs(statistics.mean(v[k]) - center) for v in data.values() if v[k])
        caps[k] = dev[min(int(CAP_PERCENTILE * len(dev)), len(dev) - 1)] if dev else 0.0

    key = lambda lang: data.get(("100", "100", lang, "dyck"), {}).get("r")
    # most benefited (smallest R) first
    langs = sorted(ce.BENCHMARK_FILE, key=lambda l: (key(l) is None, statistics.mean(key(l)) if key(l) else 0))

    # one table per model size, with the 10MB and the 100MB data setups as two stacked blocks (each with a
    # title row); same language order and colour scale in all four blocks, so they can be compared
    matched = {("10", "10"), ("100", "100")}
    header = [r"& \multicolumn{2}{c}{$R$} & \multicolumn{2}{c}{Loss red. (\%)} & \multicolumn{2}{c}{$\Delta$BLiMP (pp)}"
              r" & \multicolumn{2}{c}{$\Delta$MB-SVA (pp)} & \multicolumn{2}{c}{$\Delta$MB-WO (pp)} \\",
              r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7} \cmidrule(lr){8-9} \cmidrule(lr){10-11}",
              r"Language & Dyck & ID & Dyck & ID & Dyck & ID & Dyck & ID & Dyck & ID \\", r"\midrule"]
    tables = []
    for m in dict.fromkeys(s[0] for s in ce.SETUPS):
        blocks = [(mm, d) for mm, d in ce.SETUPS if mm == m]
        out = [r"\begin{table*}[!t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
               r"\renewcommand{\arraystretch}{1.05}", r"\begin{tabular}{l cc cc cc cc cc}", r"\toprule"]
        for i, (_, d) in enumerate(blocks):
            tag = "size-matched" if (m, d) in matched else "size-mismatched"
            if i:
                out.append(r"\midrule[\heavyrulewidth]")
            out += [rf"\multicolumn{{11}}{{c}}{{\textbf{{{MODEL_PARAMS[m]} model\,/\,{d}MB data}} ({tag})}} \\",
                    r"\midrule"] + header
            for lang in langs:
                cells = [_latex_cell(data.get((m, d, lang, c), {}).get(k, []), *metrics[k], caps[k])
                         for k in metrics for c in conds]
                out.append(f"{ce.LANG_NAME[lang]} & " + " & ".join(cells) + r" \\")
        sizes = " and ".join(f"{d}MB" for _, d in blocks)
        out += [r"\bottomrule", r"\end{tabular}",
                rf"\caption{{\textbf{{{MODEL_PARAMS[m]} model}}, {sizes} of NL data (top to bottom):"
                r" Shuffle-Dyck (Dyck) vs.\ In-Domain (ID) pre-pretraining"
                r" against the no-PPT baseline. $R = \bar L_\text{cond} / \bar L_\text{base}$ of the lowest validation"
                r" losses averaged over seeds ($<1$: lower loss than the baseline); loss reduction $= (1 - R) \times 100$"
                r" ($>0$: lower loss than the baseline); $\Delta$BLiMP (each language's own"
                r" benchmark), $\Delta$MultiBLiMP-SVA (MB-SVA, subject--verb agreement) and $\Delta$MultiBLiMP-WO"
                r" (MB-WO, word order) in pp at each run's lowest-loss checkpoint, mean $\pm$ std over"
                rf" seeds. {ACC_NOTE[ce.MACRO_PARADIGMS]}Languages sorted by Dyck $R$"
                r" with the 135M model and 100MB of data, in all four setups; colours on the same scale in all four."
                r" Blank: not available; MultiBLiMP-SVA does not cover Chinese, Japanese, Indonesian, Swahili and"
                r" Norwegian.}",
                rf"\label{{tab:main_comparison_{MODEL_PARAMS[m].lower()}}}", r"\end{table*}"]
        tables.append("\n".join(out))
    print("\n\n".join(tables))


MP_VARIANTS = [("mp", "MP-Struct"), ("mpc", "MP-Struct-Core"), ("mpb", "MP-Struct-BCC")]
ART_VARIANTS = [("artu", "Artificial language, uniform lexicon"), ("artz", "Artificial language, Zipfian lexicon"),
                ("artl", "Artificial language, log-linear lexicon")]


# art languages reported as the mean of their two word orders ("before" / "after" case encoding), as in
# plot_teaser_v2.py --rows and the significance tests
ART_AVG_ORDERS = {"eus-latn", "zho-hans"}


def _avg_orders(lang, m, d, seeds, cond, include_incomplete=False):
    """{metric: [values]} of an art language averaged over its two word orders: R = mean of the two R
    (so the loss reduction is the mean of the two loss reductions); Δ lists = per-seed Δs of both orders
    pooled (mean = mean of the two seed means when both have the same seeds; ± = std over the pooled Δs).
    Falls back to the one order with results; None if neither has."""
    res, _, _ = _collect(lang, m, d, seeds, conds=[cond], include_incomplete=include_incomplete, both_orders=True)
    parts = [res[f"{cond}:{wo}"] for wo in ("before", "after") if res.get(f"{cond}:{wo}", {}).get("main")]
    if not parts:
        return None
    R = statistics.mean(p["main"]["r"] for p in parts)
    return {"r": [R], "red": [_loss_red(R)],
            **{k: [x for p in parts for x in p["delta"][k]] for k in ("bench", "mb", "mbwo")}}


def report_table_mp_variants(seeds, include_incomplete=False, variants=MP_VARIANTS, family="MP-Struct", note="",
                             label="mp_variants"):
    """Appendix: one LaTeX table per variant of a condition family (135M model / 100MB data, the only setup
    they were trained in): R, ΔBLiMP, ΔMultiBLiMP-SVA, ΔMultiBLiMP-WO per language, sorted by R (most benefited first). Colours
    as in the main comparison (blue = better than the baseline), on one scale shared by the family's tables."""
    m, d = "100", "100"
    metrics = {"r": (".3f", False, 1.0, False), "red": (".1f", False, 0.0, True),
               "bench": (".1f", True, 0.0, True), "mb": (".1f", True, 0.0, True), "mbwo": (".1f", True, 0.0, True)}
    data = {}   # (cond, lang) -> {metric: [values]}; R and the loss reduction one value each, deltas per seed
    for c, _ in variants:
        for lang in ce.BENCHMARK_FILE:
            if c.startswith("art") and lang in ART_AVG_ORDERS:
                avg = _avg_orders(lang, m, d, seeds, c, include_incomplete)
                if avg:
                    data[(c, lang)] = avg
                continue
            res, _, _ = _collect(lang, m, d, seeds, conds=[c], include_incomplete=include_incomplete)
            r = _pick(res, c)   # art languages are stored per word order
            if not r or not r["main"]:
                continue
            R = r["main"]["r"]
            data[(c, lang)] = {"r": [R], "red": [_loss_red(R)], "bench": r["delta"]["bench"],
                               "mb": r["delta"]["mb"], "mbwo": r["delta"]["mbwo"]}
    caps = {}
    for k, (_, _, center, _) in metrics.items():
        dev = sorted(abs(statistics.mean(v[k]) - center) for v in data.values() if v[k])
        caps[k] = dev[min(int(CAP_PERCENTILE * len(dev)), len(dev) - 1)] if dev else 0.0

    # one table: a block per variant (title row, header, languages sorted by R), one caption
    blocks = [(c, name, sorted((l for l in ce.BENCHMARK_FILE if (c, l) in data),
                               key=lambda l: statistics.mean(data[(c, l)]["r"]))) for c, name in variants]
    n_rows = sum(max(len(langs), 1) for _, _, langs in blocks)
    font, stretch = (r"\footnotesize", "1.05") if n_rows <= 45 else (r"\scriptsize", "1.0")   # fit one page
    out = [r"\begin{table*}[!t]", r"\centering", font, r"\setlength{\tabcolsep}{4pt}",
           rf"\renewcommand{{\arraystretch}}{{{stretch}}}", r"\begin{tabular}{l ccccc}", r"\toprule"]
    for i, (c, name, langs) in enumerate(blocks):
        if i:
            out.append(r"\midrule[\heavyrulewidth]")
        out += [rf"\multicolumn{{6}}{{c}}{{\textbf{{{name}}}}} \\", r"\midrule",
                r"Language & $R$ & Loss red. (\%) & $\Delta$BLiMP (pp) & $\Delta$MB-SVA (pp) & $\Delta$MB-WO (pp) \\", r"\midrule"]
        for lang in langs:
            cells = [_latex_cell(data[(c, lang)][k], *metrics[k], caps[k]) for k in metrics]
            out.append(f"{ce.LANG_NAME[lang]} & " + " & ".join(cells) + r" \\")
        if not langs:
            out.append(r"\multicolumn{6}{c}{no results yet} \\")
    out += [r"\bottomrule", r"\end{tabular}",
            rf"\caption{{The {family} pre-pretraining variants (one block each) against the no-PPT baseline (135M model\,/\,100MB"
            r" data). $R = \bar L_\text{cond} / \bar L_\text{base}$ of the lowest validation losses averaged over"
            r" seeds ($<1$: lower loss than the baseline); loss reduction $= (1 - R) \times 100$ ($>0$: lower loss"
            r" than the baseline); $\Delta$BLiMP (each language's own benchmark) and"
            r" $\Delta$MultiBLiMP-SVA (MB-SVA, subject--verb agreement) and $\Delta$MultiBLiMP-WO (MB-WO, word order)"
            rf" in pp at each run's lowest-loss checkpoint, mean $\pm$ std over seeds. {ACC_NOTE[ce.MACRO_PARADIGMS]}"
            r" Languages sorted by $R$ within each block, most benefited"
            rf" first; blue = better than the baseline, red = worse, on the same colour scale in all"
            rf" blocks.{note} Blank: not available (MultiBLiMP-SVA does not cover Chinese, Japanese,"
            r" Indonesian, Swahili and Norwegian).}",
            rf"\label{{tab:{label}_135m_100mb}}", r"\end{table*}"]
    print("\n".join(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("lang", nargs="?", help="e.g. eng, eng-latn, eng_latn")
    ap.add_argument("--compare", action="store_true",
                    help="all languages, Shuffle-Dyck and In-Domain side by side, ranked by R of --cond")
    ap.add_argument("--table_main_comparison", action="store_true",
                    help="LaTeX table of Shuffle-Dyck vs In-Domain for every language and setup, sorted by"
                         " Shuffle-Dyck R with the 135M model / 100MB data")
    ap.add_argument("--table_mp_variants", action="store_true",
                    help="LaTeX tables (appendix), one per MP-Struct variant (MP-Struct, -Core, -BCC), 135M model /"
                         " 100MB data, languages sorted by R")
    ap.add_argument("--table_art_lang", action="store_true",
                    help="LaTeX tables (appendix), one per artificial-language lexicon (uniform, Zipfian,"
                         " log-linear), 135M model / 100MB data, languages sorted by R")
    ap.add_argument("--conds", default="dyck,id",
                    help="conditions side by side in --compare, comma-separated from "
                         f"{','.join(SHORT_NAME)} (default: dyck,id); mp, mpc and art* exist only for 135M/100MB")
    ap.add_argument("--cond", default=None, choices=list(SHORT_NAME),
                    help="condition whose R sorts the --compare table (default: dyck)")
    ap.add_argument("--seeds", default=",".join(ce.ALL_SEEDS))
    ap.add_argument("--step-multiple", type=int, default=None,
                    help="only checkpoints whose step is a multiple of N (plus each run's last one)")
    ap.add_argument("--include-incomplete", action="store_true",
                    help="also use runs whose evaluation has not reached the end of training")
    ap.add_argument("--macro-paradigm-average", action="store_true",
                    help="accuracy = mean of the paradigm accuracies instead of the json's overall (all pairs)")
    args = ap.parse_args()
    ce.STEP_MULTIPLE = args.step_multiple
    ce.MACRO_PARADIGMS = args.macro_paradigm_average
    seeds = [s.strip() for s in args.seeds.split(",") if s.strip()]
    if args.table_main_comparison:
        report_table_main_comparison(seeds, args.include_incomplete)
    elif args.table_mp_variants:
        report_table_mp_variants(seeds, args.include_incomplete)
    elif args.table_art_lang:
        report_table_mp_variants(seeds, args.include_incomplete, ART_VARIANTS, "artificial-language",
                                 " Basque and Chinese: mean of the two case-encoding word orders (\\emph{before} and"
                                 " \\emph{after}); Swahili: \\emph{before}; Japanese and Tamil: \\emph{after}.",
                                 label="art_lang")
    elif args.compare:
        COMPARE_CONDS[:] = [(c, SHORT_NAME[c]) for c in args.conds.split(",") if c]
        bad = [c for c, _ in COMPARE_CONDS if c not in SHORT_NAME]
        if bad:
            ap.error(f"unknown condition(s) {bad}; choose from {','.join(SHORT_NAME)}")
        sort_by = args.cond or COMPARE_CONDS[0][0]
        if sort_by not in dict(COMPARE_CONDS):
            ap.error(f"--cond {sort_by} must be one of --conds")
        report_compare(seeds, sort_by, args.include_incomplete)
    elif args.lang:
        report_language(ce._resolve_lang(args.lang), seeds, args.include_incomplete)
    else:
        ap.error("give a language or --compare")
