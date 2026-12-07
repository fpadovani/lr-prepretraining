"""
compute_efficiency_new.py

Efficiency (MRS / Gain, step- and token-based) and benchmark change of every PPT condition vs
the paired no-PPT baseline, for one language, and a cross-language ranking of Shuffle-Dyck.

Usage:
    python compute_efficiency_new.py <lang>                # e.g. eng, eng-latn, eng_latn
    python compute_efficiency_new.py --compare             # all languages, Shuffle-Dyck ranked
    options: --seeds 10,455,3407 (default: all three)   --step-multiple N

<lang>: one table per model size x NL data size (10/10, 10/100, 100/10, 100/100) with
    After-In-Domain (bfdiso) and After-Shuffle-Dyck, and in 100/100 also MP-Struct,
    MP-Struct-Core and the three art-lang lexicons (one row per word order); then the FLORES
    section (In-Domain and Shuffle-Dyck, MRS/Gain on the FLORES loss curve).
--compare: per setup, the languages sorted by Shuffle-Dyck MRS_tok, with their Gain_tok.

Every comparison is per seed (condition vs baseline of the same seed, model and data size),
then averaged (mean ± std) over the seeds that reach the target:
  y1       = step of the baseline's lowest validation loss; target = that loss
  y2       = first step where the condition reaches the target, linearly interpolated
             between the two checkpoints around the crossing
  MRS      = (y1 - y2) / 500                    Gain     = 1 - (y2 + 500) / y1
  MRS_tok  = (y1 - y2)*t / P                    Gain_tok = 1 - (y2*t + P) / (y1*t)
             t = real tokens per NL step (32 x mean training-row length, cached in
             results/tokens_per_nl_step.json), P = tokens seen in the 500 PPT steps
  N        = seeds reaching the target / seeds with results (runs still being evaluated count;
             a run that has not reached the target yet counts as not reaching it)
  Δ        = condition − baseline, in pp, each at its own lowest-validation-loss checkpoint

Results folders (checkpoint-N/ holds loss_False_None_goldfish[_<lang3>].json, the benchmark
jsons and flores_loss.json):
    baseline / Shuffle-Dyck / In-Domain  results/new_tokenizers/{seed}/{lang}-{m}mb/
        baseline-{d}mb, after-shuff-dyck-{d}mb, after-in-domain-{d}mb-packed-bfdiso
    MP-Struct       results/mp_struct/{seed}/{lang}-{m}mb/after-ppt-mp-struct-{d}mb
    MP-Struct-Core  results/mp_struct_core/{seed}/{lang}-{m}mb/after-ppt-mp-struct-core-{d}mb
    Art-Lang        results/art_lang_final/{seed}/{lang}-{m}mb/after-wc-{lex}-newlex-{wo}-{d}mb-packed-bfdiso
"""

import argparse
import functools
import json
import os
import statistics

RESULTS   = "results"
ALL_SEEDS = ["10", "455", "3407"]
PPT_STEPS = 500

# Language-specific benchmark output filename
BENCHMARK_FILE = {
    "eng-latn": "blimp.json",
    "tur-latn": "turblimp.json",
    "nld-latn": "blimpnl.json",
    "jpn-jpan": "jblimp.json",
    "dan-latn": "dala_minpairs.json",   # DaLA as minimal pairs (eval_harness.py writes only this)
    "rus-cyrl": "rublimp.json",
    "hin-deva": "hindi_blimp_excl4.json",   # SynGen only, without the 4 Jain & Vaidya (2025) paradigms
    "heb-hebr": "heclim.json",
    "isl-latn": "ice_blimp_v1.json",
    "ind-latn": "lindsea.json",
    "urd-arab": "urblimp.json",
    "eus-latn": "basque_syngen.json",
    "swa-latn": "swahili_syngen.json",
    "ita-latn": "blimp_it_hf.json",
    "swe-latn": "scala_swe.json",
    "zho-hans": "zhoblimp_uid_slln.json",   # ZhoBLiMP per UID with SLLN-LP scoring (as the significance matrices)
    "tam-taml": "tamil_blimp.json",
    "nor-latn": "norwegian_blimp.json",
    "arb-arab": "arabic_blimp.json",
}

LANG_NAME = {
    "eng-latn": "English", "tur-latn": "Turkish", "nld-latn": "Dutch", "jpn-jpan": "Japanese",
    "dan-latn": "Danish", "rus-cyrl": "Russian", "hin-deva": "Hindi", "heb-hebr": "Hebrew",
    "isl-latn": "Icelandic", "ind-latn": "Indonesian", "urd-arab": "Urdu", "eus-latn": "Basque",
    "swa-latn": "Swahili", "ita-latn": "Italian", "swe-latn": "Swedish", "zho-hans": "Chinese",
    "tam-taml": "Tamil", "nor-latn": "Norwegian", "arb-arab": "Arabic",
}

# (model size, NL data size)
SETUPS = [("10", "10"), ("10", "100"), ("100", "10"), ("100", "100")]

# (key, label, setups it is reported in; None = all)
CONDITIONS = [
    ("id",   "After-In-Domain",     None),
    ("dyck", "After-Shuffle-Dyck",  None),
    ("mp",   "MP-Struct",           [("100", "100")]),
    ("mpc",  "MP-Struct-Core",      [("100", "100")]),
    ("mpb",  "MP-Struct-BCC",       [("100", "100")]),   # English, Dutch and Chinese only
    ("artu", "Art-Lang Uniform",    [("100", "100")]),
    ("artz", "Art-Lang Zipfian",    [("100", "100")]),
    ("artl", "Art-Lang Log-linear", [("100", "100")]),
]
COND_LABEL  = {k: l for k, l, _ in CONDITIONS}
ART_VARIANT = {"artu": "uniform-newlex", "artz": "zipf-newlex", "artl": "loglinear-newlex"}
FLORES_CONDS = ["id", "dyck"]

# Tokens seen in the 500 PPT steps (W&B train/num_tokens at step 500): 32 x 512 x 500 for the
# unpacked conditions; bfd packing leaves a little padding in the packed ones.
PPT_TOKENS = {"dyck": 8_192_000, "mp": 8_192_000, "mpc": 8_192_000, "mpb": 8_192_000,
              "id": 8_130_000, "artu": 8_026_000, "artz": 8_034_000, "artl": 8_026_000}

# t = real (non-padding) tokens per NL training step, per language and NL data size.
# NL training is not packed: a step holds 32 texts (bsz 16 x gradient accumulation 2), each one
# row of fpadovani/goldfish-<lang>-<d>mb-tokenized (cut at 512 tokens), so
#     t = 32 x mean over all training rows of len(input_ids)
# Computed once from the row lengths in the training parquet files and cached in TOKENS_CACHE.
NL_ROWS_PER_STEP = 32
NL_MAX_LEN       = 512
TOKENS_CACHE     = os.path.join(RESULTS, "tokens_per_nl_step.json")

STEP_MULTIPLE = None   # --step-multiple


@functools.lru_cache(maxsize=None)
def _tokens_per_nl_step(lang, data_size):
    try:
        with open(TOKENS_CACHE) as f:
            cache = json.load(f)
    except (OSError, ValueError):
        cache = {}
    key = f"{lang}-{data_size}mb"
    if key not in cache:
        import shutil, tempfile
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
        from huggingface_hub import HfApi, hf_hub_download
        repo = f"fpadovani/goldfish-{key}-tokenized"
        tmp = tempfile.mkdtemp(prefix="tokcount_", dir=os.path.expanduser("~/.cache"))
        try:   # one parquet file at a time, removed right after reading its row lengths
            files = [f for f in HfApi().list_repo_files(repo, repo_type="dataset")
                     if f.startswith("data/train-") and f.endswith(".parquet")]
            n_rows = n_tok = 0
            for f in files:
                path = hf_hub_download(repo, f, repo_type="dataset", local_dir=tmp)
                col = pq.read_table(path, columns=["input_ids"])["input_ids"]
                lengths = pc.min_element_wise(pc.list_value_length(col), NL_MAX_LEN)
                n_rows += len(lengths)
                n_tok += pc.sum(lengths).as_py()
                os.remove(path)
        except Exception as e:
            print(f"  (tokens per NL step for {key} unavailable: {type(e).__name__}; token metrics left empty)")
            return None
        finally:   # also on Ctrl-C
            shutil.rmtree(tmp, ignore_errors=True)
        if not n_rows:
            return None
        cache[key] = {"t": NL_ROWS_PER_STEP * n_tok / n_rows, "rows": n_rows, "mean_tokens_per_row": n_tok / n_rows}
        os.makedirs(os.path.dirname(TOKENS_CACHE), exist_ok=True)
        with open(TOKENS_CACHE, "w") as f:
            json.dump(dict(sorted(cache.items())), f, indent=1)
    return cache[key]["t"]


# ── Loading ───────────────────────────────────────────────────────────────────

def _loss_filename(lang):
    suffix = "" if lang == "eng-latn" else "_" + lang[:3]
    return f"loss_False_None_goldfish{suffix}.json"


@functools.lru_cache(maxsize=None)
@functools.lru_cache(maxsize=None)   # result files do not change within a run: read each one once
def _load_loss(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            d = json.load(f)
        return statistics.mean(d) if isinstance(d, list) else float(d)
    except Exception:
        return None


def _ckpt_names(cond_dir):
    """checkpoint-* subfolders, restricted to STEP_MULTIPLE (plus the last one) when set."""
    ckpts = sorted((c for c in os.listdir(cond_dir) if c.startswith("checkpoint-")),
                   key=lambda c: int(c.split("-")[1]))
    if STEP_MULTIPLE and ckpts:
        last = ckpts[-1]
        ckpts = [c for c in ckpts if int(c.split("-")[1]) % STEP_MULTIPLE == 0]
        if last not in ckpts:
            ckpts.append(last)
    return ckpts


def _loss_curve(cond_dir, loss_fname):
    if not os.path.isdir(cond_dir):
        return {}
    curve = {}
    for ckpt in _ckpt_names(cond_dir):
        loss = _load_loss(os.path.join(cond_dir, ckpt, loss_fname))
        if loss is not None:
            curve[int(ckpt.split("-")[1])] = loss
    return dict(sorted(curve.items()))


MACRO_PARADIGMS = False   # True: accuracy = mean of the per-paradigm accuracies instead of "overall" (all pairs)


@functools.lru_cache(maxsize=None)
def _load_overall(path):
    """The accuracy of a benchmark result file, or None (missing or unreadable): its "overall" entry (share of
    correct pairs over all pairs), or with MACRO_PARADIGMS the unweighted mean of its paradigm accuracies."""
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            d = json.load(f)
        if not MACRO_PARADIGMS:
            return d.get("overall")
        accs = [v for k, v in d.items() if k != "overall" and isinstance(v, (int, float))]
        return sum(accs) / len(accs) if accs else None
    except Exception:
        return None


def _score_at_best_loss(cond_dir, json_file, loss_fname):
    """"overall" of json_file at the run's lowest-validation-loss checkpoint that has it."""
    if not os.path.isdir(cond_dir):
        return None
    best = None   # (loss, score)
    for ckpt in _ckpt_names(cond_dir):
        path = os.path.join(cond_dir, ckpt, json_file)
        loss = _load_loss(os.path.join(cond_dir, ckpt, loss_fname))
        if loss is None:
            continue
        score = _load_overall(path)
        if score is not None and (best is None or loss < best[0]):
            best = (loss, float(score))
    return best[1] if best else None


def _cond_dirs(ckey, seed, model_dir, d):
    """[(instance, dir)] of one condition; art-lang instances carry the word order."""
    nt = os.path.join(RESULTS, "new_tokenizers", seed, model_dir)
    if ckey == "dyck":
        return [("dyck", os.path.join(nt, f"after-shuff-dyck-{d}mb"))]
    if ckey == "id":
        return [("id", os.path.join(nt, f"after-in-domain-{d}mb-packed-bfdiso"))]
    if ckey == "mp":
        return [("mp", os.path.join(RESULTS, "mp_struct", seed, model_dir, f"after-ppt-mp-struct-{d}mb"))]
    if ckey == "mpc":
        return [("mpc", os.path.join(RESULTS, "mp_struct_core", seed, model_dir, f"after-ppt-mp-struct-core-{d}mb"))]
    if ckey == "mpb":
        return [("mpb", os.path.join(RESULTS, "mp_struct_bcc", seed, model_dir, f"after-ppt-mp-struct-bcc-{d}mb"))]
    return [(f"{ckey}:{wo}", os.path.join(RESULTS, "art_lang_final", seed, model_dir,
                                         f"after-wc-{ART_VARIANT[ckey]}-{wo}-{d}mb-packed-bfdiso"))
            for wo in ("before", "after")]


def _inst_label(inst):
    ckey, _, wo = inst.partition(":")
    return COND_LABEL[ckey] + (f" ({wo})" if wo else "")


# ── Efficiency ────────────────────────────────────────────────────────────────

def _interpolate_step(curve, target):
    steps = sorted(curve)
    for i, step in enumerate(steps):
        if curve[step] <= target:
            if i == 0:
                return float(step)
            prev = steps[i - 1]
            frac = (curve[prev] - target) / (curve[prev] - curve[step])
            return prev + frac * (step - prev)
    return None


def _efficiency(bl_curve, curve, t, P):
    """{MRS, Gain, MRS_tok, Gain_tok} (Gain in %), or None if the target is never reached."""
    if not bl_curve or not curve:
        return None
    y1 = min(bl_curve, key=bl_curve.get)
    y2 = _interpolate_step(curve, bl_curve[y1])
    if y2 is None:
        return None
    return {"mrs": (y1 - y2) / PPT_STEPS,
            "gain": (1 - (y2 + PPT_STEPS) / y1) * 100,
            "mrs_tok": (y1 - y2) * t / P if t else None,
            "gain_tok": (1 - (y2 * t + P) / (y1 * t)) * 100 if t else None}


def _collect(lang, m, d, seeds, conds=None):
    """Per condition instance: {"main": [per-seed efficiency or None], "delta": {metric: [..]},
    "flores": [per-seed FLORES efficiency or None]}. Seeds without a baseline are skipped."""
    model_dir, loss_fname = f"{lang}-{m}mb", _loss_filename(lang)
    metrics = {"bench": BENCHMARK_FILE.get(lang, "blimp.json"), "mb": "multiblimp.json", "posh": "posh.json"}
    allowed = [k for k, _, s in CONDITIONS if (s is None or (m, d) in s) and (conds is None or k in conds)]
    t = None
    out, n_bl = {}, 0
    for seed in seeds:
        bl_dir = os.path.join(RESULTS, "new_tokenizers", seed, model_dir, f"baseline-{d}mb")
        bl_curve = _loss_curve(bl_dir, loss_fname)
        if not bl_curve:
            continue
        n_bl += 1
        bl_flores = _loss_curve(bl_dir, "flores_loss.json")
        bl_vals = {k: _score_at_best_loss(bl_dir, f, loss_fname) for k, f in metrics.items()}
        for ckey in allowed:
            for inst, cdir in _cond_dirs(ckey, seed, model_dir, d):
                curve = _loss_curve(cdir, loss_fname)
                if not curve:
                    continue
                if t is None:
                    t = _tokens_per_nl_step(lang, d)
                r = out.setdefault(inst, {"main": [], "delta": {k: [] for k in metrics}, "flores": []})
                r["main"].append(_efficiency(bl_curve, curve, t, PPT_TOKENS[ckey]))
                for k, f in metrics.items():
                    v = _score_at_best_loss(cdir, f, loss_fname)
                    if v is not None and bl_vals[k] is not None:
                        r["delta"][k].append((v - bl_vals[k]) * 100)
                if ckey in FLORES_CONDS and bl_flores:
                    fl = _loss_curve(cdir, "flores_loss.json")
                    if fl:
                        r["flores"].append(_efficiency(bl_flores, fl, t, PPT_TOKENS[ckey]))
    return out, n_bl


# ── Formatting ────────────────────────────────────────────────────────────────

def _ms(vals, fmt, sign=False, unit=""):
    vals = [v for v in vals if v is not None]
    if not vals:
        return ""
    f = ("+" if sign else "") + fmt
    s = f"{statistics.mean(vals):{f}}"
    if len(vals) > 1:
        s += f"±{statistics.stdev(vals):{fmt}}"
    return s + unit


def _n(effs):
    return f"{sum(e is not None for e in effs)}/{len(effs)}"


def _eff_cells(effs):
    ok = [e for e in effs if e]
    return [_n(effs),
            _ms([e["mrs"] for e in ok], ".2f"),
            _ms([e["gain"] for e in ok], ".1f", True, "%"),
            _ms([e["mrs_tok"] for e in ok], ".2f"),
            _ms([e["gain_tok"] for e in ok], ".1f", True, "%")]


def _print_table(head, rows, first_w=None, n_left=1):
    w = [max(len(str(r[i])) for r in [head] + rows) for i in range(len(head))]
    if first_w:
        w[0] = max(w[0], first_w)
    line = lambda r: "  " + "  ".join(str(c).ljust(w[i]) if i < n_left else str(c).rjust(w[i]) for i, c in enumerate(r))
    print(line(head))
    print("  " + "─" * (sum(w) + 2 * (len(w) - 1)))
    for r in rows:
        print(line(r))


def _setup_label(m, d):
    return f"{m}mb model / {d}mb data"


# ── Reports ───────────────────────────────────────────────────────────────────

def report_language(lang, seeds):
    bench = BENCHMARK_FILE.get(lang, "blimp.json").replace(".json", "")
    print(f"\n{LANG_NAME.get(lang, lang)} ({lang}) — seeds {', '.join(seeds)}")
    print(f"N = seeds reaching the baseline's lowest loss / seeds with results; mean ± std over those seeds;"
          f" Δ in pp at each run's lowest-loss checkpoint, (k) = seeds with both scores (benchmark: {bench})")
    cols = [("bench", "Δ BLiMP"), ("mb", "Δ MultiBLiMP")] + ([("posh", "Δ PoSH")] if lang == "eng-latn" else [])
    flores_rows = []
    for m, d in SETUPS:
        res, n_bl = _collect(lang, m, d, seeds)
        print(f"\n{_setup_label(m, d)}  (baseline: {n_bl} seed{'s' if n_bl != 1 else ''})")
        if not n_bl:
            continue
        if not res:
            print("  no condition results")
            continue
        rows = []
        for inst, r in res.items():
            rows.append([_inst_label(inst)] + _eff_cells(r["main"])
                        + [(_ms(r["delta"][k], ".2f", True) + f" ({len(r['delta'][k])})") if r["delta"][k] else ""
                           for k, _ in cols])
            if r["flores"]:
                flores_rows.append([_setup_label(m, d), _inst_label(inst)] + _eff_cells(r["flores"]))
        _print_table(["Condition", "N", "MRS", "Gain", "MRS_tok", "Gain_tok"] + [c for _, c in cols], rows, 26)

    print("\nFLORES (out-of-domain loss; y1 = baseline's lowest FLORES loss)")
    if flores_rows:
        _print_table(["Setup", "Condition", "N", "MRS", "Gain", "MRS_tok", "Gain_tok"], flores_rows, n_left=2)
    else:
        print("  no FLORES results")
    print()


def report_compare(seeds):
    print(f"\nAfter-Shuffle-Dyck vs baseline, all languages — seeds {', '.join(seeds)}")
    print("Sorted by MRS_tok; N = seeds reaching the baseline's lowest loss / seeds with results;"
          " languages that never reach it at the bottom")
    for m, d in SETUPS:
        res = []
        for lang in BENCHMARK_FILE:
            r, _ = _collect(lang, m, d, seeds, conds=["dyck"])
            if "dyck" in r:
                effs = r["dyck"]["main"]
                ok = [e for e in effs if e and e["mrs_tok"] is not None]
                mean = lambda k: statistics.mean(e[k] for e in ok) if ok else None
                res.append((LANG_NAME[lang], _n(effs), mean("mrs_tok"), mean("gain_tok")))
        print(f"\n{_setup_label(m, d)}")
        if not res:
            print("  no results")
            continue
        res.sort(key=lambda x: (x[2] is None, -(x[2] or 0)))
        rows = [[f"{i + 1}.", name, n, f"{mrs:.2f}" if mrs is not None else "—",
                 f"{gain:+.1f}%" if gain is not None else "—"]
                for i, (name, n, mrs, gain) in enumerate(res)]
        _print_table(["#", "Language", "N", "MRS_tok", "Gain_tok"], rows, n_left=2)
    print()


def _resolve_lang(s):
    s = s.replace("_", "-").lower()
    hits = [l for l in BENCHMARK_FILE if l == s or l[:3] == s[:3]]
    if len(hits) != 1:
        raise SystemExit(f"unknown language {s!r}; one of: {', '.join(BENCHMARK_FILE)}")
    return hits[0]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("lang", nargs="?", help="e.g. eng, eng-latn, eng_latn")
    ap.add_argument("--compare", action="store_true", help="rank all languages by Shuffle-Dyck MRS_tok / Gain_tok")
    ap.add_argument("--seeds", default=",".join(ALL_SEEDS))
    ap.add_argument("--step-multiple", type=int, default=None,
                    help="only checkpoints whose step is a multiple of N (plus each run's last one)")
    args = ap.parse_args()
    STEP_MULTIPLE = args.step_multiple
    seeds = [s.strip() for s in args.seeds.split(",") if s.strip()]
    if args.compare:
        report_compare(seeds)
    elif args.lang:
        report_language(_resolve_lang(args.lang), seeds)
    else:
        ap.error("give a language or --compare")
