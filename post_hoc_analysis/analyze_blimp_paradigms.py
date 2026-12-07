"""
Analyze BLiMP paradigm-level differences between models pre-pretrained on
shuffle-dyck vs. Dp (in-domain natural language), for all available languages.

Existing functionality: text-based analysis (default)
Plot functionality (--plot flag):
  1. Overall mono-BLiMP accuracy evolution across training checkpoints
     (3 lines: baseline, after-shuff-dyck-ckpt500, after-Dp-ckpt500)
  2. Per-paradigm evolution in a 3-panel stacked figure (one panel per condition)
     For English: long-dependency paradigms only.
     For other languages: all available paradigms.

New functionality (--nl_longdep flag):
  Finds the best checkpoint (by overall accuracy) for each of the three
  conditions (baseline, shuff-dyck, Dp) on BLiMP-NL, then prints/saves a
  table of scores restricted to long-distance dependency phenomena
  (Wh-Movement, Wh-Movement Restrictions, Relativization, Topicalization,
  Parasitic Gaps, Crossing Dependencies, Extraposition) at those checkpoints.

Usage:
    python analyze_blimp_paradigms.py [--threshold 0.02] [--results_dir results]
    python analyze_blimp_paradigms.py --plot [--lang eng-latn] [--size 100mb]
                                             [--results_dir results] [--out_dir figures]
    python analyze_blimp_paradigms.py --nl_longdep [--size 100mb]
                                             [--results_dir results] [--out_csv nl_longdep.csv]
"""

import argparse
import colorsys
import csv
import json
import os
import statistics

import matplotlib.pyplot as plt
import numpy as np

# ── Language → mono-BLiMP filename ───────────────────────────────────────────

MONO_BLIMP = {
    "eng-latn": "blimp.json",
    "dan-latn": "dala.json",
    "eus-latn": "basque_syngen.json",
    "heb-hebr": "heclim.json",
    "hin-deva": "hindi_blimp.json",
    "ita-latn": "blimp_it.json",
    "jpn-jpan": "jblimp.json",
    "nld-latn": "blimpnl.json",
    "swe-latn": "scala_swe.json",
    "rus-cyrl": "rublimp.json",
    "tur-latn": "turblimp.json",
    "ind-latn": "lindsea.json",
    "isl-latn": "ice_blimp.json",
    "swa-latn": "swahili_syngen.json",
    "urd-arab": "urblimp.json",
    "zho-hans": "sling.json",
}

LANG_LABEL = {
    "eng-latn": "English",
    "dan-latn": "Danish",
    "eus-latn": "Basque",
    "heb-hebr": "Hebrew",
    "hin-deva": "Hindi",
    "ita-latn": "Italian",
    "jpn-jpan": "Japanese",
    "nld-latn": "Dutch",
    "swe-latn": "Swedish",
    "rus-cyrl": "Russian",
    "tur-latn": "Turkish",
    "ind-latn": "Indonesian",
    "isl-latn": "Icelandic",
    "swa-latn": "Swahili",
    "urd-arab": "Urdu",
    "zho-hans": "Chinese",
}

# ── English BLiMP grouped into 11 macro-categories ────────────────────────────

ENG_BLIMP_GROUPS = {
    "anaphor_agreement": [
        "anaphor_gender_agreement", "anaphor_number_agreement",
    ],
    "argument_structure": [
        "animate_subject_passive", "animate_subject_trans", "causative",
        "drop_argument", "inchoative", "intransitive", "passive_1", "passive_2",
        "transitive",
    ],
    "binding": [
        "principle_A_c_command", "principle_A_case_1", "principle_A_case_2",
        "principle_A_domain_1", "principle_A_domain_2", "principle_A_domain_3",
        "principle_A_reconstruction",
    ],
    "control_raising": [
        "existential_there_object_raising", "existential_there_subject_raising",
        "expletive_it_object_raising", "tough_vs_raising_1", "tough_vs_raising_2",
    ],
    "det_noun_agreement": [
        "determiner_noun_agreement_1", "determiner_noun_agreement_2",
        "determiner_noun_agreement_irregular_1", "determiner_noun_agreement_irregular_2",
        "determiner_noun_agreement_with_adj_2",
        "determiner_noun_agreement_with_adj_irregular_1",
        "determiner_noun_agreement_with_adj_irregular_2",
        "determiner_noun_agreement_with_adjective_1",
    ],
    "ellipsis": [
        "ellipsis_n_bar_1", "ellipsis_n_bar_2",
    ],
    "filler_gap": [
        "wh_island", "wh_questions_object_gap", "wh_questions_subject_gap",
        "wh_questions_subject_gap_long_distance", "wh_vs_that_no_gap",
        "wh_vs_that_no_gap_long_distance", "wh_vs_that_with_gap",
        "wh_vs_that_with_gap_long_distance",
    ],
    "irregular_forms": [
        "irregular_past_participle_adjectives", "irregular_past_participle_verbs",
        "irregular_plural_subject_verb_agreement_1",
        "irregular_plural_subject_verb_agreement_2",
        "regular_plural_subject_verb_agreement_1",
        "regular_plural_subject_verb_agreement_2",
    ],
    "island_effects": [
        "adjunct_island", "complex_NP_island",
        "coordinate_structure_constraint_complex_left_branch",
        "coordinate_structure_constraint_object_extraction",
        "left_branch_island_echo_question", "left_branch_island_simple_question",
        "sentential_subject_island",
    ],
    "NPI_licensing": [
        "matrix_question_npi_licensor_present", "npi_present_1", "npi_present_2",
        "only_npi_licensor_present", "only_npi_scope",
        "sentential_negation_npi_licensor_present", "sentential_negation_npi_scope",
    ],
    "quantifiers": [
        "existential_there_quantifiers_1", "existential_there_quantifiers_2",
        "superlative_quantifiers_1", "superlative_quantifiers_2",
    ],
    "subj_verb_agreement": [
        "distractor_agreement_relational_noun",
        "distractor_agreement_relative_clause",
    ],
}

# ── Condition colours and labels ──────────────────────────────────────────────

COND_COLORS = {
    "baseline":                  "#4878d0",
    "after-shuff-dyck-ckpt500":  "#ee854a",
    "after-Dp-ckpt500":          "#6acc65",
}
COND_LABELS = {
    "baseline":                  "Baseline",
    "after-shuff-dyck-ckpt500":  "After Shuff-Dyck (500)",
    "after-Dp-ckpt500":          "After Dp (500)",
}

# ── Existing text-analysis constants ─────────────────────────────────────────

BLIMP_GROUPS = {
    "Anaphor Agreement": [
        "anaphor_gender_agreement", "anaphor_number_agreement",
    ],
    "Argument Structure": [
        "animate_subject_passive", "animate_subject_trans", "causative",
        "drop_argument", "inchoative", "intransitive", "passive_1", "passive_2",
        "transitive",
    ],
    "Binding": [
        "principle_A_c_command", "principle_A_case_1", "principle_A_case_2",
        "principle_A_domain_1", "principle_A_domain_2", "principle_A_domain_3",
        "principle_A_reconstruction",
    ],
    "Control / Raising": [
        "existential_there_object_raising", "existential_there_subject_raising",
        "expletive_it_object_raising", "tough_vs_raising_1", "tough_vs_raising_2",
    ],
    "Det-Noun Agreement": [
        "determiner_noun_agreement_1", "determiner_noun_agreement_2",
        "determiner_noun_agreement_irregular_1", "determiner_noun_agreement_irregular_2",
        "determiner_noun_agreement_with_adj_2",
        "determiner_noun_agreement_with_adj_irregular_1",
        "determiner_noun_agreement_with_adj_irregular_2",
        "determiner_noun_agreement_with_adjective_1",
    ],
    "Ellipsis": [
        "ellipsis_n_bar_1", "ellipsis_n_bar_2",
    ],
    "Filler-Gap / Wh": [
        "wh_island", "wh_questions_object_gap", "wh_questions_subject_gap",
        "wh_questions_subject_gap_long_distance",
        "wh_vs_that_no_gap", "wh_vs_that_no_gap_long_distance",
        "wh_vs_that_with_gap", "wh_vs_that_with_gap_long_distance",
    ],
    "Irregular Forms": [
        "irregular_past_participle_adjectives", "irregular_past_participle_verbs",
        "irregular_plural_subject_verb_agreement_1",
        "irregular_plural_subject_verb_agreement_2",
        "regular_plural_subject_verb_agreement_1",
        "regular_plural_subject_verb_agreement_2",
    ],
    "Island Effects": [
        "adjunct_island", "complex_NP_island",
        "coordinate_structure_constraint_complex_left_branch",
        "coordinate_structure_constraint_object_extraction",
        "left_branch_island_echo_question", "left_branch_island_simple_question",
        "sentential_subject_island",
    ],
    "NPI Licensing": [
        "existential_there_quantifiers_1", "existential_there_quantifiers_2",
        "matrix_question_npi_licensor_present",
        "npi_present_1", "npi_present_2",
        "only_npi_licensor_present", "only_npi_scope",
        "sentential_negation_npi_licensor_present", "sentential_negation_npi_scope",
        "superlative_quantifiers_1", "superlative_quantifiers_2",
    ],
    "Subject-Verb Agreement": [
        "distractor_agreement_relational_noun", "distractor_agreement_relative_clause",
    ],
}

PARADIGM_TO_GROUP = {p: g for g, ps in BLIMP_GROUPS.items() for p in ps}

PPT_CHECKPOINTS = [500, 1000, 2000, 4000]

# ── Dutch long-distance dependency phenomena ─────────────────────────────────
# Phenomena requiring filler-gap / movement dependencies tracked across
# intervening structure (see Table 1, BLiMP-NL paper).

NL_LONG_DEP_PHENOMENA = [
    "wh_movement",
    "wh_movement_restrictions",
    "relativization",
    "topicalization",
    "parasitic_gaps",
    "crossing_dependencies",
    "extraposition",
]

# Human-readable labels including the BLiMP-NL phenomenon number
NL_PHEN_LABELS = {
    "wh_movement":              "Wh-Movement (11)",
    "wh_movement_restrictions": "Wh-Movement Restrictions (12)",
    "relativization":           "Relativization (13)",
    "topicalization":           "Topicalization (14)",
    "parasitic_gaps":           "Parasitic Gaps (15)",
    "crossing_dependencies":    "Crossing Dependencies (21)",
    "extraposition":            "Extraposition (22)",
}

# ── English BLiMP paradigm key sets for highlighting ─────────────────────────
_ENG_FILLER_GAP_KEYS = {
    "wh_questions_object_gap",
    "wh_questions_subject_gap",
    "wh_questions_subject_gap_long_distance",
    "wh_vs_that_no_gap",
    "wh_vs_that_no_gap_long_distance",
    "wh_vs_that_with_gap",
    "wh_vs_that_with_gap_long_distance",
}
_ENG_ISLAND_KEYS = {
    "adjunct_island",
    "complex_NP_island",
    "coordinate_structure_constraint_complex_left_branch",
    "coordinate_structure_constraint_object_extraction",
    "left_branch_island_echo_question",
    "left_branch_island_simple_question",
    "sentential_subject_island",
    "wh_island",
}
_ENG_BOLD_KEYS = _ENG_FILLER_GAP_KEYS | _ENG_ISLAND_KEYS

_ENG_CONTROL_RAISING_KEYS = {
    "existential_there_object_raising",
    "existential_there_subject_raising",
    "expletive_it_object_raising",
    "tough_vs_raising_1",
    "tough_vs_raising_2",
}
_ENG_NPI_KEYS = {
    "matrix_question_npi_licensor_present",
    "npi_present_1",
    "npi_present_2",
    "only_npi_licensor_present",
    "only_npi_scope",
    "sentential_negation_npi_licensor_present",
    "sentential_negation_npi_scope",
}
_ENG_SVA_KEYS = {
    "distractor_agreement_relational_noun",
    "distractor_agreement_relative_clause",
    "irregular_plural_subject_verb_agreement_1",
    "irregular_plural_subject_verb_agreement_2",
    "regular_plural_subject_verb_agreement_1",
    "regular_plural_subject_verb_agreement_2",
}
_ENG_RED_KEYS = _ENG_CONTROL_RAISING_KEYS | _ENG_NPI_KEYS | _ENG_SVA_KEYS

# Condition display order and labels for the new results layout
_ALL_SEEDS     = ["3407", "10", "455"]
_COND_ORDER    = ["baseline", "shuff-dyck", "in-domain"]
_COND_LABELS   = {"baseline": "Baseline", "shuff-dyck": "Shuff-Dyck", "in-domain": "In-Domain"}


def match_long_dep_paradigms(available_keys, phenomena=NL_LONG_DEP_PHENOMENA):
    """
    Match phenomenon slugs against actual paradigm/subphenomenon keys found
    in the loaded JSON, using prefix matching (since each phenomenon can
    contain multiple numbered sub-paradigms, e.g. 'wh_movement_1', 'wh_movement_2').
    Prints anything that did not match, so naming mismatches can be caught early.
    """
    matched = {}
    for phen in phenomena:
        hits = [k for k in available_keys if k == phen or k.startswith(phen + "_")]
        if hits:
            matched[phen] = sorted(hits)
        else:
            print(f"  [warn] no paradigm keys matched phenomenon '{phen}'")
    return matched


# ── Helpers for new results layout ───────────────────────────────────────────

def _ms(values):
    """Return (mean, std) from non-None values; std=None when only 1 value."""
    vals = [v for v in values if v is not None]
    if not vals:
        return None, None
    if len(vals) == 1:
        return vals[0], None
    return statistics.mean(vals), statistics.stdev(vals)


def _fv(mean, std):
    """Format accuracy as 'XX.X%' or 'XX.X±Y.Y%'."""
    if mean is None:
        return "n/a"
    m = mean * 100
    if std is None:
        return f"{m:.1f}%"
    return f"{m:.1f}±{std*100:.1f}%"


def _fd(mean, std):
    """Format delta ([−1,1] range) as '+X.Xpp' or '+X.X±Y.Ypp'."""
    if mean is None:
        return "n/a"
    prefix = "+" if mean >= 0 else ""
    m = mean * 100
    if std is None:
        return f"{prefix}{m:.1f}pp"
    return f"{prefix}{m:.1f}±{std*100:.1f}pp"


def _best_checkpoint_scores(cond_dir, filename):
    """Return (step, scores_dict) for checkpoint with highest overall accuracy, or None."""
    series = load_all_checkpoints(cond_dir, filename)
    if not series:
        return None
    return max(series, key=lambda x: x[1].get("overall", -1))


def _collect_seed(seed_root, lang, model_size, data_size, filename):
    """
    For one seed root, collect best-checkpoint scores per condition.
    Returns {cond_key: (step, scores_dict)} for available conditions.
    model_size / data_size should already include the 'mb' suffix (e.g. "100mb").
    """
    lang_dir = os.path.join(seed_root, f"{lang}-{model_size}")
    if not os.path.isdir(lang_dir):
        return {}
    cond_folders = {
        "baseline":   f"baseline-{data_size}",
        "shuff-dyck": f"after-shuff-dyck-{data_size}",
        "in-domain":  f"after-in-domain-{data_size}",
    }
    result = {}
    for key, folder in cond_folders.items():
        best = _best_checkpoint_scores(os.path.join(lang_dir, folder), filename)
        if best is not None:
            result[key] = best  # (step, scores_dict)
    return result


# ── Shared helpers ────────────────────────────────────────────────────────────

def final_checkpoint_dir(condition_dir):
    ckpts = [
        d for d in os.listdir(condition_dir)
        if d.startswith("checkpoint-") and os.path.isdir(os.path.join(condition_dir, d))
    ]
    if not ckpts:
        return None
    ckpts.sort(key=lambda x: int(x.split("-")[1]))
    return os.path.join(condition_dir, ckpts[-1])


def load_blimp(condition_dir, filename="blimp.json"):
    final = final_checkpoint_dir(condition_dir)
    if final is None:
        return None
    blimp_path = os.path.join(final, filename)
    if not os.path.exists(blimp_path):
        return None
    with open(blimp_path) as f:
        return json.load(f)


def load_all_checkpoints(condition_dir, filename):
    """Return sorted list of (training_step, scores_dict) for every checkpoint."""
    if not os.path.isdir(condition_dir):
        return []
    ckpts = sorted(
        [d for d in os.listdir(condition_dir)
         if d.startswith("checkpoint-") and os.path.isdir(os.path.join(condition_dir, d))],
        key=lambda x: int(x.split("-")[1]),
    )
    result = []
    for ckpt in ckpts:
        step = int(ckpt.split("-")[1])
        path = os.path.join(condition_dir, ckpt, filename)
        if os.path.exists(path):
            with open(path) as f:
                result.append((step, json.load(f)))
    return result


def avg_scores(scores_list):
    if not scores_list:
        return {}
    paradigms = [k for k in scores_list[0] if k != "overall"]
    return {p: statistics.mean(d[p] for d in scores_list if p in d) for p in paradigms}


def collect_condition_scores(lang_dir, condition_prefix, filename="blimp.json"):
    results = []
    for ckpt in PPT_CHECKPOINTS:
        cond_dir = os.path.join(lang_dir, f"{condition_prefix}{ckpt}")
        if not os.path.isdir(cond_dir):
            continue
        scores = load_blimp(cond_dir, filename)
        if scores:
            results.append((ckpt, scores))
    return results


# ── Plot 1: overall accuracy evolution ───────────────────────────────────────

def plot_overall_accuracy(lang_dir, lang_label, size, filename, out_dir):
    conditions = ["baseline", "after-shuff-dyck-ckpt500", "after-Dp-ckpt500"]

    fig, ax = plt.subplots(figsize=(10, 5))
    any_data = False
    all_accs = []

    for cond in conditions:
        cond_dir = os.path.join(lang_dir, cond)
        series = load_all_checkpoints(cond_dir, filename)
        pairs = [(s, sc["overall"]) for s, sc in series if "overall" in sc]
        if not pairs:
            continue
        steps, accs = zip(*pairs)
        pct = [a * 100 for a in accs]
        all_accs.extend(pct)
        ax.plot(
            steps, pct,
            label=COND_LABELS[cond],
            color=COND_COLORS[cond],
            linewidth=2, marker="o", markersize=3,
        )
        any_data = True

    if not any_data:
        plt.close()
        print(f"  [skip] no overall data for {lang_label} {size}")
        return

    ax.set_ylim(50, max(all_accs) + 5)
    ax.set_xlabel("Training step", fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title(
        f"Overall mono-BLiMP accuracy — {lang_label} ({size})",
        fontsize=14, fontweight="normal",
    )
    ax.legend(fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()

    os.makedirs(out_dir, exist_ok=True)
    slug = lang_label.lower()
    for ext in ("pdf", "png"):
        out = os.path.join(out_dir, f"blimp_overall_{slug}_{size}.{ext}")
        plt.savefig(out, bbox_inches="tight", dpi=150 if ext == "png" else None)
        print(f"  Saved: {out}")
    plt.close()


# ── Plot 2: per-group evolution (stacked 3-panel) ─────────────────────────────

def _aggregate_by_group(series, groups):
    """
    Convert raw (step, {paradigm: acc}) series into (step, {group: mean_acc}).
    """
    result = []
    for step, sc in series:
        group_scores = {}
        for grp, paradigms in groups.items():
            vals = [sc[p] for p in paradigms if p in sc]
            if vals:
                group_scores[grp] = sum(vals) / len(vals)
        result.append((step, group_scores))
    return result


def _final_value(series, name):
    """Return the value of `name` at the last checkpoint in series, or None."""
    for _, sc in reversed(series):
        if name in sc:
            return sc[name]
    return None


def plot_long_dep_paradigms(lang_dir, lang_code, lang_label, size, filename, out_dir):
    conditions = ["baseline", "after-shuff-dyck-ckpt500", "after-Dp-ckpt500"]

    raw_series = {
        cond: load_all_checkpoints(os.path.join(lang_dir, cond), filename)
        for cond in conditions
    }

    if not any(raw_series.values()):
        print(f"  [skip] no data for {lang_label} {size}")
        return

    # For English: group into 11 macro-categories and average within each group.
    # For other languages: one line per paradigm (few enough to stay readable).
    if lang_code == "eng-latn":
        groups = ENG_BLIMP_GROUPS
        agg = {cond: _aggregate_by_group(s, groups) for cond, s in raw_series.items()}
        line_names = list(groups.keys())
        # HLS palette: hues 0 → 0.85 (red → purple), L=0.60, S=0.65
        # gives salmon, orange, gold, yellow-green, green, teal, cyan-blue, blue, indigo, purple
        n_grp = len(line_names)
        raw_colors = [
            colorsys.hls_to_rgb(i / n_grp * 0.85, 0.60, 0.65)
            for i in range(n_grp)
        ]
        line_color = dict(zip(line_names, raw_colors))
        line_ls    = {n: "-" for n in line_names}
        title_suffix = "BLiMP paradigm groups"
        tag = "groups"
    else:
        available = set()
        for cond in conditions:
            for _, sc in raw_series[cond]:
                available.update(k for k in sc if k != "overall")
            if available:
                break
        line_names = sorted(available)
        agg = raw_series
        n_p = len(line_names)
        raw_colors = [
            colorsys.hls_to_rgb(i / n_p * 0.85, 0.60, 0.65)
            for i in range(n_p)
        ]
        line_color = dict(zip(line_names, raw_colors))
        line_ls    = {p: "-" for p in line_names}
        title_suffix = "All paradigms"
        tag = "paradigms"

    if not line_names:
        print(f"  [skip] no paradigms found for {lang_label}")
        return

    # Flag paradigms where shuff-dyck final accuracy > baseline final + 4pp
    THRESHOLD = 0.04
    flagged = set()
    for name in line_names:
        bl_final   = _final_value(agg["baseline"], name)
        sdyk_final = _final_value(agg["after-shuff-dyck-ckpt500"], name)
        if bl_final is not None and sdyk_final is not None:
            if sdyk_final - bl_final > THRESHOLD:
                flagged.add(name)

    if flagged:
        print(f"  Flagged (shuff-dyck final > baseline final + {THRESHOLD*100:.0f}pp): "
              f"{', '.join(sorted(flagged))}")

    fig, axes = plt.subplots(3, 1, figsize=(11, 12), sharex=True, sharey=True)
    fig.suptitle(
        f"{title_suffix} — {lang_label} ({size})",
        fontsize=14, fontweight="normal", y=1.01,
    )

    legend_handles = {}

    for ax, cond in zip(axes, conditions):
        series = agg[cond]
        if not series:
            ax.set_title(COND_LABELS[cond], fontsize=12)
            ax.text(0.5, 0.5, "No data", ha="center", va="center",
                    transform=ax.transAxes, fontsize=11, color="grey")
            continue

        for name in line_names:
            pairs = [(s, sc[name]) for s, sc in series if name in sc]
            if not pairs:
                continue
            steps, accs = zip(*pairs)
            is_flagged = name in flagged
            (line,) = ax.plot(
                steps, [a * 100 for a in accs],
                color=line_color[name],
                linestyle=line_ls[name],
                linewidth=3.2 if is_flagged else 1.6,
                alpha=0.95 if is_flagged else 0.85,
            )
            if name not in legend_handles:
                legend_handles[name] = line

        # Annotate final accuracy for flagged lines on the right edge
        if flagged:
            for name in line_names:
                if name not in flagged:
                    continue
                pairs_f = [(s, sc[name]) for s, sc in series if name in sc]
                if not pairs_f:
                    continue
                x_last, acc_last = pairs_f[-1]
                ax.annotate(
                    f"{acc_last * 100:.1f}%",
                    xy=(x_last, acc_last * 100),
                    xytext=(6, 0),
                    textcoords="offset points",
                    fontsize=7.5,
                    color=line_color[name],
                    va="center",
                    ha="left",
                    clip_on=False,
                )

        ax.set_title(COND_LABELS[cond], fontsize=12)
        ax.set_ylabel("Accuracy (%)", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)

    axes[-1].set_xlabel("Training step", fontsize=11)

    if legend_handles:
        legend_labels = [
            ("● " if n in flagged else "") + n.replace("_", " ")
            for n in legend_handles
        ]
        fig.legend(
            list(legend_handles.values()),
            legend_labels,
            loc="lower center",
            ncol=4,
            fontsize=9,
            frameon=True,
            bbox_to_anchor=(0.5, -0.03),
        )

    plt.tight_layout()

    os.makedirs(out_dir, exist_ok=True)
    slug = lang_label.lower()
    for ext in ("pdf", "png"):
        out = os.path.join(out_dir, f"blimp_{tag}_{slug}_{size}.{ext}")
        plt.savefig(out, bbox_inches="tight", dpi=150 if ext == "png" else None)
        print(f"  Saved: {out}")
    plt.close()


# ── Orchestrate plots ─────────────────────────────────────────────────────────

def run_plots(results_dir, size, lang_filter, out_dir):
    codes = [lang_filter] if lang_filter else list(MONO_BLIMP.keys())
    for code in codes:
        lang_dir = os.path.join(results_dir, f"{code}-{size}-hu")
        if not os.path.isdir(lang_dir):
            print(f"[skip] {lang_dir} not found")
            continue
        filename = MONO_BLIMP[code]
        label = LANG_LABEL[code]
        print(f"\n{label} ({size})")
        plot_overall_accuracy(lang_dir, label, size, filename, out_dir)
        plot_long_dep_paradigms(lang_dir, code, label, size, filename, out_dir)


# ── New: BLiMP-NL long-dependency, best-checkpoint-per-condition analysis ────

def analyze_nl_long_dependencies(lang_dir, filename="blimpnl.json", out_csv=None):
    """
    For BLiMP-NL, find the best checkpoint (by overall accuracy) for each of
    the three conditions (baseline, shuff-dyck, Dp), then print a table of
    scores restricted to long-distance dependency phenomena at those
    best checkpoints.
    """
    print_section(f"BLiMP-NL — long-distance dependency phenomena — {lang_dir}")

    best_per_condition = {}   # cond -> (source_label, scores_dict)

    # Baseline: single setting, but may have multiple training checkpoints inside
    baseline_dir = os.path.join(lang_dir, "baseline")
    if os.path.isdir(baseline_dir):
        series = load_all_checkpoints(baseline_dir, filename)
        candidates = [(f"baseline@step{s}", sc) for s, sc in series if "overall" in sc]
        if candidates:
            best_per_condition["baseline"] = max(candidates, key=lambda x: x[1]["overall"])

    # Shuff-Dyck and Dp: one candidate per PPT checkpoint (500/1000/2000/4000)
    for cond_key, prefix, label in [
        ("shuff-dyck", "after-shuff-dyck-ckpt", "Shuff-Dyck"),
        ("dp",         "after-Dp-ckpt",         "Dp"),
    ]:
        series = collect_condition_scores(lang_dir, prefix, filename)
        candidates = [(f"{label}@ppt{step}", sc) for step, sc in series if "overall" in sc]
        if candidates:
            best_per_condition[cond_key] = max(candidates, key=lambda x: x[1]["overall"])

    if not best_per_condition:
        print("  No data found for any condition.")
        return

    print("\n  Best checkpoint per condition (by overall accuracy):")
    for cond, (src, sc) in best_per_condition.items():
        print(f"    {cond:<12} -> {src:<20}  overall = {sc['overall']:.4f}")

    # Determine which paradigm keys are actually available, using whichever
    # condition has data, to build the phenomenon -> paradigm-key mapping
    any_scores = next(iter(best_per_condition.values()))[1]
    available_keys = [k for k in any_scores if k != "overall"]
    matched = match_long_dep_paradigms(available_keys)

    if not matched:
        print("\n  [warn] no long-dependency paradigms matched — check key naming.")
        return

    # Build and print the table
    header_conds = list(best_per_condition.keys())
    col_labels = {"baseline": "Baseline", "shuff-dyck": "Shuff-Dyck", "dp": "Dp"}

    hdr = f"\n  {'Phenomenon / Paradigm':<45}" + "".join(
        f"{col_labels[c]:>14}" for c in header_conds
    )
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    rows_for_csv = []
    for phen, keys in matched.items():
        for key in keys:
            row_vals = []
            for c in header_conds:
                sc = best_per_condition[c][1]
                row_vals.append(sc.get(key))
            row_str = "".join(
                f"{v*100:>13.1f}%" if v is not None else f"{'n/a':>14}"
                for v in row_vals
            )
            print(f"  {key:<45}{row_str}")
            rows_for_csv.append([key] + row_vals)

        # Phenomenon-level average across its sub-paradigms
        avg_vals = []
        for c in header_conds:
            sc = best_per_condition[c][1]
            vals = [sc[k] for k in keys if k in sc]
            avg_vals.append(sum(vals) / len(vals) if vals else None)
        avg_str = "".join(
            f"{v*100:>13.1f}%" if v is not None else f"{'n/a':>14}"
            for v in avg_vals
        )
        print(f"  {'  -> ' + phen + ' (avg)':<45}{avg_str}")
        rows_for_csv.append([f"{phen}_avg"] + avg_vals)
        print()

    if out_csv:
        with open(out_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["paradigm"] + [col_labels[c] for c in header_conds])
            writer.writerows(rows_for_csv)
        print(f"  Saved CSV: {out_csv}")


# ── New: long-dep analysis for new results layout ────────────────────────────

def analyze_nl_longdep_new(lang, model_size, data_size, seed,
                            results_root="results/new_tokenizers",
                            out_csv=None):
    """
    Analyze BLiMP-NL paradigms using the new results layout:
        results_root/{seed}/{lang}-{model_size}/{cond}-{data_size}/checkpoint-N/

    seed: "3407" | "10" | "455" | "avg"  (avg = mean ± std across all found seeds)
    Shows ALL paradigms; long-distance dependency ones are printed in bold.
    """
    filename  = MONO_BLIMP.get(lang, "blimpnl.json")
    lang_label = LANG_LABEL.get(lang, lang)

    use_seeds = (
        [s for s in _ALL_SEEDS if os.path.isdir(os.path.join(results_root, s))]
        if seed == "avg" else [seed]
    )

    # Collect per-seed best-checkpoint data
    seed_data = {}   # seed -> {cond: (step, scores_dict)}
    for s in use_seeds:
        r = _collect_seed(os.path.join(results_root, s), lang, model_size, data_size, filename)
        if r:
            seed_data[s] = r

    if not seed_data:
        print(f"  [skip] no data for {lang_label} {model_size}/{data_size} "
              f"(seeds checked: {use_seeds})")
        return

    avail_conds = [c for c in _COND_ORDER
                   if any(c in seed_data[s] for s in seed_data)]

    # Gather all paradigm keys across any result
    all_keys = set()
    for r in seed_data.values():
        for _, (_, sc) in r.items():
            all_keys.update(k for k in sc if k != "overall")
    matched = match_long_dep_paradigms(all_keys)
    if not matched:
        print(f"  [warn] no long-dep paradigms found in {filename} — showing all paradigms without highlights")

    # ── Section header ────────────────────────────────────────────────────────
    print_section(
        f"BLiMP-NL paradigms — {lang_label}  "
        f"({model_size} model  /  {data_size} NL data)"
    )
    print(f"  Seeds: {', '.join(sorted(seed_data))}  |  "
          f"file: {filename}  |  "
          f"results: {results_root}/{{seed}}/{lang}-{model_size}/{{cond}}-{data_size}/")

    # ── Best checkpoint info ──────────────────────────────────────────────────
    CW = 26
    print(f"\n  Best training checkpoint per condition (by overall BLiMP-NL accuracy):")
    print(f"  {'Seed':<6}" + "".join(f"  {_COND_LABELS[c]:<{CW}}" for c in avail_conds))
    print("  " + "─" * (6 + len(avail_conds) * (CW + 2)))
    for s in sorted(seed_data):
        row = f"  {s:<6}"
        for c in avail_conds:
            if c in seed_data[s]:
                step, sc = seed_data[s][c]
                ov = sc.get("overall", 0)
                cell = f"step {step:<5}  ({ov*100:.2f}%)"
            else:
                cell = "n/a"
            row += f"  {cell:<{CW}}"
        print(row)

    # ── Overall accuracy (aggregated across seeds) ────────────────────────────
    print(f"\n  Overall BLiMP-NL accuracy at best checkpoint:")
    for c in avail_conds:
        vals = [seed_data[s][c][1].get("overall")
                for s in seed_data if c in seed_data[s]]
        m, st = _ms(vals)
        n = sum(1 for v in vals if v is not None)
        print(f"    {_COND_LABELS[c]:<14}  {_fv(m, st)}  (n={n})")

    # ── Per-paradigm table ────────────────────────────────────────────────────
    NW = 42   # name column width
    VW = 15   # value column  (e.g. "72.3±1.8%")
    DW = 13   # delta column  (e.g. "+5.1±1.2pp")
    has_bl = "baseline" in avail_conds
    _B  = "\033[1m"    # bold on
    _RD = "\033[31m"   # red text
    _R  = "\033[0m"    # reset

    def _apply_color(s, style):
        if style == "bold": return f"{_B}{s}{_R}"
        if style == "red":  return f"{_RD}{s}{_R}"
        return s

    sep_len = NW + len(avail_conds) * (VW + 2) + (2 * (DW + 2) if has_bl else 0)
    sep = "  " + "─" * sep_len

    def hdr():
        h = f"  {'Paradigm':<{NW}}"
        for c in avail_conds:
            h += f"  {_COND_LABELS[c]:>{VW}}"
        if has_bl:
            h += f"  {'Δ Dyck':>{DW}}  {'Δ ID':>{DW}}"
        return h

    # Per-language highlighting and summary groups
    if lang == "eng-latn":
        bold_keys = _ENG_BOLD_KEYS & all_keys
        red_keys  = _ENG_RED_KEYS  & all_keys
        summary_groups = [
            ("  Filler-Gap + Island Effects (avg)", sorted(bold_keys), "bold"),
            ("  Control/Raising + NPI + SVA (avg)", sorted(red_keys),  "red"),
        ]
        legend = "bold = Filler-Gap + Island Effects  |  red = Control/Raising, NPI, SVA"
    else:
        bold_keys = {k for ks in matched.values() for k in ks}
        red_keys  = set()
        summary_groups = (
            [("  ALL long-dep phenomena (avg)", sorted(bold_keys), "bold")]
            if bold_keys else []
        )
        legend = "bold = long-distance dependency paradigms"

    all_paradigm_keys = sorted(all_keys)

    print(f"\n  Scores at best checkpoint per condition  ({legend})")
    print(f"  ◀ marks paradigms where Shuff-Dyck > Baseline by >2pp")
    print(sep)
    print(hdr())
    print(sep)

    rows_csv = []

    def _paired_deltas(key_or_keys):
        """Compute per-seed paired deltas (Shuff-Dyck − BL, ID − BL)."""
        dd_vals, di_vals = [], []
        for s, r in seed_data.items():
            bl_sc = r["baseline"][1]   if "baseline"   in r else {}
            sd_sc = r["shuff-dyck"][1] if "shuff-dyck" in r else {}
            id_sc = r["in-domain"][1]  if "in-domain"  in r else {}
            if isinstance(key_or_keys, str):
                bl_v = bl_sc.get(key_or_keys)
                sd_v = sd_sc.get(key_or_keys)
                id_v = id_sc.get(key_or_keys)
            else:
                keys_ = key_or_keys
                bl_v = (statistics.mean([bl_sc[k] for k in keys_ if k in bl_sc])
                        if any(k in bl_sc for k in keys_) else None)
                sd_v = (statistics.mean([sd_sc[k] for k in keys_ if k in sd_sc])
                        if any(k in sd_sc for k in keys_) else None)
                id_v = (statistics.mean([id_sc[k] for k in keys_ if k in id_sc])
                        if any(k in id_sc for k in keys_) else None)
            if sd_v is not None and bl_v is not None:
                dd_vals.append(sd_v - bl_v)
            if id_v is not None and bl_v is not None:
                di_vals.append(id_v - bl_v)
        return _ms(dd_vals), _ms(di_vals)

    for key in all_paradigm_keys:
        style = ("bold" if key in bold_keys else
                 "red"  if key in red_keys  else None)
        per_cond = {}
        for c in avail_conds:
            vals = [seed_data[s][c][1].get(key)
                    for s in seed_data if c in seed_data[s]]
            per_cond[c] = _ms(vals)

        dd, di = _paired_deltas(key)

        bl_m = per_cond.get("baseline",   (None, None))[0]
        sd_m = per_cond.get("shuff-dyck", (None, None))[0]

        row = f"  {_apply_color(('  ' + key).ljust(NW), style)}"
        for c in avail_conds:
            m, st = per_cond[c]
            row += f"  {_apply_color(_fv(m, st).rjust(VW), style)}"
        if has_bl:
            row += f"  {_fd(*dd):>{DW}}  {_fd(*di):>{DW}}"
        if sd_m is not None and bl_m is not None and (sd_m - bl_m) > 0.02:
            row += "  ◀"
        print(row)

        csv_row = [key]
        for c in avail_conds:
            m, _ = per_cond[c]
            csv_row.append(f"{m*100:.2f}" if m is not None else "n/a")
        rows_csv.append(csv_row)

    # ── Summary rows ─────────────────────────────────────────────────────────
    if summary_groups:
        print(sep)
        for grp_label, grp_keys, grp_style in summary_groups:
            grp_keys_found = [k for k in grp_keys if k in all_keys]
            if not grp_keys_found:
                continue
            grp_per_cond = {}
            for c in avail_conds:
                per_seed_avgs = []
                for s, r in seed_data.items():
                    if c not in r:
                        continue
                    sc = r[c][1]
                    vals = [sc[k] for k in grp_keys_found if k in sc]
                    if vals:
                        per_seed_avgs.append(statistics.mean(vals))
                grp_per_cond[c] = _ms(per_seed_avgs)
            dd_grp, di_grp = _paired_deltas(grp_keys_found)
            tot_row = f"  {_apply_color(grp_label.ljust(NW), grp_style)}"
            for c in avail_conds:
                tot_row += f"  {_apply_color(_fv(*grp_per_cond[c]).rjust(VW), grp_style)}"
            if has_bl:
                tot_row += f"  {_fd(*dd_grp):>{DW}}  {_fd(*di_grp):>{DW}}"
            print(tot_row)
    print()

    if out_csv:
        with open(out_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["paradigm"] + [_COND_LABELS[c] for c in avail_conds])
            writer.writerows(rows_csv)
        print(f"  Saved CSV: {out_csv}")


# ── Existing text-analysis functions (unchanged) ─────────────────────────────

def print_section(title):
    print()
    print("=" * 80)
    print(f"  {title}")
    print("=" * 80)


def print_paradigm_table(paradigm_diffs, sdyk_avgs, dp_avgs, bl_scores, threshold):
    notable = {p: d for p, d in paradigm_diffs.items() if abs(d) >= threshold}

    if not notable:
        print(f"  No paradigm differs by more than {threshold*100:.1f}pp between conditions.")
        return

    by_group = {}
    for p, d in notable.items():
        group = PARADIGM_TO_GROUP.get(p, "Other")
        by_group.setdefault(group, []).append((p, d))

    group_order = sorted(
        by_group,
        key=lambda g: statistics.mean(abs(d) for _, d in by_group[g]),
        reverse=True,
    )

    hdr = f"  {'Paradigm':<52}  {'Shuff-Dyck':>10}  {'Dp':>10}  {'Baseline':>10}  {'Δ(S-D)':>9}"
    sep = "  " + "-" * (len(hdr) - 2)

    for group in group_order:
        pairs = sorted(by_group[group], key=lambda x: x[1], reverse=True)
        print(f"\n  [{group}]")
        print(hdr)
        print(sep)
        for p, d in pairs:
            sd_s  = f"{sdyk_avgs[p]:.3f}" if p in sdyk_avgs else "n/a"
            dp_s  = f"{dp_avgs[p]:.3f}"   if p in dp_avgs   else "n/a"
            bl_s  = f"{bl_scores[p]:.3f}" if bl_scores and p in bl_scores else "n/a"
            marker = " ◀" if d > 0 else " ▶"
            print(f"  {p:<52}  {sd_s:>10}  {dp_s:>10}  {bl_s:>10}  {d:>+9.3f}{marker}")

    print()
    sdyk_wins = sum(1 for d in notable.values() if d > 0)
    dp_wins   = len(notable) - sdyk_wins
    print(f"  Summary: {sdyk_wins} paradigms where Shuff-Dyck > Dp  |  {dp_wins} where Dp > Shuff-Dyck")
    print(f"  (◀ = Shuff-Dyck better, ▶ = Dp better, threshold = {threshold*100:.1f}pp)")


def analyze_language(lang_dir, lang_label, size_label, threshold, blimp_file="blimp.json"):
    print_section(f"{lang_label} {size_label}  —  {lang_dir}")

    baseline_dir = os.path.join(lang_dir, "baseline")
    bl_scores = load_blimp(baseline_dir, blimp_file) if os.path.isdir(baseline_dir) else None

    sdyk_series = collect_condition_scores(lang_dir, "after-shuff-dyck-ckpt", blimp_file)
    dp_series   = collect_condition_scores(lang_dir, "after-Dp-ckpt", blimp_file)

    if not sdyk_series and not dp_series:
        print("  No data found.")
        return

    print(f"  Shuff-dyck PPT checkpoints found : {[s for s, _ in sdyk_series]}")
    print(f"  Dp PPT checkpoints found         : {[s for s, _ in dp_series]}")

    print(f"\n  Per-PPT-checkpoint overall BLiMP:")
    print(f"  {'PPT step':>10}  {'Shuff-Dyck':>12}  {'Dp':>12}  {'Δ':>8}")
    print("  " + "-" * 48)
    for step in PPT_CHECKPOINTS:
        sd = next((sc for s, sc in sdyk_series if s == step), None)
        dp = next((sc for s, sc in dp_series   if s == step), None)
        sd_ov = f"{sd['overall']:.4f}" if sd and "overall" in sd else "n/a"
        dp_ov = f"{dp['overall']:.4f}" if dp and "overall" in dp else "n/a"
        diff  = f"{sd['overall'] - dp['overall']:+.4f}" if (sd and dp and "overall" in sd and "overall" in dp) else "n/a"
        print(f"  {step:>10}  {sd_ov:>12}  {dp_ov:>12}  {diff:>8}")
    if bl_scores and "overall" in bl_scores:
        print(f"  {'baseline':>10}  {'':>12}  {'':>12}  {bl_scores['overall']:>8.4f}")

    sdyk_avgs = avg_scores([sc for _, sc in sdyk_series])
    dp_avgs   = avg_scores([sc for _, sc in dp_series])
    paradigms = sorted(set(sdyk_avgs) & set(dp_avgs))
    paradigm_diffs = {p: sdyk_avgs[p] - dp_avgs[p] for p in paradigms}

    print(f"\n  Paradigm-level analysis (averaged over available PPT checkpoints)")
    print(f"  Reporting paradigms with |Shuff-Dyck - Dp| >= {threshold*100:.1f}pp\n")
    print_paradigm_table(paradigm_diffs, sdyk_avgs, dp_avgs, bl_scores, threshold)


def analyze_turkish(lang_dir, size_label, threshold):
    print_section(f"Turkish {size_label}  —  {lang_dir}")

    baseline_dir = os.path.join(lang_dir, "baseline")
    bl_scores = load_blimp(baseline_dir, "turblimp.json") if os.path.isdir(baseline_dir) else None

    sdyk_series = collect_condition_scores(lang_dir, "after-shuff-dyck-ckpt", "turblimp.json")
    dp_series   = collect_condition_scores(lang_dir, "after-Dp-ckpt",         "turblimp.json")

    if not sdyk_series and not dp_series:
        print("  No data found.")
        return

    print(f"  Shuff-dyck PPT checkpoints found : {[s for s, _ in sdyk_series]}")
    print(f"  Dp PPT checkpoints found         : {[s for s, _ in dp_series]}")

    print(f"\n  Per-PPT-checkpoint overall TurBLiMP:")
    print(f"  {'PPT step':>10}  {'Shuff-Dyck':>12}  {'Dp':>12}  {'Δ':>8}")
    print("  " + "-" * 48)
    for step in PPT_CHECKPOINTS:
        sd = next((sc for s, sc in sdyk_series if s == step), None)
        dp = next((sc for s, sc in dp_series   if s == step), None)
        sd_ov = f"{sd['overall']:.4f}" if sd and "overall" in sd else "n/a"
        dp_ov = f"{dp['overall']:.4f}" if dp and "overall" in dp else "n/a"
        diff  = f"{sd['overall'] - dp['overall']:+.4f}" if (sd and dp and "overall" in sd and "overall" in dp) else "n/a"
        print(f"  {step:>10}  {sd_ov:>12}  {dp_ov:>12}  {diff:>8}")
    if bl_scores and "overall" in bl_scores:
        print(f"  {'baseline':>10}  {'':>12}  {'':>12}  {bl_scores['overall']:>8.4f}")

    sdyk_avgs = avg_scores([sc for _, sc in sdyk_series])
    dp_avgs   = avg_scores([sc for _, sc in dp_series])
    categories = sorted(set(sdyk_avgs) & set(dp_avgs))
    cat_diffs  = {c: sdyk_avgs[c] - dp_avgs[c] for c in categories}

    notable = {c: d for c, d in cat_diffs.items() if abs(d) >= threshold}

    print(f"\n  Category-level analysis (averaged over available PPT checkpoints)")
    print(f"  Reporting categories with |Shuff-Dyck - Dp| >= {threshold*100:.1f}pp\n")

    if not notable:
        print(f"  No category differs by more than {threshold*100:.1f}pp between conditions.")
    else:
        hdr = f"  {'Category':<40}  {'Shuff-Dyck':>10}  {'Dp':>10}  {'Baseline':>10}  {'Δ(S-D)':>9}"
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))
        for c, d in sorted(notable.items(), key=lambda x: x[1], reverse=True):
            sd_s = f"{sdyk_avgs[c]:.3f}" if c in sdyk_avgs else "n/a"
            dp_s = f"{dp_avgs[c]:.3f}"   if c in dp_avgs   else "n/a"
            bl_s = f"{bl_scores[c]:.3f}" if bl_scores and c in bl_scores else "n/a"
            marker = " ◀" if d > 0 else " ▶"
            print(f"  {c:<40}  {sd_s:>10}  {dp_s:>10}  {bl_s:>10}  {d:>+9.3f}{marker}")
        print()
        sdyk_wins = sum(1 for d in notable.values() if d > 0)
        dp_wins   = len(notable) - sdyk_wins
        print(f"  Summary: {sdyk_wins} categories where Shuff-Dyck > Dp  |  {dp_wins} where Dp > Shuff-Dyck")
        print(f"  (◀ = Shuff-Dyck better, ▶ = Dp better, threshold = {threshold*100:.1f}pp)")

    print(f"\n  Full category scores (all categories):")
    hdr2 = f"  {'Category':<40}  {'Shuff-Dyck':>10}  {'Dp':>10}  {'Baseline':>10}  {'Δ(S-D)':>9}"
    print(hdr2)
    print("  " + "-" * (len(hdr2) - 2))
    for c in sorted(cat_diffs, key=lambda x: cat_diffs[x], reverse=True):
        d    = cat_diffs[c]
        sd_s = f"{sdyk_avgs[c]:.3f}" if c in sdyk_avgs else "n/a"
        dp_s = f"{dp_avgs[c]:.3f}"   if c in dp_avgs   else "n/a"
        bl_s = f"{bl_scores[c]:.3f}" if bl_scores and c in bl_scores else "n/a"
        marker = " ◀" if d > 0 else " ▶"
        print(f"  {c:<40}  {sd_s:>10}  {dp_s:>10}  {bl_s:>10}  {d:>+9.3f}{marker}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="BLiMP paradigm analysis for pre-pretraining experiments."
    )
    parser.add_argument("--threshold", type=float, default=0.02,
                        help="Minimum |Shuff-Dyck − Dp| to report (default: 0.02)")
    parser.add_argument("--results_dir", default="results",
                        help="Root for OLD results layout (default: results)")
    parser.add_argument("--plot", action="store_true",
                        help="Generate plots instead of text analysis")
    parser.add_argument("--lang", default=None,
                        help="Language code, e.g. nld-latn (default: nld-latn for --nl_longdep)")
    parser.add_argument("--size", default="100mb",
                        help="Model size for plots: 10mb or 100mb (default: 100mb)")
    parser.add_argument("--out_dir", default="figures",
                        help="Output directory for plots (default: figures)")
    # ── New-layout long-dep analysis ──────────────────────────────────────────
    parser.add_argument("--nl_longdep", action="store_true",
                        help="Run BLiMP-NL long-dependency analysis (new results layout)")
    parser.add_argument("--seed", default="3407",
                        help="Seed: 3407 | 10 | 455 | avg (default: 3407)")
    parser.add_argument("--model_size", default="10mb",
                        help="Model training-data size: 10mb | 100mb (default: 10mb)")
    parser.add_argument("--data_size", default="10mb",
                        help="NL fine-tuning data size: 10mb | 100mb (default: 10mb)")
    parser.add_argument("--results_root", default="results/new_tokenizers",
                        help="Root for new results layout (default: results/new_tokenizers)")
    parser.add_argument("--out_csv", default=None,
                        help="Optional CSV path for the long-dep table")
    args = parser.parse_args()

    if args.nl_longdep:
        lang = args.lang or "nld-latn"
        analyze_nl_longdep_new(
            lang        = lang,
            model_size  = args.model_size,
            data_size   = args.data_size,
            seed        = args.seed,
            results_root= args.results_root,
            out_csv     = args.out_csv,
        )
        return

    if args.plot:
        run_plots(args.results_dir, args.size, args.lang, args.out_dir)
        return

    # Default: text analysis (English + Turkish) using old layout
    for size, label in [("10mb", "10MB"), ("100mb", "100MB")]:
        lang_dir = os.path.join(args.results_dir, f"eng-latn-{size}-hu")
        if os.path.isdir(lang_dir):
            analyze_language(lang_dir, "English", label, args.threshold, "blimp.json")
        else:
            print(f"\n[skipping English {label} -- {lang_dir} not found]")

    for size, label in [("10mb", "10MB"), ("100mb", "100MB")]:
        lang_dir = os.path.join(args.results_dir, f"tur-latn-{size}-hu")
        if os.path.isdir(lang_dir):
            analyze_turkish(lang_dir, label, args.threshold)
        else:
            print(f"\n[skipping Turkish {label} -- {lang_dir} not found]")


if __name__ == "__main__":
    main()