"""
Build a typological dataset combining model training results with
lang2vec typological features from WALS (syntax_knn).

Output: typological_dataset.csv

Columns:
  - language, family, subfamily
  - gain_dyck_pct       : MRS efficiency gain from shuff-dyck pre-pretraining
  - delta_blimp_dyck    : BLiMP change (dyck vs baseline), in %
  - delta_blimp_id      : BLiMP change (in-domain vs baseline), in %
  - delta_multiblimp_dyck : MultiBLiMP change (dyck vs baseline), in %
  - selected WALS syntax features (word order, morphology, agreement, ...)
"""

import csv, glob, json, os, statistics
import lang2vec.lang2vec as l2v
import numpy as np

RESULTS_BASE = "./results"
SIZE = "100"

# ── Language registry ──────────────────────────────────────────────────────────
# display_name: (results_subdir, iso639_3, family, subfamily, morphological_type, word_order)
LANGUAGES = {
    "Hebrew":     ("heb-hebr-100mb-hu", "heb", "Afro-Asiatic",    "Semitic",            "fusional",       "SVO"),
    "Russian":    ("rus-cyrl-100mb-hu", "rus", "Indo-European",   "Slavic",             "fusional",       "SVO"),
    "Swedish":    ("swe-latn-100mb-hu", "swe", "Indo-European",   "Germanic",           "fusional",       "SVO"),
    "Danish":     ("dan-latn-100mb-hu", "dan", "Indo-European",   "Germanic",           "fusional",       "SVO"),
    "English":    ("eng-latn-100mb-hu", "eng", "Indo-European",   "Germanic",           "analytic",       "SVO"),
    "Italian":    ("ita-latn-100mb-hu", "ita", "Indo-European",   "Romance",            "fusional",       "SVO"),
    "Hindi":      ("hin-deva-100mb-hu", "hin", "Indo-European",   "Indo-Iranian",       "fusional",       "SOV"),
    "Dutch":      ("nld-latn-100mb-hu", "nld", "Indo-European",   "Germanic",           "fusional",       "SVO"),
    "Urdu":       ("urd-arab-100mb-hu", "urd", "Indo-European",   "Indo-Iranian",       "fusional",       "SOV"),
    "Indonesian": ("ind-latn-100mb-hu", "ind", "Austronesian",    "Malayo-Polynesian",  "agglutinative",  "SVO"),
    "Basque":     ("eus-latn-100mb-hu", "eus", "Language isolate","Language isolate",   "agglutinative",  "SOV"),
    "Icelandic":  ("isl-latn-100mb-hu", "isl", "Indo-European",   "Germanic",           "fusional",       "SVO"),
    "Japanese":   ("jpn-jpan-100mb-hu", "jpn", "Japonic",         "Japonic",            "agglutinative",  "SOV"),
    "Turkish":    ("tur-latn-100mb-hu", "tur", "Turkic",          "Oghuz",              "agglutinative",  "SOV"),
    "Swahili":    ("swa-latn-100mb-hu", "swh", "Niger-Congo",     "Bantu",              "agglutinative",  "SVO"),
    "Chinese":    ("zho-hans-100mb-hu", "cmn", "Sino-Tibetan",    "Sinitic",            "isolating",      "SVO"),
}

# MRS efficiency gain (%) from compute_efficiency.py output — 100MB models
GAIN_DYCK = {
    "Hebrew": 70.6, "Russian": 66.4, "Swedish": 59.2, "Danish": 56.9,
    "English": 56.7, "Italian": 54.6, "Hindi": 45.1, "Dutch": 43.1,
    "Urdu": 42.2, "Indonesian": 38.1, "Basque": 34.7, "Icelandic": 29.2,
    "Japanese": 20.8, "Turkish": 17.1, "Swahili": None, "Chinese": None,
}

# ── Result reading helpers ─────────────────────────────────────────────────────
LANG_SUFFIX = {
    "eng-latn-100mb-hu": "", "dan-latn-100mb-hu": "dan", "eus-latn-100mb-hu": "eus",
    "heb-hebr-100mb-hu": "heb", "hin-deva-100mb-hu": "hin", "ind-latn-100mb-hu": "ind",
    "isl-latn-100mb-hu": "isl", "ita-latn-100mb-hu": "ita", "jpn-jpan-100mb-hu": "jpn",
    "nld-latn-100mb-hu": "nld", "rus-cyrl-100mb-hu": "rus", "swa-latn-100mb-hu": "swa",
    "swe-latn-100mb-hu": "swe", "tur-latn-100mb-hu": "tur", "urd-arab-100mb-hu": "urd",
    "zho-hans-100mb-hu": "zho",
}

def get_best_blimp(lang_dir, condition):
    cond_dir = os.path.join(lang_dir, condition)
    if not os.path.isdir(cond_dir):
        return None
    scores = []
    for ckpt in os.listdir(cond_dir):
        if not ckpt.startswith("checkpoint-"):
            continue
        ckpt_dir = os.path.join(cond_dir, ckpt)
        candidates = sorted(glob.glob(os.path.join(ckpt_dir, "*.json")))
        mono = [f for f in candidates
                if not os.path.basename(f).startswith("loss_")
                and os.path.basename(f) not in {"multiblimp.json", "posh.json"}]
        for jf in mono:
            try:
                with open(jf) as f:
                    d = json.load(f)
                if "overall" in d:
                    scores.append(float(d["overall"]))
                    break
            except Exception:
                continue
    return max(scores) if scores else None


def get_best_multiblimp(lang_dir, condition):
    cond_dir = os.path.join(lang_dir, condition)
    if not os.path.isdir(cond_dir):
        return None
    scores = []
    for ckpt in os.listdir(cond_dir):
        if not ckpt.startswith("checkpoint-"):
            continue
        path = os.path.join(cond_dir, ckpt, "multiblimp.json")
        if not os.path.exists(path):
            continue
        try:
            with open(path) as f:
                d = json.load(f)
            if "overall" in d:
                scores.append(float(d["overall"]))
        except Exception:
            continue
    return max(scores) if scores else None


def pct_delta(a, b):
    """(b - a) / 1 expressed as percentage points (b and a are 0-1 accuracies)."""
    if a is None or b is None:
        return None
    return round((b - a) * 100, 2)


# ── lang2vec features ─────────────────────────────────────────────────────────
# Use syntax_knn: KNN-imputed WALS syntax features → complete for all languages
# We select a theoretically motivated subset

# First fetch all 103 feature names by inspecting the data file
import lang2vec
_data_dir = os.path.join(os.path.dirname(lang2vec.__file__), "data")
_d = np.load(os.path.join(_data_dir, "features.npz"), allow_pickle=True)
ALL_FEAT_NAMES = list(_d["feats"])
SYNTAX_FEAT_NAMES = [f for f in ALL_FEAT_NAMES if f.startswith("S_")]

# Selected features — word order, morphological type, agreement, marking locus
SELECTED_FEATURES = [
    # Word order
    "S_SVO", "S_SOV", "S_VSO",
    "S_SUBJECT_BEFORE_VERB", "S_OBJECT_BEFORE_VERB", "S_SUBJECT_BEFORE_OBJECT",
    # Constituent order extras
    "S_ADJECTIVE_BEFORE_NOUN",    # pre- vs post-nominal modification
    "S_RELATIVE_BEFORE_NOUN",     # pre- vs post-nominal relative clauses
    "S_ADPOSITION_BEFORE_NOUN",   # preposition vs postposition
    # Morphological type proxies
    "S_TEND_PREFIX",              # tendency toward prefixing (agglutination marker)
    "S_TEND_SUFFIX",              # tendency toward suffixing
    "S_CASE_MARK",                # presence of case marking
    "S_CASE_SUFFIX",              # case expressed via suffix
    "S_PLURAL_SUFFIX",            # plural via suffix (inflectional morphology)
    "S_TAM_SUFFIX",               # tense/aspect/mood via suffix
    "S_TAM_PREFIX",               # tense/aspect/mood via prefix
    # Agreement / head marking
    "S_PROSUBJECT_AFFIX",         # subject agreement on verb (affix)
    "S_OBJECT_HEADMARK",          # object agreement on verb
    "S_ANY_AGREEMENT_ON_ADJECTIVES",
    # Ergativity
    "S_NOMINATIVE_VS_ACCUSATIVE_MARK",
    "S_ERGATIVE_VS_ABSOLUTIVE_MARK",
]

# Keep only features that actually exist in the dataset
SELECTED_FEATURES = [f for f in SELECTED_FEATURES if f in SYNTAX_FEAT_NAMES]

def get_lang2vec_features(iso_code):
    """Return dict {feature_name: value} for the selected features."""
    try:
        result = l2v.get_features([iso_code], "syntax_knn")
        vec = result[iso_code]
        # Map vector positions back to feature names
        feat_indices = {name: i for i, name in enumerate(SYNTAX_FEAT_NAMES)}
        return {
            fname: round(vec[feat_indices[fname]], 3)
            for fname in SELECTED_FEATURES
            if fname in feat_indices
        }
    except Exception as e:
        print(f"  Warning: lang2vec failed for {iso_code}: {e}")
        return {fname: None for fname in SELECTED_FEATURES}


# ── Build dataset ──────────────────────────────────────────────────────────────
rows = []

for lang_name, (subdir, iso, family, subfamily, morph_type, word_order) in LANGUAGES.items():
    lang_dir = os.path.join(RESULTS_BASE, subdir)
    print(f"Processing {lang_name} ({iso}) ...")

    # BLiMP scores
    bl_base  = get_best_blimp(lang_dir, "baseline")
    bl_dyck  = get_best_blimp(lang_dir, "after-shuff-dyck-ckpt500")
    bl_id    = get_best_blimp(lang_dir, "after-Dp-ckpt500")

    # MultiBLiMP scores
    mb_base  = get_best_multiblimp(lang_dir, "baseline")
    mb_dyck  = get_best_multiblimp(lang_dir, "after-shuff-dyck-ckpt500")

    # Deltas
    delta_blimp_dyck = pct_delta(bl_base, bl_dyck)
    delta_blimp_id   = pct_delta(bl_base, bl_id)
    delta_mb_dyck    = pct_delta(mb_base, mb_dyck)

    # lang2vec
    typo = get_lang2vec_features(iso)

    row = {
        "language":             lang_name,
        "family":               family,
        "subfamily":            subfamily,
        "morphological_type":   morph_type,
        "word_order":           word_order,
        "gain_dyck_pct":        GAIN_DYCK[lang_name],
        "delta_blimp_dyck":     delta_blimp_dyck,
        "delta_blimp_id":       delta_blimp_id,
        "delta_multiblimp_dyck": delta_mb_dyck,
        **typo,
    }
    rows.append(row)

# ── Write CSV ──────────────────────────────────────────────────────────────────
out_path = "typological_dataset.csv"
fieldnames = [
    "language", "family", "subfamily", "morphological_type", "word_order",
    "gain_dyck_pct", "delta_blimp_dyck", "delta_blimp_id", "delta_multiblimp_dyck",
] + SELECTED_FEATURES

with open(out_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: ("" if v is None else v) for k, v in row.items()})

print(f"\nSaved: {out_path}  ({len(rows)} rows, {len(fieldnames)} columns)")

# ── Print available syntax features (for reference) ───────────────────────────
print(f"\nAll available syntax features in lang2vec (syntax_knn) — {len(SYNTAX_FEAT_NAMES)} total:")
for f in SYNTAX_FEAT_NAMES:
    marker = " ✓" if f in SELECTED_FEATURES else ""
    print(f"  {f}{marker}")