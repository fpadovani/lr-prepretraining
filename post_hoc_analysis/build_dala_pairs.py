import argparse
import collections
import difflib
import json
import re
import unicodedata

import datasets

SPLITS = ["full_train", "val", "test"]


def normalise(text):
    text = unicodedata.normalize("NFC", text)
    return re.sub(r"\s+", " ", text).strip()


def _strip_ws(s):
    return "".join(s.split())


def restore_spacing(good, bad):
    """Give `bad` the spacing of `good` wherever the two differ only in whitespace."""
    sm = difflib.SequenceMatcher(None, good, bad, autojunk=False)
    out = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        g, b = good[i1:i2], bad[j1:j2]
        if op != "equal" and _strip_ws(g) == _strip_ws(b):
            b = g
        elif op != "equal" and b.endswith(" ") and not g.endswith(" ") \
                and i2 < len(good) and not good[i2].isalnum():
            # an edit that also inserted a space before punctuation ("mer'?" -> "mere '?")
            b = b.rstrip()
        out.append(b)
    return normalise("".join(out))


def n_word_diffs(good, bad):
    """Number of word positions that differ (inf if word counts differ)."""
    gw, bw = good.split(), bad.split()
    return sum(a != b for a, b in zip(gw, bw)) if len(gw) == len(bw) else float("inf")


def match_split(rows):
    """Pair each incorrect sentence with its source correct sentence (one-to-one)."""
    correct = [r["text"] for r in rows if r["label"] == "correct"]
    incorrect = [r for r in rows if r["label"] == "incorrect"]
    assert len(correct) == len(incorrect), (len(correct), len(incorrect))
    cor_words = [set(t.lower().split()) for t in correct]

    pairs = []
    for r in incorrect:
        w = set(r["text"].lower().split())
        # shortlist by word overlap, then character-level similarity
        cand = sorted(range(len(correct)),
                      key=lambda j: -len(w & cor_words[j]) / len(w | cor_words[j]))[:10]
        sim, j = max((difflib.SequenceMatcher(None, r["text"], correct[j], autojunk=False).ratio(), j)
                     for j in cand)
        pairs.append((j, r["text"], r["corruption_type"], sim))

    used = collections.Counter(j for j, *_ in pairs)
    assert all(c == 1 for c in used.values()) and len(used) == len(correct), \
        "matching is not one-to-one"
    return [(correct[j], bad, ct, sim) for j, bad, ct, sim in pairs]


def main(out):
    ds = datasets.load_dataset("giannor/dala")
    assert set(ds["train"].filter(lambda r: r["label"] == "correct")["text"]) <= set(ds["full_train"]["text"])

    records, n_fixed = [], 0
    for split in SPLITS:
        for good, bad, ct, sim in match_split(ds[split]):
            good, bad_norm = normalise(good), normalise(bad)
            bad_fixed = restore_spacing(good, bad_norm)
            n_fixed += bad_fixed != bad_norm
            assert bad_fixed != good, f"normalisation removed the corruption: {bad!r}"
            records.append(dict(split=split, sentence_good=good, sentence_bad=bad_fixed,
                                corruption_type=ct, similarity=round(sim, 4)))

    print(f"{len(records)} pairs  ({collections.Counter(r['split'] for r in records)})")
    print(f"spacing restored in {n_fixed} corrupted sentences")

    # Sanity report: Danish-specific corruptions should change exactly one word.
    basic = {"delete", "flip_neighbours"}
    multi = [r for r in records
             if r["corruption_type"] not in basic and n_word_diffs(r["sentence_good"], r["sentence_bad"]) != 1]
    print(f"non-basic pairs differing in != 1 word: {len(multi)}")
    for r in multi:
        print(f"  [{r['corruption_type']}]\n    G: {r['sentence_good']}\n    B: {r['sentence_bad']}")

    with open(out, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="eval_files/dala_all_pairs.json")
    main(ap.parse_args().out)
