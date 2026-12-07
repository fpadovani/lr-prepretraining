"""
significance_test.py — Pairwise Wilcoxon signed-rank tests across seeds.

For each language (100mb model, 100mb data by default; see --setups), loads the significance
matrix CSVs for all available seeds (10, 455, 3407), computes per-pair preference
scores (ll_good - ll_bad), averages across seeds, then runs pairwise Wilcoxon
signed-rank tests between all model conditions (Holm-corrected within each
language/configuration).

Robustness rule: a difference is "robust" if it is significant (p_corrected < 0.05)
AND the per-seed mean margin difference has the same sign in every seed
(seeds_same_direction == n_seeds). Columns:
    seed_diffs            per-seed mean (margin_a - margin_b), "seed:value;..."
    seeds_same_direction  number of seeds whose difference has the sign of the
                          seed-averaged difference
    robust                significant and all seeds agree
    verdict               "robust: <better> > <other>", "significant, seeds disagree", or "n.s."

Usage:
    python post_hoc_analysis/significance_test.py
    python post_hoc_analysis/significance_test.py --lang eng-latn   # single language
    python post_hoc_analysis/significance_test.py --vs-baseline   # each condition vs the baseline (paper table)
Input: the matrices of `python eval_harness.py --significance` (every condition, lowest-validation-loss checkpoint),
results/new_tokenizers/<seed>/<lang>-<m>mb/significance_matrix_harness_<m>_<d>_<seed>.csv.

Art languages with both word orders in the matrix (Basque, Chinese): the "before" and "after" columns are
averaged per item (and per seed) into one "after-wc-<lex>-avg-..." condition before the tests;
--no-avg-orders keeps them as two conditions.
"""

import argparse
import os
import re
import glob

import numpy as np
import pandas as pd
from itertools import combinations
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

SEEDS = [10, 455, 3407]


# ── Helpers ───────────────────────────────────────────────────────────────────

def strip_step(col_name: str) -> str:
    """'after-shuff-dyck-10mb-8500' → 'after-shuff-dyck-10mb'"""
    return re.sub(r'-\d+$', '', col_name)


def load_pairs(path: str) -> pd.DataFrame:
    """
    Load a significance matrix CSV and reconstruct (paradigm, ll_good, ll_bad)
    per condition.  Rows alternate: even = grammatical, odd = ungrammatical.
    Returns a DataFrame indexed by (paradigm, good_sentence) with one column
    per condition containing the score ll_good - ll_bad.
    """
    df = pd.read_csv(path)
    cond_cols = [c for c in df.columns if c not in ('paradigm', 'sentence')]

    good = df.iloc[::2].reset_index(drop=True)
    bad  = df.iloc[1::2].reset_index(drop=True)

    pairs = pd.DataFrame({
        'paradigm':      good['paradigm'].values,
        'good_sentence': good['sentence'].values,
    })
    for col in cond_cols:
        cond = strip_step(col)
        g = pd.to_numeric(good[col], errors='coerce').values
        b = pd.to_numeric(bad[col],  errors='coerce').values
        pairs[cond] = g - b   # positive = model prefers grammatical (correct)

    return pairs.set_index(['paradigm', 'good_sentence'])


def average_word_orders(pairs: pd.DataFrame) -> pd.DataFrame:
    """Art languages with both word orders in the matrix (eval_harness.py ART_BOTH_ORDERS: Basque, Chinese):
    replace 'after-wc-<lex>-before-<rest>' and 'after-wc-<lex>-after-<rest>' by their per-item mean,
    'after-wc-<lex>-avg-<rest>' (as the paper averages the two case encodings). Done per seed, before the
    seed average, so the per-seed direction check uses the averaged condition too."""
    for col in [c for c in pairs.columns if c.startswith('after-wc-') and '-before-' in c]:
        other = col.replace('-before-', '-after-', 1)
        if other in pairs.columns:
            pairs[col.replace('-before-', '-avg-', 1)] = (pairs[col] + pairs[other]) / 2
            pairs = pairs.drop(columns=[col, other])
    return pairs


def available_seeds(results_base, lang_folder, ms, ds, prefix):
    """Return list of seeds for which the significance matrix file exists."""
    found = []
    for s in SEEDS:
        path = os.path.join(results_base, str(s), lang_folder,
                            f'{prefix}_{ms}_{ds}_{s}.csv')
        if os.path.exists(path):
            found.append(s)
    return found


# ── Main ─────────────────────────────────────────────────────────────────────

def run(results_base='results/new_tokenizers', lang_filter=None, out_dir=None, out_file=None,
        prefix='significance_matrix_harness', vs_baseline=False, avg_orders=True, exclude=(),
        setups=('100:100',)):
    if out_dir is None:
        out_dir = os.path.join(results_base, '..', 'significance_tests')
    os.makedirs(out_dir, exist_ok=True)

    all_rows = []

    # Discover combinations from seed 3407 as the reference
    ref_dir = os.path.join(results_base, '3407')
    if not os.path.isdir(ref_dir):
        # Fall back to whichever seed directory exists
        ref_dir = os.path.join(results_base, str(SEEDS[0]))

    for lang_folder in sorted(os.listdir(ref_dir)):
        lang_path = os.path.join(ref_dir, lang_folder)
        if not os.path.isdir(lang_path):
            continue

        m = re.match(r'^(.+)-(\d+)mb$', lang_folder)
        if not m:
            continue
        lang, model_size = m.group(1), m.group(2)

        if lang_filter and lang != lang_filter:
            continue

        for csv_ref in sorted(glob.glob(os.path.join(lang_path, f'{prefix}_*.csv'))):
            fname = os.path.basename(csv_ref)
            m2 = re.match(re.escape(prefix) + r'_(\d+)_(\d+)_(\d+)\.csv$', fname)
            if not m2:
                continue
            ms, ds = m2.group(1), m2.group(2)
            if f"{ms}:{ds}" not in setups:      # model size : NL-data size
                continue

            seeds = available_seeds(results_base, lang_folder, ms, ds, prefix)
            if not seeds:
                continue

            tag = f"{lang}  model={ms}mb  data={ds}mb"
            print(f"\n{'─'*60}\n{tag}  [seeds: {seeds}]")

            # Load pairs from each available seed
            seed_pairs = {}
            for s in seeds:
                path = os.path.join(results_base, str(s), lang_folder,
                                    f'{prefix}_{ms}_{ds}_{s}.csv')
                try:
                    seed_pairs[s] = load_pairs(path)
                    if avg_orders:
                        seed_pairs[s] = average_word_orders(seed_pairs[s])
                except Exception as e:
                    print(f"  WARNING: could not load seed {s}: {e}")

            if not seed_pairs:
                continue

            # Common conditions across all loaded seeds
            conditions = None
            for sp in seed_pairs.values():
                conds = set(c for c in sp.columns)
                conditions = conds if conditions is None else conditions & conds
            conditions = sorted(c for c in conditions if not any(x in c for x in exclude))

            if len(conditions) < 2:
                print(f"  Only {len(conditions)} condition(s) — skipping")
                continue

            # Common pairs (index) across all seeds
            common_idx = None
            for sp in seed_pairs.values():
                common_idx = sp.index if common_idx is None else common_idx.intersection(sp.index)

            if len(common_idx) == 0:
                print(f"  No common pairs across seeds — skipping")
                continue

            # Average scores across seeds
            stacked = np.stack(
                [sp.loc[common_idx, conditions].values for sp in seed_pairs.values()],
                axis=0
            )  # shape: (n_seeds, n_pairs, n_conditions)
            avg = pd.DataFrame(
                np.mean(stacked, axis=0),
                columns=conditions
            )
            keep = avg.notna().all(axis=1).values   # same items for the test and the per-seed check
            avg = avg[keep]
            stacked = stacked[:, keep, :]
            seed_ids = list(seed_pairs.keys())
            print(f"  {len(avg)} pairs  ×  {len(conditions)} conditions")

            # Pairwise Wilcoxon tests: every pair of conditions, or (vs_baseline) each condition against the
            # baseline only, the condition as cond_a (Holm then corrects over just these comparisons)
            if vs_baseline:
                base = next((c for c in conditions if c.startswith('baseline-')), None)
                if base is None:
                    print('  no baseline column — skipping')
                    continue
                comparisons = [(c, base) for c in conditions if c != base]
            else:
                comparisons = list(combinations(conditions, 2))
            pair_results = []
            p_vals = []
            for cond_a, cond_b in comparisons:
                diff = (avg[cond_a] - avg[cond_b]).values
                diff = diff[diff != 0]
                if len(diff) < 10:
                    print(f"  WARNING: <10 non-zero diffs for {cond_a} vs {cond_b} — skipping")
                    continue
                stat, p = wilcoxon(diff, alternative='two-sided')
                mean_a = float(avg[cond_a].mean())
                mean_b = float(avg[cond_b].mean())
                # per-seed mean margin difference (a - b), on the same items
                ia, ib = conditions.index(cond_a), conditions.index(cond_b)
                per_seed = (stacked[:, :, ia] - stacked[:, :, ib]).mean(axis=1)
                overall_sign = np.sign(mean_a - mean_b)
                same_dir = int(np.sum(np.sign(per_seed) == overall_sign)) if overall_sign != 0 else 0
                pair_results.append(dict(
                    lang=lang, model_size=model_size, data_size=ds,
                    n_seeds=len(seeds), n_pairs=len(avg),
                    cond_a=cond_a, cond_b=cond_b,
                    mean_score_a=round(mean_a, 4),
                    mean_score_b=round(mean_b, 4),
                    better=cond_a if mean_a > mean_b else cond_b,
                    wilcoxon_stat=round(stat, 2), p_raw=round(p, 6),
                    seed_diffs=";".join(f"{s}:{v:+.4f}" for s, v in zip(seed_ids, per_seed)),
                    seeds_same_direction=same_dir,
                ))
                p_vals.append(p)

            if not pair_results:
                continue

            # Holm (step-down Bonferroni) correction within this (lang, model, data) group
            _, p_corr, _, _ = multipletests(p_vals, method='holm')
            for i, row in enumerate(pair_results):
                row['p_corrected'] = round(float(p_corr[i]), 6)
                row['significant'] = bool(p_corr[i] < 0.05)
                row['robust'] = row['significant'] and row['seeds_same_direction'] == row['n_seeds']
                other = row['cond_b'] if row['better'] == row['cond_a'] else row['cond_a']
                row['verdict'] = (f"robust: {row['better']} > {other}" if row['robust'] else
                                  "significant, seeds disagree" if row['significant'] else "n.s.")
                sig = ('***' if p_corr[i] < 0.001 else
                       '**'  if p_corr[i] < 0.01  else
                       '*'   if p_corr[i] < 0.05  else 'ns')
                print(f"  {row['cond_a']:35s} vs {row['cond_b']:35s} "
                      f"better={row['better']:35s} p={row['p_corrected']:.4f} {sig:3s} "
                      f"seeds same direction {row['seeds_same_direction']}/{row['n_seeds']} -> {row['verdict']}")

            all_rows.extend(pair_results)

    if not all_rows:
        print("\nNo results computed.")
        return

    out_df = pd.DataFrame(all_rows)
    if out_file is None:
        # keeps the file name the README and significance_table.py use (..._significance_matrix_harness.csv)
        stem = 'significance_results' + ('_vs_baseline' if vs_baseline else '') + f'_{prefix}'
        out_file = f"{stem}-{lang_filter}.csv" if lang_filter else f"{stem}.csv"
    out_path = os.path.join(out_dir, out_file)
    out_df.to_csv(out_path, index=False)

    print(f"\n{'='*60}")
    print(f"Saved {len(out_df)} comparisons → {out_path}")
    print(f"Significant (p_corrected < 0.05): {out_df['significant'].sum()} / {len(out_df)}")
    print(f"Robust (significant and same direction in all seeds): {out_df['robust'].sum()} / {len(out_df)}")

    # Summary per comparison type and configuration, across languages
    out_df['comparison'] = out_df['cond_a'].str.replace(r'-\d+mb', '', regex=True) + ' vs ' + \
                           out_df['cond_b'].str.replace(r'-\d+mb', '', regex=True)
    summary = (out_df.assign(config=out_df['model_size'] + 'mb model / ' + out_df['data_size'] + 'mb data')
               .groupby(['comparison', 'config'])
               .apply(lambda g: pd.Series({
                   'languages': len(g),
                   'robust_a_better': int((g['robust'] & (g['better'] == g['cond_a'])).sum()),
                   'robust_b_better': int((g['robust'] & (g['better'] == g['cond_b'])).sum()),
                   'significant_seeds_disagree': int((g['significant'] & ~g['robust']).sum()),
                   'not_significant': int((~g['significant']).sum()),
               })))
    print("\nSummary across languages (a = first condition of the comparison):")
    print(summary.to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results_base', default='results/new_tokenizers')
    parser.add_argument('--lang', default=None, help='Filter to one language (e.g. eng-latn)')
    parser.add_argument('--out_dir', default=None)
    parser.add_argument('--out_file', default=None, help='Output filename (default: significance_results-{lang}.csv)')
    parser.add_argument('--prefix', default='significance_matrix_harness',
                        help='Matrix file prefix (default: the matrices of eval_harness.py --significance)')
    parser.add_argument('--vs-baseline', action='store_true',
                        help='compare each condition with the baseline only (Holm over those comparisons), '
                             'instead of every pair of conditions')
    parser.add_argument('--no-avg-orders', action='store_true',
                        help='keep the "before" and "after" word orders of an art language as two separate '
                             'conditions (default: where a matrix has both, test their per-item mean, "...-avg-...")')
    parser.add_argument('--exclude', default='',
                        help='comma-separated substrings; conditions containing any of them are left out of the '
                             'tests and of the Holm correction, e.g. "in-domain,mp-struct-bcc"')
    parser.add_argument('--setups', default='100:100',
                        help='comma-separated model size:NL-data size setups to test (default: 100:100 only)')
    args = parser.parse_args()
    run(args.results_base, lang_filter=args.lang, out_dir=args.out_dir, out_file=args.out_file,
        prefix=args.prefix, vs_baseline=args.vs_baseline, avg_orders=not args.no_avg_orders,
        exclude=[x for x in args.exclude.split(',') if x], setups=args.setups.split(','))
