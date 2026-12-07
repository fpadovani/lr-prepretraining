# Frequency-effect analysis: Zipfian vs. uniform lexicon

A side experiment, separate from the main paper.

We pre-pretrain (PPT) models on artificial languages that follow **English word order**
(`English_complBefore_01110101`). The only thing we vary is the **frequency distribution of the
vocabulary**: **uniform** or **Zipfian**. We then test whether the model learns
**subject-verb number agreement** from the artificial PPT data alone, using minimal pairs.

## Models

GPT-2 with the `goldfish-models/eng_latn_100mb` config, randomly initialised, trained on 100k-sentence
artificial corpora with the shared tokenizer `fpadovani/artificial-lang-tokenizer-new-lexicon` (vocab 1379).

Hub names: `fpadovani/ppt-wc-{uniform|zipf}-newlex[-66]-eng-100mb_seed{N}`

## Seeds

There are three independent seeds:

| Seed | Values | Controls | Where it appears |
|---|---|---|---|
| **Corpus seed** | 0, 66 | which PPT training corpus was generated | model name: `newlex` = 0, `newlex-66` = 66 |
| **Init seed** | 10, 12, 13, 231, 3407, 455, 5, 657, 89, 99 | model weight initialisation | `_seed{N}` at the end of the model name |
| **Test-set seed** | 0, 42, 455 | which out-of-domain minimal-pair set was generated | `eval_dataset/english_agreement_pairs_seed{N}` and `results/new_seed{N}/` |

Training corpora, in `artificial_languages/`:

| | corpus seed 0 | corpus seed 66 |
|---|---|---|
| uniform | `target_samples_newlex_uniform/` | `target_samples_newlex_uniform_seed66/` |
| Zipfian | `target_samples_newlex_zipf_1/` | `target_samples_newlex_zipf_1_seed66/` |

Each folder has `English_complBefore_01110101.txt` (sentences) and `.jsonl` (the same sentences
with constituency trees). The regressions use the trees to find the true subject and the agreeing verb.

## Evaluation sets (`eval_dataset/`)

Each set has a `.txt` file, with grammatical and ungrammatical sentences on alternating lines, and a
`.jsonl` file with per-pair metadata (`level`, `subject_number`, `transitive`, `congruent`,
`attractor_number`, ...).

| File | Pairs | Type | Results in |
|---|---|---|---|
| `english_agreement_pairs_seed0` | 1200 | out-of-domain (no data contamination) | `results/new_seed0/` |
| `english_agreement_pairs_seed42` | 1200 | out-of-domain | `results/new_seed42/` |
| `english_agreement_pairs_seed455` | 1200 | out-of-domain | `results/new_seed455/` |
| `test_artificial_pairs_uniform_indomain` | 686 | in-domain for uniform models | `results/indomain/` |
| `test_artificial_pairs_zipf_indomain` | 643 | in-domain for Zipfian models | `results/indomain/` |

In the in-domain sets, every grammatical sentence occurs verbatim in the training corpus generated
under that lexicon's distribution.

The script that generated these sets is not in this repo.

## Results (`results/`)

- **`<model>.csv`**: one row per minimal pair and one column per checkpoint. Each value is
  Δ = log P(grammatical) − log P(ungrammatical), summed log-probability scored with minicons.
  Accuracy is the share of pairs with Δ > 0.
- **`<model>_with_freq.csv`**: the same rows with frequency features added (noun/verb frequency,
  lemma frequency, gram−ungram verb-frequency difference, number of attractors, coordinated subject,
  noun-verb co-occurrence). Produced by `add_frequencies_all()` in `regressions.ipynb`.
- **`<model>_hard_pairs.csv`**: pairs with Δ < 0 at both the first and the last checkpoint.

Notes on the results:

- **Checkpoint coverage:**
  - Most runs have checkpoints every 500 steps up to step 4000.
  - Some `-66` runs in `new_seed0/` continue to step 31,250.
  - `zipf-newlex seed13` stops at step 3500.
- **First-generation runs.** The files `eng-baseline-100mb_*` (uniform) and
  `zipf-soft1-eng-baseline-100mb_*` (Zipfian) in `new_seed0/`, and the
  `fpadovani_ppt-art-lang-newlexicon-*` files in `new_seed42/` and `new_seed455/`, come from an
  earlier set of models. The `new_seed0/` ones were scored on the seed-0 pairs **before the final
  `.` was added** to the sentences, so they are not directly comparable to the `ppt-wc-*` runs.

## Notebooks

- **`check_min_pairs_distributions.ipynb`** covers the first phase:
  - test-set vs. training-corpus frequency of the tested items
  - vocabulary coverage of the test sets
  - `evaluate_minimal_pairs()`, which produced all the CSVs in `results/`
  - delta distributions
  - first regressions on a single seed
- **`regressions.ipynb`** covers the second phase:
  - tree-based frequency and co-occurrence features for all models and test sets
  - regressions of Δ across checkpoints
  - the accuracy-curve figures `accuracy_by_mp_seed_and_distribution*.png`

`plots/` holds the per-model Δ-distribution histograms.

## Findings so far

- **Up to step 4000:** Zipfian models learn agreement (about 70–87% accuracy). Uniform models stay
  at chance (about 50%).
- **Longer runs (to step 31,250):** uniform models eventually learn agreement too. Uniform is slower,
  not incapable.
- **Frequency explains little:** frequency features have little explanatory power (R² < 0.07).
  For Zipfian models, Δ is lowered mainly by the number of attractor nouns and by coordinated
  subjects, not by how frequent the tested items are.
