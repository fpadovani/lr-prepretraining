# Between Circuits and Chomsky: Pre-pretraining on Formal Languages Imparts Linguistic Biases

This repository started from, and is inspired by, ["Between Circuits and Chomsky: Pre-pretraining
on Formal Languages Imparts Linguistic Biases"](https://arxiv.org/abs/2502.19249) (Hu et al., ACL
2025) and its [original codebase](https://github.com/michahu/pre-pretraining) — see
[Citation](#citation) below.

---

# Current work (this fork)

Everything below documents the experiments' extension that was built on top of the base repo above. 
There are three clusters of experiments which share the same logic of model pre-training on a certain formal/artificial language + training on natural language, but differ in the pretraining data formalization. For all of them we use the same trainer (`train.py`) and evaluator (`eval_harness.py`):

| Track | Results land in | Question it answers |
|---|---|---|
| **1. Formal Language (k-shuffle-dyck) PPT** | `results/new_tokenizers/` | Does pre-training on a formal language (vs. in-domain text) lower the natural-language validation loss and improve benchmark accuracy across natural languages? And how do model size and training data size modulate this? |
| **2. Artificial-language PPT** | `results/art_lang_final/` | Does an artificial language tailored to a target language's typological word order transfer meaningfully for learning, compared to a mismatched one? |
| **3. MP-STRUCT PPT** | `results/mp_struct{,_core,_bcc}/` | Does PPT on structured formal languages (MP-STRUCT, its core subset, and the language-specific BCC version) transfer to natural-language learning? |

## 0. Environment setup (do this first)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt  
```

## 1. Pre-pretraining data (`data/`)

`data/` (not tracked in git) holds the formal-language PPT corpora we reuse from previous studies. Generate them
before tokenizing, at the paths the scripts expect:

| PPT data | Generate with | Expected path |
|---|---|---|
| k-Shuffle-Dyck | `src/grammar.py` in this repo (fork of [michahu/pre-pretraining](https://github.com/michahu/pre-pretraining)), see [Part 1](#part-1--formal-language-k-shuffle-dyck-ppt) | `data/shuff_dyck_512/dyck_sequences_cross_serial_64_0.51.txt` |
| MP-STRUCT | [osekilab/LAD-PPT](https://github.com/osekilab/LAD-PPT) | `data/mp_struct/mp_struct_ids_600000_512.txt`, `data/mp_struct/vocab.json` |
| MP-STRUCT-CORE | [osekilab/LAD-PPT](https://github.com/osekilab/LAD-PPT) | `data/mp_struct_core/mp_struct_core_ids.txt` |
| MP-STRUCT-BCC | [osekilab/MP-STRUCT-BCC](https://github.com/osekilab/MP-STRUCT-BCC) | `data/bcc/bcc_{english,dutch,chinese}_ids.txt` |

The artificial-language corpora (Part 2) are generated in a separate repository and stored under
`artificial_languages/`.


## Part 1 — Formal Language (k-Shuffle-Dyck) PPT

19 languages (English, Turkish, Dutch, Chinese, Japanese, Danish, Russian, Hindi, Hebrew, Icelandic,
Indonesian, Urdu, Basque, Swahili, Italian, Swedish, Tamil, Arabic, Norwegian) × 2 Goldfish model
sizes `<m>` (10mb, 100mb; [Chang et al., 2024](https://arxiv.org/abs/2408.10441)) × 2 tokenizer/data
sizes `<d>` (10mb, 100mb) × 3 seeds (10, 455, 3407) × 3 conditions. Every model is trained from random
init with the Goldfish `<m>`mb architecture; the paper table uses `<m>:<d>` = `100:100`.

| Condition | PPT (500 steps; NL training starts from `checkpoint-500`) | NL model on the Hub (`…_seed<N>`) |
|---|---|---|
| Baseline | none | `<lang>-<m>mb-<d>mb` |
| k-Shuffle-Dyck | Dyck sequences (k=64, 512 tokens per row), not packed | `<lang>-<m>mb-after-ppt-shuff-dyck-<d>mb-ckpt500` |
| In-domain (Dp) | held-out text of the same language, packed: bfd + flash attention + `--isolate_packed` ("bfdiso") | `<lang>-<m>mb-after-ppt-Dp-<d>mb-packed-bfdiso-ckpt500` |

`<d>` is the tokenizer (`fpadovani/goldfish-tokenizer-<lang>-<d>mb`) used for both the PPT and the NL
data, and the size of the NL training data. Dyck data is generated once and tokenized with each
language's tokenizer (its integers are read as text):
```bash
python -m src.grammar generate_shuff_dyck --file_dir data/shuff_dyck_512 \
    --num_symbols 64 --n 300000 --target_length 512 --p 0.51   # the file used has 300,000 rows
```

### Pipeline

Run from the repo root; scripts are in `scripts_clean_colossus/shuff-dyck/`. Tokens are read from
`secrets.env` (repo root, not in git): `HF_TOKEN_FPADOVANI`, `HF_TOKEN_FRANCESCA`, `WANDB_API_KEY_SHARED`.
All steps skip what is already on the Hub. `<lang>` = Goldfish code (e.g. `isl_latn`).

1. **Download** NL train/valid and the in-domain Dp split (1000mb) from Goldfish `fish-food`:
   ```bash
   bash scripts_clean_colossus/shuff-dyck/01_download_data_from_fishfood.sh Icelandic 10 1     # <train_mb> <valid_mb> [dp_mb]
   bash scripts_clean_colossus/shuff-dyck/01_download_data_from_fishfood.sh Icelandic 100 10
   ```
   → `fpadovani/goldfish-<lang>-<size>mb`, `fpadovani/goldfish-Dp-<language>-<size>mb`

2. **Tokenizers** (SentencePiece unigram, 50k vocab), from `training_tokenizer/`. The SentencePiece →
   Hugging Face conversion is Chang et al.'s
   [`word-acquisition-language-models`](https://github.com/tylerachang/word-acquisition-language-models),
   a git submodule: clone with `git clone --recursive` or run `git submodule update --init`.
   ```bash
   python3 download_tokenizer_datasets.py   # train split of step 1 -> tokenizer_training_datasets/
   python3 train_tokenizers.py              # -> tokenizers/monolingual/<lang>_<size>mb/
   python3 push_tokenizers_to_hub.py        # -> fpadovani/goldfish-tokenizer-<lang>-<size>mb
   ```

3. **Tokenize** NL, Dp and Dyck with the `<size>`mb tokenizer (truncation 512):
   ```bash
   bash scripts_clean_colossus/shuff-dyck/02_tokenize.sh goldfish-models/<lang>_<size>mb
   bash scripts_clean_colossus/shuff-dyck/02_tokenize_all.sh                 # all languages × sizes
   ```
   → `fpadovani/goldfish-<lang>-<size>mb-tokenized`, `fpadovani/goldfish-Dp-<language>-<size>mb-tokenized`,
   `fpadovani/shuff-dyck-<lang>-<size>mb`

4. **PPT** — on Colossus (bfdiso needs flash attention). For model size `<m>`: Dyck and Dp, each with
   the same-size and the other-size tokenizer, 3 seeds:
   ```bash
   bash scripts_clean_colossus/shuff-dyck/03_prepretrain.sh goldfish-models/<lang>_<m>mb
   bash scripts_clean_colossus/shuff-dyck/03_prepretrain_all.sh [<lang> ...]   # both sizes, default all 19
   ```
   → `fpadovani/<lang>-<m>mb-ppt-shuff-dyck-<d>mb_seed<N>`,
   `francesca9805/<lang>-<m>mb-ppt-Dp-<d>mb-packed-bfdiso_seed<N>`. Env: `PPT=dyck|dp`, `SEEDS`.

5. **NL training** — 10 epochs, effective batch 32, not packed, no flash attention (runs on Habrok too).
   For model size `<m>`: 6 runs per seed (Dyck, Dp, baseline × `<d>` = 10mb, 100mb):
   ```bash
   bash scripts_clean_colossus/shuff-dyck/04_train.sh goldfish-models/<lang>_<m>mb
   bash scripts_clean_colossus/shuff-dyck/04_train_lang.sh <lang>                  # both sizes
   for L in eng_latn tur_latn ...; do                                                # Habrok, one job per language
       sbatch scripts_clean_colossus/shuff-dyck/04_train_all_habrok.sh "$L"
   done
   ```
   Env: `NL=dyck|dp|baseline`, `SEEDS`. New runs are pushed to `francesca9805`; most existing Dyck and
   baseline runs are on `fpadovani`, so finished runs are looked up on both.

6. **Evaluate** with `eval_harness.py` (validation loss, the language's BLiMP-style benchmark, MultiBLiMP):
   ```bash
   bash scripts_clean_colossus/shuff-dyck/05_evaluation.sh [<lang> ...]           # default all 19
   ```
   → `results/new_tokenizers/<seed>/<lang>-<m>mb/{baseline,after-shuff-dyck,after-in-domain}-<d>mb…/checkpoint-<step>/`.
   Env: `CONDS`, `SEEDS`, `MODEL_SIZES`, `DATA_SIZES`, `DRY_RUN=1`.

### Adding a language
1. Pick its Goldfish code (`lang` column of `goldfish_data_info.tsv`, e.g. `tam_taml`).
2. Add it to the `case` statements of `01_download_data_from_fishfood.sh`, `02_tokenize.sh` and
   `03_prepretrain.sh`; to the language lists of `02_tokenize_all.sh`, `03_prepretrain_all.sh`,
   `04_train_all_habrok.sh` and `05_evaluation.sh`; and to `LANGS` in `training_tokenizer/download_tokenizer_datasets.py`.
3. Add a minimal-pairs benchmark to `BENCHMARKS` (Hub) or `LOCAL_BENCHMARKS` (`eval_files/`) in
   `eval_harness.py`, and its MultiBLiMP config to `MULTIBLIMP` if there is one.
4. Run steps 1–6.

---

## Part 2 — Artificial-Language PPT experiments

Instead of PPT on k-Shuffle-Dyck or in-domain text, these experiments pre-train on a **fully synthetic artificial language** with a simple, controlled lexicon, generated to match the word-order typology of a specific target natural language. All corpus *generation* lives in a separate repository —
[`fpadovani/artificial-languages-generation`](https://github.com/fpadovani/artificial-languages-generation) — see it for how the corpora are built; this repo only tokenizes, pre-trains, and trains on the resulting data, saved locally under `artificial_languages/`.

**Method**: following [White & Cotterell (2021)](https://aclanthology.org/2021.acl-long.38/), we use the same 6 WALS word-order properties they do, and for each target natural language in our set infer the corresponding switch direction (Left/Right) per property. Generating a corpus with those switches set gives an artificial language with a simple lexicon but a target language's word order.

<!-- 
**Hypothesis**: PPT on an artificial language matching a target's word order should give a better training signal for that target than a typologically mismatched one — e.g. PPT on an English-like artificial language should transfer better to English NL than to Japanese NL, and a Japanese-like one should transfer better to Japanese NL than to English NL. We test this by PPT-ing on each variant once, then fine-tuning on both English and Japanese NL (among other targets) and comparing loss / BLiMP accuracy.
-->

**Conditions** (22 language × word-order pairs: Basque, Swahili and Chinese in both orders, Japanese and
Tamil `after`, the others `before`; 3 seeds 10/455/3407; 100mb model, 100mb NL data):

| Variant | Lexical distribution | Hub dataset (600k rows) | NL model on the Hub (`…_seed<N>`) |
|---|---|---|---|
| `uniform-newlex` | uniform | `francesca9805/art-lang-uniform-<language>-<wo>` | `francesca9805/<lang3>-100mb-after-wc-uniform-newlex-<wo>-ckpt500-packed-bfdiso` |
| `zipf-newlex` | Zipfian | `francesca9805/art-lang-zipfian-<language>-<wo>` | `…-after-wc-zipf-newlex-<wo>-ckpt500-packed-bfdiso` |
| `loglinear-newlex` | log-linear | `francesca9805/art-lang-loglinear-<language>-<wo>` | `…-after-wc-loglinear-newlex-<wo>-ckpt500-packed-bfdiso` |

**Tokenizer**: one word-level tokenizer (vocab 1379) shared by all corpora,
`fpadovani/artificial-lang-tokenizer-new-lexicon` (local copy `tokenizers/artificial_lang_tokenizer_new_lexicon`),
built with `src/build_artificial_lang_tokenizer.py` (HF `WordLevel` + `Whitespace`, with `[CLS]`/`[SEP]`/`<pad>`/`<unk>`
as the Goldfish tokenizers):
```bash
python src/build_artificial_lang_tokenizer.py --txt_file artificial_languages/<one corpus>.txt \
    --output_dir tokenizers/artificial_lang_tokenizer_new_lexicon --hub_repo fpadovani/artificial-lang-tokenizer-new-lexicon
```

### Pipeline

Run from the repo root; scripts are in `scripts_clean_colossus/art-lang/`, tokens from `secrets.env`
(`HF_TOKEN_FRANCESCA`, `WANDB_API_KEY_SHARED`). Every step skips what is already on the Hub / in `results/`.

1. **Tokenize** the corpora (`artificial_languages/target_samples_newlex_{uniform,zipf_1,log_linear}_600k/*.txt`,
   e.g. `English_complBefore_01110101.txt` → `…-english-before`) and push them:
   ```bash
   bash scripts_clean_colossus/art-lang/02_tokenize_artificial_lang.sh            # all 3 variants
   bash scripts_clean_colossus/art-lang/02_tokenize_artificial_lang.sh --new-lexicon-loglinear-600k   # one variant
   ```

2. **PPT** — on Colossus (bfdiso needs flash attention). Goldfish `eng_latn_100mb` architecture, random init,
   500 steps, bsz 16 × grad_accum 2, lr 5e-4, warmup 1000, packed: bfd + `--isolate_packed`:
   ```bash
   bash scripts_clean_colossus/art-lang/03b_prepretrain_art_lang.sh [wandb_project] [lang3]   # all variants, all pairs
   VARIANTS="loglinear-newlex" bash scripts_clean_colossus/art-lang/03b_prepretrain_art_lang.sh new-tokenizers eus
   ```
   → `francesca9805/ppt-wc-<variant>-<lang3>-<wo>-100mb-packed-bfdiso_seed<N>` (`checkpoint-500`)

3. **NL training** — from `checkpoint-500` of the same variant, word order and seed; embeddings resampled for the
   language's 100mb tokenizer (`--reinit_embeddings`); 10 epochs on `fpadovani/goldfish-<lang>-100mb-tokenized`,
   not packed, no flash attention (runs on Habrok too):
   ```bash
   bash scripts_clean_colossus/art-lang/04b_train_art_lang.sh goldfish-models/<lang>_100mb      # 3 variants × word orders × 3 seeds
   sbatch scripts_clean_colossus/art-lang/04b_train_art_lang_slurm.sh goldfish-models/<lang>_100mb
   ```
   Env: `CONDITIONS` (variants), `SEEDS`.

4. **Evaluate** every checkpoint with `eval_harness.py --model <repo> --seed <N>` (loss, the language's benchmark,
   MultiBLiMP, `mb_wordorder`), into `results/art_lang_final/<seed>/<lang>-100mb/after-wc-<variant>-<wo>-100mb-packed-bfdiso/`:
   ```bash
   bash scripts_clean_colossus/art-lang/eval_art_lang.sh [<lang>]                   # default all 198 models
   sbatch scripts_clean_colossus/art-lang/eval_art_lang_habrok.sh <lang>            # Habrok, one job per language
   ```
   Env: `DRY_RUN=1` (list the models), `STEP_MULTIPLE=<N>` (new checkpoints only every N steps + the last).

Earlier art-lang experiments (seed-66/77 grammars, Dutch sanity check, older evaluation scripts) are kept in
`scripts_clean_colossus/art-lang/old_experiments/` and are not used in the paper.

---

## Part 3 — MP-STRUCT PPT

PPT on the structured formal languages of [osekilab/LAD-PPT](https://github.com/osekilab/LAD-PPT) and
[osekilab/MP-STRUCT-BCC](https://github.com/osekilab/MP-STRUCT-BCC) (corpora: see [Pre-pretraining data](#1-pre-pretraining-data-data)),
tokenized with each language's own Goldfish tokenizer, as k-Shuffle-Dyck. 100mb model, 100mb NL data, seeds 10/455/3407.
Every script takes `PPT_VARIANT`:

| `PPT_VARIANT` | Languages | Corpus | NL model on the Hub (`francesca9805/…_seed<N>`) | Results |
|---|---|---|---|---|
| `mp-struct` (default) | all 19 | `data/mp_struct/mp_struct_ids_600000_512.txt` | `<lang>-100mb-after-ppt-mp-struct-100mb-ckpt500` | `results/mp_struct/` |
| `mp-struct-core` | all 19 | `data/mp_struct_core/mp_struct_core_ids.txt` | `<lang>-100mb-after-ppt-mp-struct-core-100mb-ckpt500` | `results/mp_struct_core/` |
| `mp-struct-bcc` | eng, nld, zho | `data/bcc/bcc_{english,dutch,chinese}_ids.txt` | `<lang>-100mb-after-ppt-mp-struct-bcc-100mb-ckpt500` | `results/mp_struct_bcc/` |

### Pipeline

Run from the repo root; scripts are in `scripts_clean_colossus/mp-struct/`, tokens from `secrets.env`
(`HF_TOKEN_FRANCESCA`, `WANDB_API_KEY_SHARED`). Every step skips what is already on the Hub / in `results/`;
`[lang_code ...]` restricts to some languages (default: all of the variant).

1. **Tokenize** the corpus with the 100mb tokenizer of each language (truncation 512)
   → `<account>/<variant>-<lang>-100mb` (new ones on `francesca9805`; the original `mp-struct` data is on `fpadovani`):
   ```bash
   PPT_VARIANT=mp-struct bash scripts_clean_colossus/mp-struct/01_tokenize_mp_struct.sh [lang_code ...]
   ```
2. **PPT** — Goldfish `<lang>_100mb` architecture, random init, 500 steps, bsz 16 × grad_accum 2, lr 5e-4,
   warmup 1000, not packed (rows are already 512 tokens) → `francesca9805/<lang>-100mb-ppt-<variant>-100mb_seed<N>` (`checkpoint-500`):
   ```bash
   PPT_VARIANT=mp-struct bash scripts_clean_colossus/mp-struct/02_prepretrain_mp_struct.sh [lang_code ...]
   ```
   `USE_FLASH_ATTENTION=False` on machines without flash-attn (e.g. Habrok).
3. **NL training** — from `checkpoint-500` of the same seed, 10 epochs on `fpadovani/goldfish-<lang>-100mb-tokenized`,
   not packed, no flash attention; checkpoints every 3000 steps (Norwegian 10000, Swahili 12000):
   ```bash
   PPT_VARIANT=mp-struct bash scripts_clean_colossus/mp-struct/03_train_nl_mp_struct.sh [lang_code ...]
   PPT_VARIANT=mp-struct sbatch scripts_clean_colossus/mp-struct/03_train_nl_mp_struct_habrok.sh <lang_code>   # Habrok, one job per language
   ```
4. **Evaluate** every checkpoint with `eval_harness.py --model <repo> --seed <N>` (loss, the language's benchmark,
   MultiBLiMP, `mb_wordorder`) into `results/<mp_struct|mp_struct_core|mp_struct_bcc>/<seed>/<lang>-100mb/after-ppt-<variant>-100mb/`:
   ```bash
   PPT_VARIANT=mp-struct bash scripts_clean_colossus/mp-struct/04_eval_mp_struct.sh [lang_code ...]
   ```
   Env: `SEEDS`, `DRY_RUN=1` (list the models).

Replace `mp-struct` by `mp-struct-core` or `mp-struct-bcc` for the other variants. `SEEDS` works in every step.

---

## Part 4 — Analysis: significance tests, paper tables and figures

All commands run from the repo root, in the `.venv`. Every number below uses, for each run, the
**checkpoint with the lowest validation loss** (among those with the benchmark result), and only
**complete** runs (last evaluated step ≥ 97% of the longest baseline run). Chinese is scored with
ZhoBLiMP SLLN-LP (`zhoblimp_uid_slln.json`, α = 0.5), every other language with summed log-probability.

### 1–3. Significance of each PPT condition vs the baseline (paper table, 135M model / 100MB data)

The significance table in the paper (`tab:sig_all_100_100`) is produced by three steps, run in this order:

```bash
# 1. score matrices: per-pair log P(good), log P(bad) of every condition, at each run's lowest-loss checkpoint
python eval_harness.py --significance --setups 100:100

# 2. Wilcoxon signed-rank test of each condition vs the baseline, Holm-corrected per language
python post_hoc_analysis/significance_test.py --vs-baseline --exclude "in-domain,mp-struct-bcc"

# 3. LaTeX table
python post_hoc_analysis/significance_table.py --all-conditions
```

| Step | Output |
|---|---|
| 1 | `results/new_tokenizers/<seed>/<lang>-100mb/significance_matrix_harness_100_100_<seed>.csv`: one matrix per language and seed, rows alternating grammatical / ungrammatical sentence, one column per condition (`<condition folder>-<step>`) |
| 2 | `results/significance_tests/significance_results_vs_baseline_significance_matrix_harness.csv` |
| 3 | `results/significance_tests/table_all_vs_baseline_100_100.tex` (needs `booktabs`, `graphicx`, `\usepackage[table]{xcolor}`) |

- **Conditions** (step 1 reads them from `results/new_tokenizers/`, `results/mp_struct/`,
  `results/mp_struct_core/`, `results/art_lang_final/`): baseline, k-Shuffle-Dyck, MP-STRUCT, MP-STRUCT-CORE,
  Uniform, Zipfian, Log-linear. Basque and Chinese have two word orders per artificial language, averaged per
  item into one condition.
- **Test** (step 2): per minimal pair, the margin log P(good) − log P(bad) is averaged over the 3 seeds;
  each condition is compared with the baseline by a Wilcoxon signed-rank test, Holm-corrected over the
  conditions of the language. A difference is **robust** (green/red in the table) if p_corr < 0.05 and all
  seeds agree on its direction.
- **`--exclude "in-domain,mp-struct-bcc"` is needed to reproduce the paper**: In-Domain and MP-STRUCT-BCC are
  not in the table, and testing them too would change the Holm correction.
- The generated table also has a column S (seeds in which the condition beats the baseline); in the paper
  that column was dropped and the headers and caption were edited by hand.
- Step 1 needs the per-checkpoint benchmark results and validation losses of all runs (Parts 1–3
  evaluations). It is resumable: rerunning only scores what is missing.

### 4. Metrics: loss ratio and benchmark Δ (`compute_loss_ratio.py`)

All the paper metrics are computed per language and setup (model size / NL data size), from the results of
Parts 1–3 (`results/new_tokenizers/`, `results/mp_struct*/`, `results/art_lang_final/`):

- **R = L_PPT / L_base**: lowest validation loss of each run, averaged over the seeds, condition / baseline
  (< 1: lower loss than the baseline). **Loss reduction** = (1 − R) × 100 %.
- **Δ** = benchmark accuracy of condition − baseline (pp), each at its lowest-loss checkpoint, paired by seed:
  Δ BLiMP (the language's own benchmark), Δ MB-SVA (`multiblimp.json`), Δ MB-WO (`mb_wordorder.json`).
- Basque and Chinese art-lang values are the mean of the two word orders.

`compute_loss_ratio.py` computes them; `plot_teaser_v2.py` plots the same numbers. (`compute_efficiency_new.py`
only holds the shared helpers both import: results folders, conditions, loss files, lowest-loss checkpoint.)

### 5. Paper tables

LaTeX, printed to stdout and saved in **`results/tables/`** (need `booktabs` and `\usepackage[table]{xcolor}`):

```bash
mkdir -p results/tables
python compute_loss_ratio.py --table_main_comparison > results/tables/table_main_comparison.tex
python compute_loss_ratio.py --table_mp_variants     > results/tables/table_mp_variants.tex
python compute_loss_ratio.py --table_art_lang        > results/tables/table_art_lang.tex
```

| File | Content |
|---|---|
| `table_main_comparison.tex` | k-Shuffle-Dyck vs In-Domain against the baseline, all languages: R, loss red., Δ BLiMP, Δ MB-SVA, Δ MB-WO; one table per model size (39M, 135M), 10MB and 100MB data |
| `table_mp_variants.tex` | appendix, 135M / 100MB: one block each for MP-STRUCT, MP-STRUCT-CORE, MP-STRUCT-BCC |
| `table_art_lang.tex` | appendix, 135M / 100MB: one block each for the uniform, Zipfian, log-linear lexicon |
| `table_*_macro.tex` | the same three with `--macro-paradigm-average`: accuracy = unweighted mean of the paradigm accuracies instead of correct pairs / all pairs. R is unchanged, only the Δ columns differ |
| `results/significance_tests/table_all_vs_baseline_100_100.tex` | significance table, see §1–3 |

Only complete runs are used (`--include-incomplete` to use all). Terminal checks, no files:

```bash
python compute_loss_ratio.py eng                      # one language, every condition and setup
python compute_loss_ratio.py --compare [--cond id]    # all languages, L and R per condition
python accuracy_table_by_condition.py [--langs all]   # absolute accuracy per condition, mean ± std over seeds
                                                      #   (--bench sva|wo, --rule last|best-acc, --paradigms)
```

### 6. Paper figures

Saved as `.pdf` and `.png` in **`results/plots/`**. Scatter plots: one dot per language, x = Δ accuracy
(pp), y = loss reduction (%), halo = ±1 std of Δ over seeds, dashed lines = mean over languages.

| Figure | Command | Output |
|---|---|---|
| RQ1: k-Shuffle-Dyck and In-Domain, 2×2 matrix (39M/135M × 10MB/100MB) | `python plot_teaser_v2.py --matrix` | `teaser_v2_matrix_{dyck,id}_relative` (Δ BLiMP), `…_multiblimp_relative` (Δ MB-SVA), `…_mbwordorder_relative` (Δ MB-WO) |
| RQ2/RQ3: MP-STRUCT, -CORE, Uniform, Zipfian, Log-linear (135M / 100MB) | `python plot_teaser_v2.py --rows` | `teaser_row_variants_relative` |
| Appendix: MP-STRUCT vs MP-STRUCT-BCC on eng/nld/zho | (same command) | `teaser_bcc_relative` |
| Accuracy over training, every setup and seed | `python plot_teaser_v2.py --curves eng-latn,tur-latn --curve-metric {bench,mb,mbwo}` | `curves_<metric>_<lang>` |
| Per-paradigm Δ vs baseline (135M / 100MB), mean over seeds; filled = all seeds agree | `python plot_paradigms.py --langs rus-cyrl,swe-latn,tur-latn` | `paradigms_<lang>_dot` (+ `paradigms_<lang>.csv`) |

Options:
- `plot_teaser_v2.py`: `--metrics bench,mb,mbwo` restricts the `--matrix` x-axes; `--macro-paradigm-average` uses
  the macro accuracy (files get `_macro`).
- `plot_paradigms.py`: `--per-seed` draws one dot per seed (`paradigms_<lang>_seeds`), `--conds dyck` only some
  conditions (suffix `_dyck`), `--min-consistent 5` only paradigms with ≥ 5 consistent conditions (suffix `_top5`),
  `--ncols` / `--width` / `--row-h` for the layout.

---
