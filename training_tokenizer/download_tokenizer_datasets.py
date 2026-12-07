"""
Downloads the train split from HuggingFace datasets and writes plain text
files ready for tokenizer training. Also verifies that each file's scaled
size (raw_bytes / byte_premium) matches the expected target.

Dataset naming convention:
    fpadovani/goldfish-{lang}-{size}mb  ->  tokenizer_training_datasets/{lang}_{size}mb.txt
    e.g. fpadovani/goldfish-eng-latn-10mb  ->  eng_latn_10mb.txt

Usage (from training_tokenizer/):
    python3 download_tokenizer_datasets.py
"""

import codecs
import os
from datasets import load_dataset

OUTPUT_DIR = 'tokenizer_training_datasets'
BYTE_PREMIUMS_PATH = 'byte_premiums.tsv'
HF_USER = 'fpadovani'

LANGS = [
    'eng_latn', 'swe_latn', 'dan_latn', 'zho_hans', 'jpn_jpan',
    'ita_latn', 'swa_latn', 'tur_latn', 'eus_latn', 'isl_latn',
    'rus_cyrl', 'heb_hebr', 'hin_deva', 'ind_latn', 'urd_arab', 
    'nld_latn', 'tam_taml', 'arb_arab', 'nor_latn'
]

SIZES = ['10mb', '100mb']

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load byte premiums.
with codecs.open(BYTE_PREMIUMS_PATH, 'rb', encoding='utf-8') as f:
    lines = f.read().strip().split('\n')[1:]
byte_premiums = {p[0]: float(p[1]) for p in (l.split('\t') for l in lines)}

for lang in LANGS:
    for size in SIZES:
        outpath = os.path.join(OUTPUT_DIR, f'{lang}_{size}.txt')
        if os.path.isfile(outpath):
            print(f'Already exists, skipping: {outpath}')
        else:
            lang_dashed = lang.replace('_', '-')
            dataset_name = f'{HF_USER}/goldfish-{lang_dashed}-{size}'
            print(f'Downloading {dataset_name} ...')
            try:
                ds = load_dataset(dataset_name, split='train')
            except Exception as e:
                print(f'  ERROR loading {dataset_name}: {e}')
                continue

            with codecs.open(outpath, 'wb', encoding='utf-8') as f:
                for example in ds:
                    text = example['text'].strip()
                    if text:
                        f.write(text + '\n')
            print(f'  Written: {outpath} ({len(ds)} rows)')

        # Verify size.
        byte_premium = byte_premiums.get(lang, 1.0)
        target_mb = int(size.replace('mb', ''))
        raw_bytes = os.path.getsize(outpath)
        scaled_mb = (raw_bytes / byte_premium) / 1e6
        raw_mb = raw_bytes / 1e6
        status = 'OK' if abs(scaled_mb - target_mb) / target_mb < 0.15 else 'MISMATCH'
        print(f'  [{status}] {lang} {size}: '
              f'raw={raw_mb:.2f}MB / byte_premium={byte_premium:.3f} '
              f'=> scaled={scaled_mb:.2f}MB (target={target_mb}MB)')

print('\nDone! Run: python3 train_tokenizers.py')
