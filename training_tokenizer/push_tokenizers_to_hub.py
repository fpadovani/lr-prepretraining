"""
Pushes all trained tokenizers to HuggingFace Hub and adds each one to
the appropriate collection (10mb or 100mb).

Tokenizers in tokenizers/monolingual/{lang}_{size}/ are uploaded to
fpadovani/goldfish-tokenizer-{lang}-{size} and added to:
  - "Tokenizers goldfish 10mb"  for *_10mb tokenizers
  - "Tokenizers goldfish 100mb" for *_100mb tokenizers

Usage (from training_code/):
    python3 push_tokenizers_to_hub.py                          # push everything
    python3 push_tokenizers_to_hub.py tam_taml arb_arab nor_latn   # push only these lang codes
"""

import os
import sys
from transformers import AutoTokenizer
from huggingface_hub import HfApi

TOKENIZERS_DIR = 'tokenizers/monolingual'
HF_USER = 'fpadovani'

COLLECTIONS = {
    '10mb':  'Tokenizers_goldfish_10mb',
    '100mb': 'Tokenizers_goldfish_100mb',
}

api = HfApi()

# Create (or reuse) the two collections up front and store their slugs.
# This is best-effort: collection management needs a token permission (`collection.write`)
# that this repo's token doesn't have, so failures here are non-fatal — they only affect
# the "add to collection" bookkeeping below, not the actual tokenizer uploads.
collection_slugs = {}
for size, title in COLLECTIONS.items():
    try:
        collection = api.create_collection(
            title=title,
            namespace=HF_USER,
            description=f'Goldfish monolingual tokenizers trained on {size} of text.',
            private=False,
            exists_ok=True,
        )
        collection_slugs[size] = collection.slug
        print(f'Collection ready: {title}  (slug: {collection.slug})')
    except Exception as e:
        print(f'  WARNING: could not create/access collection {title}: {e}')
        print(f'  (tokenizers will still be pushed, just not added to this collection)')

print()

tokenizer_names = sorted(os.listdir(TOKENIZERS_DIR))

# Optional lang-code filters from argv, e.g. `tam_taml arb_arab nor_latn` — only
# tokenizer folders starting with one of these are pushed. No args = push everything.
lang_filters = sys.argv[1:]
if lang_filters:
    tokenizer_names = [n for n in tokenizer_names if any(n.startswith(f) for f in lang_filters)]
    print(f'Filtering to lang codes {lang_filters} -> {len(tokenizer_names)} tokenizer(s): {tokenizer_names}')
    print()

for name in tokenizer_names:
    path = os.path.join(TOKENIZERS_DIR, name)
    if not os.path.isdir(path):
        continue

    # Determine which collection this belongs to.
    size = '100mb' if name.endswith('100mb') else '10mb'

    repo_id = f'{HF_USER}/goldfish-tokenizer-{name.replace("_", "-")}'
    print(f'Pushing {name} -> {repo_id} ...')
    try:
        tokenizer = AutoTokenizer.from_pretrained(path)
        tokenizer.push_to_hub(repo_id, private=False)
        print(f'  Uploaded: https://huggingface.co/{repo_id}')

        if size in collection_slugs:
            try:
                api.add_collection_item(
                    collection_slugs[size],
                    item_id=repo_id,
                    item_type='model',
                    exists_ok=True,
                )
                print(f'  Added to collection: {COLLECTIONS[size]}')
            except Exception as e:
                print(f'  WARNING: could not add to collection {COLLECTIONS[size]}: {e}')
    except Exception as e:
        print(f'  ERROR: {e}')

print('\nAll done!')
