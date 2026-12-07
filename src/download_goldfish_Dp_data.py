import csv
import os

import fire
from datasets import Dataset, load_dataset

DATASET_NAME = "goldfish-models/fish-food"
DEFAULT_TSV = os.path.join(os.path.dirname(__file__), "..", "goldfish_data_info.tsv")


def _get_byte_premium(lang: str, tsv_path: str) -> float:
    with open(tsv_path) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["lang"] == lang:
                return float(row["byte_premium"])
    raise ValueError(f"Language '{lang}' not found in {tsv_path}")


def download(
    lang: str = "eng_latn",
    skip_mb: float = 11,
    target_mb: float = 1024,
    output_repo: str = None,
    tsv_path: str = DEFAULT_TSV,
):
    """Download in-distribution (Dp) goldfish data for pre-pretraining.

    Skips the first skip_mb of data (already used by the small train/valid split)
    then collects target_mb worth of in-distribution data. Both byte targets are
    scaled by the language's byte premium so non-English splits are
    content-equivalent to the requested English-MB amounts.

    Args:
        lang:        Language config in fish-food (e.g. eng_latn, tur_latn).
        skip_mb:     English-equivalent MB to skip (default 11 = 10mb train + 1mb valid).
        target_mb:   English-equivalent MB to collect (default 1024 = 1 GB).
        output_repo: HuggingFace repo to push to. Defaults to
                     fpadovani/goldfish_{lang}_Dp_{target_mb}mb.
        tsv_path:    Path to goldfish_data_info.tsv.
    """
    byte_premium = _get_byte_premium(lang, tsv_path)
    print(f"Language    : {lang}")
    print(f"Byte premium: {byte_premium:.6f}")

    skip_target   = int(skip_mb   * byte_premium * 1024 * 1024)
    collect_target = int(target_mb * byte_premium * 1024 * 1024)
    print(f"Skip target   : {skip_target   / 1024 / 1024:.3f} MB (raw bytes after scaling)")
    print(f"Collect target: {collect_target / 1024 / 1024:.3f} MB (raw bytes after scaling)")

    if output_repo is None:
        size_tag = f"{int(target_mb)}mb"
        output_repo = f"fpadovani/goldfish-Dp-{lang.replace('_', '-')}-{size_tag}"
    print(f"Output repo : {output_repo}\n")

    dataset_iter = iter(load_dataset(DATASET_NAME, lang, split="train", streaming=True))

    # Skip rows already used in the small train/valid split
    skipped_bytes = 0
    for example in dataset_iter:
        n_bytes = len(example["text"].encode("utf-8"))
        if skipped_bytes + n_bytes > skip_target:
            break
        skipped_bytes += n_bytes
    print(f"Skipped ~{skipped_bytes / 1024 / 1024:.2f} MB\n")

    # Collect in-distribution data
    rows = []
    total_bytes = 0
    for example in dataset_iter:
        text = example["text"]
        n_bytes = len(text.encode("utf-8"))
        if total_bytes + n_bytes > collect_target:
            break
        rows.append(text)
        total_bytes += n_bytes
        if len(rows) % 1000 == 0:
            print(f"Rows: {len(rows)} | Bytes: {total_bytes / 1024 / 1024:.2f} MB")

    print(f"\nTotal: {len(rows)} rows | {total_bytes / 1024 / 1024 / 1024:.3f} GB")

    dataset = Dataset.from_dict({"text": rows})
    print(dataset)
    dataset.push_to_hub(output_repo)
    print(f"\nPushed to {output_repo}")


if __name__ == "__main__":
    fire.Fire(download)
