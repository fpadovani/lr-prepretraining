import csv
import os

import fire
from datasets import Dataset, DatasetDict, load_dataset

DATASET_NAME = "goldfish-models/fish-food"
DEFAULT_TSV = os.path.join(os.path.dirname(__file__), "..", "goldfish_data_info.tsv")


def _get_byte_premium(lang: str, tsv_path: str) -> float:
    with open(tsv_path) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["lang"] == lang:
                return float(row["byte_premium"])
    raise ValueError(f"Language '{lang}' not found in {tsv_path}")


def _collect_rows(dataset_iter, target_bytes: int, split: str):
    rows = []
    total_bytes = 0
    for example in dataset_iter:
        text = example["text"]
        n_bytes = len(text.encode("utf-8"))
        if total_bytes + n_bytes > target_bytes:
            break
        rows.append(text)
        total_bytes += n_bytes
        if len(rows) % 100 == 0:
            print(f"[{split}] Rows: {len(rows)} | Bytes: {total_bytes / 1024 / 1024:.2f} MB")
    return rows, total_bytes


def download(
    lang: str = "eng_latn",
    train_mb: float = 10,
    valid_mb: float = 1,
    output_repo: str = None,
    tsv_path: str = DEFAULT_TSV,
):
    """Download and push a goldfish language split to the HuggingFace hub.

    For non-English languages, raw byte targets are scaled by the byte premium
    from goldfish_data_info.tsv so that each split is content-equivalent to
    the requested MB of English data.

    Args:
        lang:        Language config in fish-food (e.g. eng_latn, tur_latn).
        train_mb:    Target train size in English-equivalent MB (default 10).
        valid_mb:    Target validation size in English-equivalent MB (default 1).
        output_repo: HuggingFace repo to push to. Defaults to
                     fpadovani/goldfish_{lang}_{train_mb}mb.
        tsv_path:    Path to goldfish_data_info.tsv.
    """
    byte_premium = _get_byte_premium(lang, tsv_path)
    print(f"Language : {lang}")
    print(f"Byte premium: {byte_premium:.6f}")

    train_target = int(train_mb * byte_premium * 1024 * 1024)
    valid_target = int(valid_mb * byte_premium * 1024 * 1024)
    print(f"Train target: {train_target / 1024 / 1024:.3f} MB (raw bytes after scaling)")
    print(f"Valid target: {valid_target / 1024 / 1024:.3f} MB (raw bytes after scaling)")

    if output_repo is None:
        size_tag = f"{int(train_mb)}mb"
        output_repo = f"fpadovani/goldfish-{lang.replace('_', '-')}-{size_tag}"
    print(f"Output repo: {output_repo}\n")

    dataset_iter = iter(load_dataset(DATASET_NAME, lang, split="train", streaming=True))

    train_rows, train_bytes = _collect_rows(dataset_iter, train_target, "train")
    print(f"\nTrain: {len(train_rows)} rows | {train_bytes / 1024 / 1024:.3f} MB\n")

    valid_rows, valid_bytes = _collect_rows(dataset_iter, valid_target, "valid")
    print(f"Valid:  {len(valid_rows)} rows | {valid_bytes / 1024 / 1024:.3f} MB\n")

    ds = DatasetDict({
        "train":      Dataset.from_dict({"text": train_rows}),
        "validation": Dataset.from_dict({"text": valid_rows}),
    })
    print(ds)
    ds.push_to_hub(output_repo)
    print(f"\nPushed to {output_repo}")


if __name__ == "__main__":
    fire.Fire(download)
