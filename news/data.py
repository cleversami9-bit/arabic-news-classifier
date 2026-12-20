"""Load SANAD from parquet, or the committed sample CSV."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

LABELS = ["Tech", "Finance", "Politics", "Religion", "Medical", "Culture", "Sports"]
DEFAULT_PARQUET = Path(__file__).resolve().parents[1] / "data" / "sanad.parquet"
SAMPLE_CSV = Path(__file__).resolve().parents[1] / "data" / "sample.csv"


def load_full(path: str | Path = DEFAULT_PARQUET, max_rows: int | None = None) -> pd.DataFrame:
    """Stream the parquet file, optionally keeping a systematic 1-in-k sample.

    The full corpus does not fit in a 2 GB sandbox: 141,807 long Arabic
    articles cost well over a gigabyte as Python strings. ``max_rows`` keeps
    every k-th article (k = total / max_rows) so the category mix stays intact
    instead of taking the first N rows, which would be one publisher's block.
    """
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(path)
    total = parquet.metadata.num_rows
    stride = 1 if max_rows is None else max(1, round(total / max_rows))

    texts: list[str] = []
    labels: list[str] = []
    seen = 0
    for batch in parquet.iter_batches(batch_size=4000, columns=["Article", "label"]):
        columns = batch.to_pydict()
        for text, label in zip(columns["Article"], columns["label"]):
            keep = seen % stride == 0
            seen += 1
            if not keep or text is None:
                continue
            texts.append(text)
            labels.append(LABELS[int(label)])
    return pd.DataFrame({"text": texts, "category": labels})


def load_sample(path: str | Path = SAMPLE_CSV) -> pd.DataFrame:
    return pd.read_csv(path)


def summary(frame: pd.DataFrame) -> dict:
    counts = frame["category"].value_counts().to_dict()
    return {
        "articles": int(len(frame)),
        "categories": LABELS,
        "per_category": {k: int(v) for k, v in sorted(counts.items())},
        "mean_words": round(float(frame["text"].str.split().str.len().mean()), 1),
    }
