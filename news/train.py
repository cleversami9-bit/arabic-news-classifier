"""Train, evaluate and document the Arabic news classifier."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split

from .data import LABELS, load_full, load_sample, summary
from .model import build_pipeline, export_for_browser


def evaluate(y_true, y_pred) -> dict:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "per_class": classification_report(
            y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0),
        "confusion": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
    }


def model_card(report: dict) -> str:
    rows = "\n".join(
        f"| {label} | {report['test']['per_class'][label]['precision']:.3f} | "
        f"{report['test']['per_class'][label]['recall']:.3f} | "
        f"{report['test']['per_class'][label]['f1-score']:.3f} | "
        f"{int(report['test']['per_class'][label]['support'])} |"
        for label in LABELS)
    return f"""# Model card — Arabic news classifier

## What it is

A text classifier that labels an Arabic news article with one of seven
categories: {', '.join(LABELS)}. TF-IDF (word unigrams and bigrams, sublinear
term frequency, L2 normalised) into a linear model trained with the logistic
loss. It is a strong classical baseline, not a transformer.

## Data

- SANAD (Arabic news), {report['dataset']['articles']:,} articles, downloaded by
  `fetch_data.py` from the public `arbml/SANAD` dataset.
- Split: 80% train / 20% test, stratified by category, seed {report['seed']}.
- Class balance in the corpus: {report['dataset']['per_category']}.

## Measured performance (held-out 20%)

| | value |
| --- | --- |
| accuracy | {report['test']['accuracy']:.4f} |
| macro F1 | {report['test']['macro_f1']:.4f} |

| category | precision | recall | F1 | support |
| --- | --- | --- | --- | --- |
{rows}

## Intended use and limits

- Intended for routing and triage of Arabic news text, and as a baseline any
  stronger model must beat.
- Trained on news from one corpus with a fixed category set. Articles outside
  those categories get forced into one of them — there is no "other" class.
- Bag-of-words means no word order, no sarcasm, no long-range context; it also
  picks up publisher-specific vocabulary.
- No drift monitoring and no per-source fairness evaluation. Do not use it to
  make decisions about people.
"""


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Train the Arabic news classifier.")
    p.add_argument("--sample", action="store_true", help="use the committed 2k sample (fast, offline)")
    p.add_argument("--max-rows", type=int, default=None,
                   help="systematic sample size from the full corpus")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-features", type=int, default=200_000)
    p.add_argument("--report-out", default="reports/metrics.json")
    p.add_argument("--card-out", default="MODEL_CARD.md")
    p.add_argument("--export-out", default="docs/model.json")
    p.add_argument("--model-out", default="models/classifier.joblib")
    args = p.parse_args(argv)

    frame = load_sample() if args.sample else load_full(max_rows=args.max_rows)
    report = {"dataset": summary(frame), "seed": args.seed,
              "test_size": args.test_size, "source": "sample" if args.sample else "sanad"}

    X_train, X_test, y_train, y_test = train_test_split(
        frame["text"].tolist(), frame["category"].tolist(),
        test_size=args.test_size, stratify=frame["category"], random_state=args.seed)

    pipeline = build_pipeline(max_features=args.max_features, seed=args.seed)
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    report["test"] = evaluate(y_test, predictions)
    report["train_size"] = len(X_train)
    report["test_size_rows"] = len(X_test)
    report["vocabulary"] = int(len(pipeline.named_steps["tfidf"].vocabulary_))

    Path(args.report_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    Path(args.card_out).write_text(model_card(report), encoding="utf-8")
    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, args.model_out)

    export = export_for_browser(pipeline)
    Path(args.export_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.export_out).write_text(json.dumps(export, ensure_ascii=False), encoding="utf-8")

    print(json.dumps({"dataset": report["dataset"], "train_size": report["train_size"],
                      "vocabulary": report["vocabulary"],
                      "accuracy": report["test"]["accuracy"],
                      "macro_f1": report["test"]["macro_f1"],
                      "per_class_f1": {k: round(v["f1-score"], 3)
                                       for k, v in report["test"]["per_class"].items()
                                       if k in LABELS},
                      "export_terms": export["kept_terms"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
