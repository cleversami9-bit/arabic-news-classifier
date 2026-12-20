"""CLI: python -m news train | predict | evaluate"""
from __future__ import annotations

import argparse
import json
import sys

import joblib

from .model import predict_from_export
from .train import main as train_main


def load_model(path: str):
    """Load a saved model, or train on the committed sample when it is absent."""
    from pathlib import Path

    if Path(path).exists():
        return joblib.load(path)
    from .data import load_sample
    from .model import build_pipeline
    frame = load_sample()
    pipeline = build_pipeline(max_features=50_000).fit(frame["text"], frame["category"])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    return pipeline


def cmd_predict(args) -> int:
    pipeline = load_model(args.model)
    if args.text:
        texts = [args.text]
    else:
        texts = [line.strip() for line in sys.stdin if line.strip()]
    rows = []
    for text in texts:
        probabilities = pipeline.predict_proba([text])[0]
        best = probabilities.argmax()
        rows.append({"text": text[:80], "category": pipeline.classes_[best],
                     "confidence": round(float(probabilities[best]), 4)})
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    else:
        for row in rows:
            print(f"{row['category']:<9} {row['confidence']:.3f}  {row['text']}")
    return 0


def cmd_export_check(args) -> int:
    export = json.loads(open(args.export, encoding="utf-8").read())
    pipeline = joblib.load(args.model)
    if args.texts.endswith(".csv"):
        import pandas as pd
        texts = pd.read_csv(args.texts)["text"].tolist()
    else:
        texts = [line.strip() for line in open(args.texts, encoding="utf-8") if line.strip()]
    mismatches = 0
    for text in texts:
        label, _ = predict_from_export(export, text)
        if label != pipeline.predict([text])[0]:
            mismatches += 1
    print(f"{len(texts)} texts, {mismatches} mismatches between the export and the model")
    return 0 if mismatches == 0 else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Arabic news classifier.")
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="train and export")
    t.add_argument("--sample", action="store_true")
    t.add_argument("--max-rows", type=int, default=None)
    t.add_argument("--max-features", type=int, default=200_000)
    t.add_argument("--seed", type=int, default=42)

    q = sub.add_parser("predict", help="classify text from --text or stdin")
    q.add_argument("--model", default="models/classifier.joblib")
    q.add_argument("--text")
    q.add_argument("--json", action="store_true")

    c = sub.add_parser("check-export", help="compare docs/model.json against the pipeline")
    c.add_argument("--model", default="models/classifier.joblib")
    c.add_argument("--export", default="docs/model.json")
    c.add_argument("--texts", default="data/sample.csv")

    args = p.parse_args(argv)
    if args.command == "train":
        flags = ["--max-features", str(args.max_features), "--seed", str(args.seed)]
        if args.sample:
            flags.append("--sample")
        if args.max_rows:
            flags += ["--max-rows", str(args.max_rows)]
        return train_main(flags)
    if args.command == "predict":
        return cmd_predict(args)
    return cmd_export_check(args)


if __name__ == "__main__":
    sys.exit(main())
