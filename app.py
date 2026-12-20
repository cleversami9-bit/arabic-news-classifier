"""FastAPI service: classify Arabic news text."""
from __future__ import annotations

from pathlib import Path

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_PATH = Path("models/classifier.joblib")
app = FastAPI(title="Arabic news classifier", version="0.1.0",
              description="TF-IDF + linear model over the SANAD Arabic news corpus (7 categories).")

def load_pipeline():
    """Load the trained model, or train on the committed sample if it is absent."""
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    from news.data import load_sample
    from news.model import build_pipeline
    frame = load_sample()
    pipeline = build_pipeline(max_features=50_000).fit(frame["text"], frame["category"])
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    return pipeline


PIPELINE = load_pipeline()


class Article(BaseModel):
    text: str = Field(..., min_length=10, max_length=20000,
                      examples=["أعلن البنك المركزي اليوم عن رفع أسعار الفائدة بواقع 25 نقطة أساس."])


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "categories": list(PIPELINE.classes_),
            "vocabulary": len(PIPELINE.named_steps["tfidf"].vocabulary_)}


@app.post("/classify")
def classify(article: Article) -> dict:
    probabilities = PIPELINE.predict_proba([article.text])[0]
    ranked = sorted(zip(PIPELINE.classes_, probabilities.tolist()),
                    key=lambda pair: -pair[1])
    return {"category": ranked[0][0],
            "confidence": round(ranked[0][1], 4),
            "ranking": [{"category": c, "probability": round(p, 4)} for c, p in ranked]}
