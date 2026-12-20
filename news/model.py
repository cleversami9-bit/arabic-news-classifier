"""TF-IDF + linear classifier, plus the export used by the browser demo."""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline

from .text import STOPWORDS, tokenize


def build_pipeline(max_features: int = 150_000, seed: int = 0,
                   ngram_range: tuple[int, int] = (1, 1)) -> Pipeline:
    """Sublinear TF-IDF over my own tokeniser, then a logistic-loss linear model."""
    vectorizer = TfidfVectorizer(
        analyzer=tokenize,            # a function, so the demo can mirror it exactly
        lowercase=False, preprocessor=None, tokenizer=None, token_pattern=None,
        ngram_range=ngram_range, min_df=3, max_features=max_features,
        sublinear_tf=True, norm="l2",
    )
    classifier = SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=20,
                               tol=1e-4, random_state=seed)
    return Pipeline([("tfidf", vectorizer), ("clf", classifier)])


def export_for_browser(pipeline: Pipeline, max_terms: int = 8000) -> dict:
    """Keep the strongest terms per class and flatten everything to plain numbers."""
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["clf"]
    vocabulary = vectorizer.vocabulary_
    idf = vectorizer.idf_
    classes = list(classifier.classes_)
    coefficients = classifier.coef_
    intercepts = classifier.intercept_

    strength = np.abs(coefficients).max(axis=0)
    keep = np.sort(np.argsort(-strength)[:max_terms])
    terms = vectorizer.get_feature_names_out()

    return {
        "classes": classes,
        "intercepts": [round(float(v), 6) for v in intercepts],
        "terms": [str(terms[i]) for i in keep],
        "idf": [round(float(idf[i]), 6) for i in keep],
        "weights": [[round(float(coefficients[c][i]), 6) for c in range(len(classes))]
                    for i in keep],
        "stopwords": sorted(STOPWORDS),
        "vocabulary_size": len(vocabulary),
        "kept_terms": int(len(keep)),
    }


def predict_from_export(export: dict, text: str) -> tuple[str, dict[str, float]]:
    """The demo's arithmetic in Python, so a test can check it against sklearn."""
    index = {term: i for i, term in enumerate(export["terms"])}
    counts: dict[str, int] = {}
    for token in tokenize(text):
        if token in index:
            counts[token] = counts.get(token, 0) + 1
    vector = np.zeros(len(export["terms"]))
    for term, count in counts.items():
        vector[index[term]] = (1 + np.log(count)) * export["idf"][index[term]]
    norm = np.linalg.norm(vector)
    if norm:
        vector /= norm
    scores = np.asarray(export["weights"]).T @ vector + np.asarray(export["intercepts"])
    scores -= scores.max()
    probabilities = np.exp(scores) / np.exp(scores).sum()
    best = int(np.argmax(probabilities))
    return export["classes"][best], {c: float(p) for c, p in zip(export["classes"], probabilities)}
