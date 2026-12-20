import json
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from news.data import LABELS, load_sample, summary
from news.model import build_pipeline, export_for_browser, predict_from_export
from news.text import normalize, tokenize
from news.train import evaluate

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def sample():
    return load_sample()


@pytest.fixture(scope="module")
def small_pipeline(sample):
    train = sample.groupby("category", group_keys=False).head(180)
    pipeline = build_pipeline(max_features=20_000, seed=0)
    pipeline.fit(train["text"], train["category"])
    return pipeline, train


def test_normalisation_folds_arabic_forms():
    assert normalize("الأَخْبَار") == "الاخبار"
    assert normalize("مدرسة") == "مدرسه"
    assert normalize("مصطفى") == "مصطفي"


def test_tokeniser_drops_stopwords_and_short_tokens():
    tokens = tokenize("قال وزير المالية في مؤتمر إن النمو في")
    assert "قال" not in tokens and "في" not in tokens
    assert "وزير" in tokens and "الماليه" in tokens  # ta marbuta folds to ha
    assert all(len(t) > 1 for t in tokens)


def test_sample_covers_every_category(sample):
    info = summary(sample)
    assert info["articles"] > 1500
    assert set(info["per_category"]) == set(LABELS)
    assert min(info["per_category"].values()) >= 90


def test_pipeline_trains_and_predicts(small_pipeline):
    pipeline, train = small_pipeline
    probabilities = pipeline.predict_proba(train["text"].head(10))
    assert probabilities.shape == (10, len(LABELS))
    assert abs(probabilities.sum(axis=1) - 1).max() < 1e-6


def test_evaluate_reports_every_metric(small_pipeline):
    pipeline, train = small_pipeline
    predictions = pipeline.predict(train["text"].head(200))
    metrics = evaluate(train["category"].head(200), predictions)
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert set(metrics["per_class"]) >= set(LABELS)
    assert len(metrics["confusion"]) == len(LABELS)


def test_export_matches_the_pipeline(small_pipeline):
    """The browser demo re-implements the scoring; check it agrees with sklearn."""
    pipeline, train = small_pipeline
    export = export_for_browser(pipeline, max_terms=3000)
    assert export["kept_terms"] == 3000
    assert export["classes"] == list(pipeline.classes_)
    agree = 0
    texts = train["text"].head(30).tolist()
    for text in texts:
        label, _ = predict_from_export(export, text)
        agree += int(label == pipeline.predict([text])[0])
    assert agree >= 27, f"only {agree}/30 agreed"


def test_committed_export_is_well_formed():
    export = json.loads((ROOT / "docs" / "model.json").read_text(encoding="utf-8"))
    assert set(export["classes"]) == set(LABELS)
    assert len(export["terms"]) == len(export["idf"]) == len(export["weights"])
    assert all(len(row) == len(LABELS) for row in export["weights"])
    assert export["stopwords"]


def test_cli_predict_prints_a_label():
    out = subprocess.run([sys.executable, "-m", "news", "predict", "--json",
                          "--text", "أعلن البنك المركزي عن رفع أسعار الفائدة اليوم."],
                         cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    payload = json.loads(out.stdout)
    assert payload[0]["category"] in LABELS
    assert 0 <= payload[0]["confidence"] <= 1


def test_api_classify_and_health():
    from app import app
    client = TestClient(app)
    health = client.get("/health").json()
    assert health["status"] == "ok"
    assert set(health["categories"]) == set(LABELS)
    response = client.post("/classify", json={
        "text": "أعلن البنك المركزي اليوم عن رفع أسعار الفائدة بواقع 25 نقطة أساس بعد اجتماع اللجنة."})
    body = response.json()
    assert body["category"] in LABELS
    assert len(body["ranking"]) == len(LABELS)
    assert body["ranking"][0]["probability"] >= body["ranking"][-1]["probability"]


def test_api_rejects_short_text():
    from app import app
    client = TestClient(app)
    assert client.post("/classify", json={"text": "قصير"}).status_code == 422
