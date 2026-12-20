# arabic-news-classifier

An Arabic news classifier trained on a **real corpus**: SANAD, 141,807 articles
in seven categories (Tech, Finance, Politics, Religion, Medical, Culture,
Sports). TF-IDF over an Arabic-specific tokeniser into a linear model, with a
FastAPI service, Docker, and a demo page that classifies Arabic text **in the
browser**.

- **Live demo:** https://cleversami9-bit.github.io/arabic-news-classifier/ —
  paste an Arabic article and see the seven-way probability ranking, computed
  client-side from the exported model.
- **Data:** `arbml/SANAD` on Hugging Face, downloaded by `fetch_data.py`
  (about 180 MB). A 1,620-article stratified sample is committed so tests and
  CI run offline.
- **API:** `POST /classify` with `{"text": "..."}` returns the winning category,
  its confidence and the full ranking.

## Results (reproduce with two commands)

```bash
python fetch_data.py                 # ~180 MB parquet
python -m news train --max-rows 40000
```

Held-out 20% (7,091 articles), 40,000-article systematic sample of the corpus (28,361 train):

| | value |
| --- | --- |
| accuracy | **0.9468** |
| macro F1 | 0.9386 |

| category | precision | recall | F1 | support |
| --- | --- | --- | --- | --- |
| Tech | 0.934 | 0.927 | 0.931 | 935 |
| Finance | 0.938 | 0.948 | 0.943 | 1,968 |
| Politics | 0.900 | 0.922 | 0.911 | 1,024 |
| Religion | 0.978 | 0.963 | 0.971 | 376 |
| Medical | 0.953 | 0.969 | 0.961 | 973 |
| Culture | 0.944 | 0.798 | 0.865 | 337 |
| Sports | 0.989 | 0.990 | 0.990 | 1,478 |

Why a 40,000-article sample rather than all 141,807: the full corpus does not
fit in the 2 GB sandbox this was built in (141k long Arabic articles cost well
over a gigabyte as Python strings, and pyarrow plus pandas each want a copy).
The loader takes every k-th article, so the category mix is preserved — the
sample's distribution matches the corpus. `--max-rows` is a flag, so a machine
with more memory can train on everything; the number above is what this run
produced, not an estimate.

What the errors look like: Culture has the weakest recall (0.80 — it is often
filed as Religion or Politics), and Politics has the lowest precision (0.90).
Culture is also the second-smallest class in the sample, which is exactly the
regime where a bag-of-words model loses to a contextual one.

## Protocol

- 80/20 stratified split by category, seed 42; the held-out 20% is scored once.
- The vectoriser and the classifier are fitted only on the training split (they
  live in one scikit-learn `Pipeline`, so there is no way to leak the test set).
- Tokeniser: lowercase, strip tashkeel and tatweel, fold آ أ إ ٱ → ا, ى → ي,
  ة → ه, split on non-word characters, drop stopwords and one-letter tokens.
- TF-IDF: unigrams, `min_df=3`, `max_features=150,000`, sublinear term
  frequency, L2 normalised. Classifier: SGD with the logistic loss.

Bigrams were tried first and blew the sandbox's memory while building the
vocabulary, so the shipped configuration is unigrams. That is a real limitation,
not a preference: bigrams usually add a point or two on Arabic news.

## The browser demo

`python -m news train` writes `docs/model.json`: the 8,000 strongest terms with
their IDF weights and their seven coefficients, plus the stopword list and the
intercepts. `docs/index.html` re-implements the tokeniser and the TF-IDF +
softmax arithmetic in JavaScript, so the demo classifies text without a server.

Two things are stated on the page rather than hidden: the demo only knows the
8,000 kept terms (the Python model uses up to 150,000), and it is a
demonstration of the same weights, not a different model. A test
(`test_export_matches_the_pipeline`) checks that the exported arithmetic agrees
with the sklearn pipeline on real articles — it allows 3 disagreements out of
30 because the truncated vocabulary can flip a close call.

## Run the service

```bash
pip install -r requirements.txt
python -m news train --sample          # or the full corpus, see above
uvicorn app:app --reload

curl -s localhost:8000/classify -H 'content-type: application/json' \
  -d '{"text":"أعلن البنك المركزي اليوم عن رفع أسعار الفائدة بواقع 25 نقطة أساس."}'
# {"category":"Finance","confidence":0.98...,"ranking":[...]}
```

Docker:

```bash
docker build -t arabic-news . && docker run -p 8000:8000 arabic-news
```

The image trains on the committed sample at startup (about three seconds), so
it runs without the 180 MB download. For the full-corpus model, run
`fetch_data.py` and `python -m news train --max-rows 40000` first.

## What is real, what is not

- Real corpus, real training, real evaluation. Every number above came from the
  command shown, and CI re-runs the training on the committed sample.
- The demo runs the exported weights; it is not a mock and it is not a canned
  answer — the examples are real sentences from the corpus.
- **Not** included: no transformer, no bigrams in the shipped model, no
  "other/unknown" class (every article is forced into one of the seven), no
  drift monitoring, no per-publisher fairness check. `MODEL_CARD.md` says all of
  this, including the intended use: routing and triage, not decisions about
  people.

## Layout

```
fetch_data.py        download SANAD (~180 MB)
news/text.py         Arabic normalisation + tokeniser (mirrored in JS)
news/data.py         batched parquet loader with systematic sampling
news/model.py        pipeline, browser export, export scoring
news/train.py        split, metrics, model card, export
news/__main__.py     CLI: train | predict | check-export
app.py               FastAPI /classify and /health
docs/                demo page + exported model
tests/               10 tests
```

## Tests

```bash
python -m pytest -q     # 10 tests
```

Covering normalisation and tokenisation, the sample's category coverage, that
the pipeline fits and outputs a probability distribution, the metrics report,
export-versus-pipeline agreement, the committed export's shape, the CLI, and the
API including its 422 on short text.

## License

MIT (code). SANAD is a public research corpus; check its terms before
commercial use.
