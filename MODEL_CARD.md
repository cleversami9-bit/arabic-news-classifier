# Model card — Arabic news classifier

## What it is

A text classifier that labels an Arabic news article with one of seven
categories: Tech, Finance, Politics, Religion, Medical, Culture, Sports. TF-IDF (word unigrams and bigrams, sublinear
term frequency, L2 normalised) into a linear model trained with the logistic
loss. It is a strong classical baseline, not a transformer.

## Data

- SANAD (Arabic news), 35,452 articles, downloaded by
  `fetch_data.py` from the public `arbml/SANAD` dataset.
- Split: 80% train / 20% test, stratified by category, seed 42.
- Class balance in the corpus: {'Culture': 1687, 'Finance': 9839, 'Medical': 4862, 'Politics': 5119, 'Religion': 1881, 'Sports': 7389, 'Tech': 4675}.

## Measured performance (held-out 20%)

| | value |
| --- | --- |
| accuracy | 0.9468 |
| macro F1 | 0.9386 |

| category | precision | recall | F1 | support |
| --- | --- | --- | --- | --- |
| Tech | 0.934 | 0.927 | 0.931 | 935 |
| Finance | 0.938 | 0.948 | 0.943 | 1968 |
| Politics | 0.900 | 0.922 | 0.911 | 1024 |
| Religion | 0.978 | 0.963 | 0.971 | 376 |
| Medical | 0.953 | 0.969 | 0.961 | 973 |
| Culture | 0.944 | 0.798 | 0.865 | 337 |
| Sports | 0.989 | 0.990 | 0.990 | 1478 |

## Intended use and limits

- Intended for routing and triage of Arabic news text, and as a baseline any
  stronger model must beat.
- Trained on news from one corpus with a fixed category set. Articles outside
  those categories get forced into one of them — there is no "other" class.
- Bag-of-words means no word order, no sarcasm, no long-range context; it also
  picks up publisher-specific vocabulary.
- No drift monitoring and no per-source fairness evaluation. Do not use it to
  make decisions about people.
