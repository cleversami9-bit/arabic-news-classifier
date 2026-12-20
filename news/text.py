"""Arabic text cleaning shared by training, the API and the browser demo.

The tokeniser is a plain function, not a regex, so the JavaScript in
``docs/index.html`` can implement exactly the same rules and get the same
scores as the Python model.
"""
from __future__ import annotations

import re

DIACRITICS = re.compile("[\u064b-\u0652\u0670\u06d6-\u06ed]")
NON_WORD = re.compile(r"[^\w\u0621-\u064a]+", re.UNICODE)

STOPWORDS = frozenset(
    """في من على الى عن مع هذا هذه ذلك تلك التي الذي الذين ان أن إن كان كانت
    ما لا لم لن قد كل بعض غير بين عند ثم أو او و هو هي هم كما لكن بل أي اي
    وقال قال اكد أكد اضاف وأضاف كما ايضا أيضا حيث بعد قبل حول خلال""".split()
)


def normalize(text: str) -> str:
    text = text.lower()
    text = DIACRITICS.sub("", text).replace("\u0640", "")
    for form in "\u0622\u0623\u0625\u0671":
        text = text.replace(form, "\u0627")
    text = text.replace("\u0649", "\u064a").replace("\u0629", "\u0647")
    return text


def tokenize(text: str) -> list[str]:
    """Normalise, split on non-word characters, drop stopwords and 1-letter tokens."""
    tokens = NON_WORD.split(normalize(text))
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]
