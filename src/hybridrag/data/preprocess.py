"""Ön işleme. Aynı fonksiyon hem dokümana hem sorguya uygulanır."""
from __future__ import annotations

import re
from functools import lru_cache
from typing import List

from ..types import Doc

_NON_ALNUM = re.compile(r"[^a-z0-9\s]")


@lru_cache(maxsize=1)
def _tools():
    from nltk.corpus import stopwords
    from nltk.stem.snowball import SnowballStemmer

    try:
        sw = frozenset(stopwords.words("english"))
    except LookupError:
        import nltk

        nltk.download("stopwords", quiet=True)
        sw = frozenset(stopwords.words("english"))
    return sw, SnowballStemmer("english")


@lru_cache(maxsize=200_000)
def _stem(tok: str) -> str:
    return _tools()[1].stem(tok)


def tokenize_for_bm25(text: str) -> List[str]:
    """küçük harf -> noktalama at -> stopword at -> Snowball stem."""
    sw, _ = _tools()
    text = _NON_ALNUM.sub(" ", text.lower())
    return [_stem(t) for t in text.split() if t not in sw]


def doc_text_for_bm25(doc: Doc) -> str:
    return doc["title"] + " " + doc["text"]


def prepare_for_dense(doc: Doc) -> str:
    """Dense model metni olduğu gibi görür (stem/stopword yok)."""
    title = doc["title"].strip()
    return f"{title}. {doc['text']}" if title else doc["text"]
