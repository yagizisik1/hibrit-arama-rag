"""Sıfırdan BM25 (Okapi). rank_bm25 ile aynı idf ve eksi-idf düzeltmesi kullanılır."""
from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List

import numpy as np

from ..base import BaseRetriever
from ..config import BM25_B, BM25_K1
from ..data.preprocess import doc_text_for_bm25, tokenize_for_bm25
from ..types import Corpus, Ranking

EPSILON = 0.25  # rank_bm25 varsayılanı: negatif idf'ler ortalama idf'in %25'ine çekilir


class BM25Scratch(BaseRetriever):
    def __init__(self, k1: float = BM25_K1, b: float = BM25_B):
        self.k1, self.b = k1, b
        self.doc_ids: List[str] = []
        self.postings: Dict[str, List[tuple]] = {}  # terim -> [(doc_no, tf)]
        self.idf: Dict[str, float] = {}
        self.dl: np.ndarray = np.zeros(0)
        self.avgdl = 0.0

    def index(self, corpus: Corpus) -> None:
        self.doc_ids = list(corpus)
        n = len(self.doc_ids)
        self.dl = np.zeros(n)
        df: Counter = Counter()
        self.postings = {}
        for i, d in enumerate(self.doc_ids):
            tf = Counter(tokenize_for_bm25(doc_text_for_bm25(corpus[d])))
            self.dl[i] = sum(tf.values())
            for t, c in tf.items():
                df[t] += 1
                self.postings.setdefault(t, []).append((i, c))
        self.avgdl = float(self.dl.mean())
        raw = {t: math.log(n - f + 0.5) - math.log(f + 0.5) for t, f in df.items()}
        avg_idf = sum(raw.values()) / len(raw)
        self.idf = {t: (v if v >= 0 else EPSILON * avg_idf) for t, v in raw.items()}

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(len(self.doc_ids))
        norm = self.k1 * (1 - self.b + self.b * self.dl / self.avgdl)
        for t in tokenize_for_bm25(query):  # sorguda tekrar eden terim tekrar sayılır (rank_bm25 gibi)
            for i, tf in self.postings.get(t, ()):
                s[i] += self.idf[t] * tf * (self.k1 + 1) / (tf + norm[i])
        return s

    def search(self, query: str, top_k: int = 100) -> Ranking:
        s = self.scores(query)
        order = np.argsort(-s, kind="stable")[:top_k]
        return [(self.doc_ids[i], float(s[i])) for i in order]
