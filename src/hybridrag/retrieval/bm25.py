"""rank_bm25 kütüphanesiyle BM25 baseline."""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import List

import numpy as np
from rank_bm25 import BM25Okapi

from ..base import BaseRetriever
from ..config import BM25_B, BM25_K1, INDEX_DIR
from ..data.preprocess import doc_text_for_bm25, tokenize_for_bm25
from ..types import Corpus, Ranking

INDEX_PATH = INDEX_DIR / "bm25.pkl"


class BM25Retriever(BaseRetriever):
    def __init__(self, k1: float = BM25_K1, b: float = BM25_B):
        self.k1, self.b = k1, b
        self.doc_ids: List[str] = []
        self.bm25: BM25Okapi | None = None

    def index(self, corpus: Corpus) -> None:
        self.doc_ids = list(corpus)
        toks = [tokenize_for_bm25(doc_text_for_bm25(corpus[d])) for d in self.doc_ids]
        self.bm25 = BM25Okapi(toks, k1=self.k1, b=self.b)

    def search(self, query: str, top_k: int = 100) -> Ranking:
        scores = self.bm25.get_scores(tokenize_for_bm25(query))
        # eşit skorda doc sırası sabit kalsın diye kararlı sıralama
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [(self.doc_ids[i], float(scores[i])) for i in order]

    def save(self, path: Path = INDEX_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump({"doc_ids": self.doc_ids, "bm25": self.bm25, "k1": self.k1, "b": self.b}, f)

    @classmethod
    def load(cls, path: Path = INDEX_PATH) -> "BM25Retriever":
        with path.open("rb") as f:
            d = pickle.load(f)  # kendi ürettiğimiz dosya
        r = cls(d["k1"], d["b"])
        r.doc_ids, r.bm25 = d["doc_ids"], d["bm25"]
        return r
