"""Geçici yedek: HRAG-01/02 (loader, retriever'lar) gelene kadar kartın kendi başına
çalışması için. Gerçek modüller gelince experiments_fatih.py ve __main__ onları kullanır."""
from __future__ import annotations

import re

from ..base import BaseRetriever
from ..types import Corpus, Dataset, Queries, Qrels, Ranking


def load_scifact() -> Dataset:
    import ir_datasets
    d = ir_datasets.load("beir/scifact/test")
    corpus: Corpus = {x.doc_id: {"title": x.title, "text": x.text} for x in d.docs_iter()}
    queries: Queries = {q.query_id: q.text for q in d.queries_iter()}
    qrels: Qrels = {}
    for r in d.qrels_iter():
        qrels.setdefault(r.query_id, {})[r.doc_id] = r.relevance
    return Dataset(corpus, queries, qrels, "beir/scifact/test")


def _tok(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


class SimpleBM25(BaseRetriever):
    def index(self, corpus: Corpus) -> None:
        from rank_bm25 import BM25Okapi
        self.ids = list(corpus)
        self.bm = BM25Okapi([_tok(f"{corpus[i]['title']} {corpus[i]['text']}") for i in self.ids],
                            k1=1.2, b=0.75)

    def search(self, query: str, top_k: int = 100) -> Ranking:
        import numpy as np
        s = self.bm.get_scores(_tok(query))
        idx = np.argsort(-s)[:top_k]
        return [(self.ids[i], float(s[i])) for i in idx]


class SimpleDense(BaseRetriever):
    """numpy ile kaba kuvvet (faiss+torch çakışmasından kaçınmak için)."""

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5"):
        self.model_name = model
        self._m = None

    def _model(self):
        if self._m is None:
            from sentence_transformers import SentenceTransformer
            self._m = SentenceTransformer(self.model_name, device="cpu")
        return self._m

    def index(self, corpus: Corpus) -> None:
        self.ids = list(corpus)
        import numpy as np
        from pathlib import Path
        cache = Path(__file__).resolve().parents[3] / "results" / "cache_dense_emb.npy"
        if cache.exists() and np.load(cache).shape[0] == len(self.ids):
            self.emb = np.load(cache)
            return
        txt = [f"{corpus[i]['title']} {corpus[i]['text']}" for i in self.ids]
        self.emb = self._model().encode(txt, batch_size=32, normalize_embeddings=True,
                                        show_progress_bar=False)
        np.save(cache, self.emb)

    def search(self, query: str, top_k: int = 100) -> Ranking:
        import numpy as np
        q = self._model().encode(
            ["Represent this sentence for searching relevant passages: " + query],
            normalize_embeddings=True)[0]
        s = self.emb @ q
        idx = np.argsort(-s)[:top_k]
        return [(self.ids[i], float(s[i])) for i in idx]


class SimpleHybrid(BaseRetriever):
    def __init__(self, a: BaseRetriever, b: BaseRetriever, rrf_k: int = 60):
        self.a, self.b, self.rrf_k = a, b, rrf_k

    def index(self, corpus: Corpus) -> None:
        self.a.index(corpus)
        self.b.index(corpus)

    def search(self, query: str, top_k: int = 100) -> Ranking:
        sc: dict[str, float] = {}
        for r in (self.a.search(query, 100), self.b.search(query, 100)):
            for rank, (d, _) in enumerate(r, 1):
                sc[d] = sc.get(d, 0.0) + 1.0 / (self.rrf_k + rank)
        return sorted(sc.items(), key=lambda x: -x[1])[:top_k]
