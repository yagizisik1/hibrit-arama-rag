"""BM25 + Dense -> RRF. Seri ve paralel (ThreadPoolExecutor) çalışma."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from ..base import BaseRetriever
from ..config import RRF_K
from ..types import Corpus, Ranking
from .fusion import rrf_one


class HybridRetriever(BaseRetriever):
    def __init__(self, bm25: BaseRetriever, dense: BaseRetriever, k: int = RRF_K,
                 parallel: bool = False, pool_k: int = 100):
        self.bm25, self.dense, self.k, self.parallel, self.pool_k = bm25, dense, k, parallel, pool_k
        self._pool = ThreadPoolExecutor(max_workers=2)

    def index(self, corpus: Corpus) -> None:
        self.bm25.index(corpus)
        self.dense.index(corpus)

    def search(self, query: str, top_k: int = 100) -> Ranking:
        if self.parallel:
            fb = self._pool.submit(self.bm25.search, query, self.pool_k)
            fd = self._pool.submit(self.dense.search, query, self.pool_k)
            rb, rd = fb.result(), fd.result()
        else:
            rb, rd = self.bm25.search(query, self.pool_k), self.dense.search(query, self.pool_k)
        fused = rrf_one([dict(rb), dict(rd)], self.k)
        return sorted(fused.items(), key=lambda x: (-x[1], x[0]))[:top_k]
