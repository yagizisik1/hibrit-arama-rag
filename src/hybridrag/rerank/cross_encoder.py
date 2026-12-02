"""Cross-Encoder ile yeniden sıralama (Faz 5)."""
from __future__ import annotations

import atexit
import json
import os
import subprocess
import sys

from ..base import BaseRetriever, Reranker
from ..config import CROSS_ENCODER_MODEL, ROOT
from ..types import Corpus, Ranking


def _doc_text(corpus: Corpus, docid: str) -> str:
    d = corpus[docid]
    return f"{d.get('title', '')} {d.get('text', '')}".strip()


class CrossEncoderReranker(Reranker):
    def __init__(self, model: str = CROSS_ENCODER_MODEL, batch_size: int = 32,
                 max_length: int = 512):
        self.model_name = model
        self.batch_size = batch_size
        self.max_length = max_length
        self._model = None  # ilk kullanımda yüklenir

    def _load(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name, max_length=self.max_length,
                                       device="cpu")
        return self._model

    def rerank(self, query: str, candidates: Ranking, corpus: Corpus,
               top_n: int = 50) -> Ranking:
        cands = list(candidates)[:top_n]
        if not cands:
            return []
        pairs = [(query, _doc_text(corpus, d)) for d, _ in cands]
        scores = self._load().predict(pairs, batch_size=self.batch_size,
                                      show_progress_bar=False)
        out = [(d, float(s)) for (d, _), s in zip(cands, scores)]
        out.sort(key=lambda x: x[1], reverse=True)
        return out


class SubprocessCrossEncoder(Reranker):
    """Aynı iş, ama torch ayrı süreçte (faiss kullanan süreçlerde bunu kullan)."""

    def __init__(self, model: str = CROSS_ENCODER_MODEL):
        self.model_name = model
        self.proc = None
        self.last_ms = 0.0  # son rerank çağrısında yalnız modelin harcadığı süre

    def _start(self):
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), TOKENIZERS_PARALLELISM="false")
        env.pop("KMP_DUPLICATE_LIB_OK", None)
        env.pop("OMP_NUM_THREADS", None)
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "hybridrag.rerank.ce_cli", "serve", "--model", self.model_name],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
        self.proc.stdout.readline()
        atexit.register(self.close)

    def score(self, query: str, texts: list) -> list:
        if self.proc is None or self.proc.poll() is not None:
            self._start()
        self.proc.stdin.write(json.dumps({"query": query, "docs": texts}) + "\n")
        self.proc.stdin.flush()
        out = json.loads(self.proc.stdout.readline())
        self.last_ms = out["ms"]
        return out["scores"]

    def rerank(self, query: str, candidates: Ranking, corpus: Corpus,
               top_n: int = 50) -> Ranking:
        cands = list(candidates)[:top_n]
        if not cands:
            return []
        sc = self.score(query, [_doc_text(corpus, d) for d, _ in cands])
        return sorted([(d, float(x)) for (d, _), x in zip(cands, sc)],
                      key=lambda x: x[1], reverse=True)

    def close(self):
        if self.proc and self.proc.poll() is None:
            self.proc.stdin.close()
            self.proc.wait(timeout=10)


class RerankedRetriever(BaseRetriever):
    """base'in ilk top_n sonucunu yeniden sıralar; kalanını (top_n sonrası) altına ekler."""

    def __init__(self, base: BaseRetriever, reranker: Reranker, top_n: int = 50):
        self.base = base
        self.reranker = reranker
        self.top_n = top_n
        self.corpus: Corpus = {}

    def index(self, corpus: Corpus) -> None:
        self.corpus = corpus
        self.base.index(corpus)

    def set_corpus(self, corpus: Corpus) -> None:
        """base zaten indekslenmişse yalnız metinleri bağlar."""
        self.corpus = corpus

    def search(self, query: str, top_k: int = 100) -> Ranking:
        cands = self.base.search(query, max(top_k, self.top_n))
        head = self.reranker.rerank(query, cands, self.corpus, self.top_n)
        if not head:
            return []
        tail = cands[self.top_n:]
        if tail:
            # kuyruğun skorları baştakilerin altında kalsın (sıra korunur)
            floor = head[-1][1]
            tail = [(d, floor - 1.0 - i * 1e-6) for i, (d, _) in enumerate(tail)]
        return (head + tail)[:top_k]
