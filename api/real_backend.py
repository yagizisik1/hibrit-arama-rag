"""Gerçek backend: BM25, dense (FAISS), hibrit (RRF), Cross-Encoder, RAG.

R1: torch (dense sorgu kodlayıcı ve Cross-Encoder) ayrı süreçte; bu süreçte yalnız faiss var.
Dense retriever tek ve uzun yaşar; ilk dense çağrısı kodlayıcı sürecini açar.
"""
from __future__ import annotations

import atexit
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybridrag.base import Reranker  # noqa: E402
from hybridrag.config import INDEX_DIR  # noqa: E402
from hybridrag.data.loader import load_dataset  # noqa: E402
from api.errors import OllamaUnavailable  # noqa: E402
from hybridrag.rag import OllamaClient, OllamaError, RAGPipeline  # noqa: E402
from hybridrag.rerank import RerankedRetriever  # noqa: E402
from hybridrag.retrieval.bm25 import BM25Retriever  # noqa: E402
from hybridrag.retrieval.dense import DenseRetriever  # noqa: E402
from hybridrag.retrieval.hybrid import HybridRetriever  # noqa: E402

Ranking = list


class SubprocessCrossEncoder(Reranker):
    """Cross-Encoder'ı ayrı süreçte çalıştırır (ilk rerank'te açılır)."""

    def __init__(self):
        self.proc, self.lock = None, threading.Lock()

    def _start(self):
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / "src")]), TOKENIZERS_PARALLELISM="false")
        env.pop("KMP_DUPLICATE_LIB_OK", None)
        env.pop("OMP_NUM_THREADS", None)
        self.proc = subprocess.Popen([sys.executable, "-m", "api.ce_worker"], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, text=True, env=env, cwd=str(ROOT))
        self.proc.stdout.readline()
        atexit.register(self.close)

    def rerank(self, query, candidates, corpus, top_n=50):
        cands = list(candidates)[:top_n]
        if not cands:
            return []
        pairs = [[query, f"{corpus[d].get('title', '')} {corpus[d].get('text', '')}".strip()] for d, _ in cands]
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self._start()
            self.proc.stdin.write(json.dumps({"pairs": pairs}) + "\n")
            self.proc.stdin.flush()
            scores = json.loads(self.proc.stdout.readline())["scores"]
        out = [(d, s) for (d, _), s in zip(cands, scores)]
        out.sort(key=lambda x: x[1], reverse=True)
        return out

    def close(self):
        if self.proc and self.proc.poll() is None:
            self.proc.stdin.close()
            self.proc.wait(timeout=10)


class RealBackend:
    name = "real"

    def __init__(self, rerank_top_n: int = 50):
        ds = load_dataset()
        self.corpus = ds.corpus
        bm25_path = INDEX_DIR / "bm25.pkl"
        if bm25_path.exists():
            bm25 = BM25Retriever.load(bm25_path)
        else:
            bm25 = BM25Retriever()
            bm25.index(self.corpus)
        dense = DenseRetriever()  # tek ve uzun yaşayan; kodlayıcı süreci ilk aramada açılır
        dense.index(self.corpus)  # önbellekteki embedding'lerden FAISS kurar
        hybrid = HybridRetriever(bm25, dense)
        self._base = {"bm25": bm25, "dense": dense, "hybrid": hybrid}
        self._ce = SubprocessCrossEncoder()
        self._rr = {}
        for m, r in self._base.items():
            rr = RerankedRetriever(r, self._ce, top_n=rerank_top_n)
            rr.set_corpus(self.corpus)
            self._rr[m] = rr
        self._ollama = OllamaClient()

    def search(self, query: str, method: str, top_k: int, rerank: bool) -> Ranking:
        r = (self._rr if rerank else self._base)[method]
        return r.search(query, top_k)

    def ask(self, question: str, top_k: int = 3) -> Tuple[str, Ranking]:
        pipe = RAGPipeline(self._rr["hybrid"], self.corpus, self._ollama, k=top_k)
        try:
            out = pipe.answer(question)
        except OllamaError as e:
            raise OllamaUnavailable(str(e), e.kind) from e
        return out["answer"], [(s["docid"], s["score"]) for s in out["sources"]]
