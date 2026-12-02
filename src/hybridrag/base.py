"""Arayüz sözleşmesi (imzalar Faz 0'da sabit). Gövdeleri Faz 1-6 kartları yazar."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

from .types import Corpus, Dataset, EvalResult, Qrels, Queries, Ranking, Run

# Metrik fonksiyonu imzası: hybridrag.evaluation.metrics.evaluate bunu sağlar.
EvaluateFn = Callable[[Run, Qrels], EvalResult]


def load_dataset(name: str = "beir/scifact/test") -> Dataset:
    """Veri yükleyici imzası; gövde: hybridrag.data.loader (Faz 1)."""
    raise NotImplementedError


class BaseRetriever(ABC):
    @abstractmethod
    def index(self, corpus: Corpus) -> None: ...

    @abstractmethod
    def search(self, query: str, top_k: int = 100) -> Ranking: ...

    def search_batch(self, queries: Queries, top_k: int = 100) -> Run:
        """run formatı: {qid: {docid: skor}}; evaluate()'e doğrudan verilir."""
        return {qid: dict(self.search(q, top_k)) for qid, q in queries.items()}


class Reranker(ABC):
    @abstractmethod
    def rerank(
        self, query: str, candidates: Ranking, corpus: Corpus, top_n: int = 50
    ) -> Ranking: ...


def evaluate(run: Run, qrels: Qrels) -> EvalResult:
    """İmza: hybridrag.evaluation.metrics.evaluate (Faz 1)."""
    raise NotImplementedError
