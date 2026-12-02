"""Ortak tipler. run formatı dondurulmuştur: değiştirme."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple, TypedDict

DocId = str
QueryId = str


class Doc(TypedDict):
    title: str
    text: str


# docid -> {"title", "text"}
Corpus = Dict[DocId, Doc]
# qid -> sorgu metni
Queries = Dict[QueryId, str]
# qid -> {docid: ilgi düzeyi}
Qrels = Dict[QueryId, Dict[DocId, int]]
# qid -> {docid: skor}  (evaluate()'e doğrudan verilir)
Run = Dict[QueryId, Dict[DocId, float]]
# tek sorgu için sıralı sonuç
Ranking = List[Tuple[DocId, float]]


@dataclass
class Dataset:
    corpus: Corpus
    queries: Queries
    qrels: Qrels
    name: str = ""


class EvalResult(TypedDict):
    ndcg_at_10: float
    recall_at_100: float
    mrr_at_10: float
    precision_at_5: float
    per_query: Dict[QueryId, Dict[str, float]]
