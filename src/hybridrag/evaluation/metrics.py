"""Sıfırdan yazılmış metrikler (ranx ile testte karşılaştırılır)."""
from __future__ import annotations

import math
from typing import Dict, List

from ..types import EvalResult, Qrels, Run


def _ranked(scores: Dict[str, float]) -> List[str]:
    # skor azalan; eşitlikte docid artan (belirleyici sıra)
    return [d for d, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))]


def ndcg_at_k(ranked: List[str], rels: Dict[str, int], k: int = 10) -> float:
    dcg = sum((2 ** rels.get(d, 0) - 1) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted((r for r in rels.values() if r > 0), reverse=True)[:k]
    idcg = sum((2**r - 1) / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(ranked: List[str], rels: Dict[str, int], k: int = 100) -> float:
    relevant = {d for d, r in rels.items() if r > 0}
    if not relevant:
        return 0.0
    return len(relevant & set(ranked[:k])) / len(relevant)


def mrr_at_k(ranked: List[str], rels: Dict[str, int], k: int = 10) -> float:
    for i, d in enumerate(ranked[:k]):
        if rels.get(d, 0) > 0:
            return 1.0 / (i + 1)
    return 0.0


def precision_at_k(ranked: List[str], rels: Dict[str, int], k: int = 5) -> float:
    return sum(1 for d in ranked[:k] if rels.get(d, 0) > 0) / k


def evaluate(run: Run, qrels: Qrels) -> EvalResult:
    """Yalnız qrels'te olan sorgular değerlendirilir; run'da olmayan sorgu 0 sayılır."""
    per_query: Dict[str, Dict[str, float]] = {}
    for qid, rels in qrels.items():
        ranked = _ranked(run.get(qid, {}))
        per_query[qid] = {
            "ndcg_at_10": ndcg_at_k(ranked, rels, 10),
            "recall_at_100": recall_at_k(ranked, rels, 100),
            "mrr_at_10": mrr_at_k(ranked, rels, 10),
            "precision_at_5": precision_at_k(ranked, rels, 5),
        }
    n = len(per_query) or 1

    def mean(key: str) -> float:
        return sum(v[key] for v in per_query.values()) / n

    return {
        "ndcg_at_10": mean("ndcg_at_10"),
        "recall_at_100": mean("recall_at_100"),
        "mrr_at_10": mean("mrr_at_10"),
        "precision_at_5": mean("precision_at_5"),
        "per_query": per_query,
    }
