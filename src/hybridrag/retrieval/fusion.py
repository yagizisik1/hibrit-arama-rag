"""Birleştirme: RRF ve ağırlıklı skor birleştirme (sıfırdan)."""
from __future__ import annotations

from typing import Dict, List, Sequence

from ..types import Run

RRF_K_DEFAULT = 60


def rrf_one(rankings: Sequence[Dict[str, float]], k: int = RRF_K_DEFAULT) -> Dict[str, float]:
    """rankings: her biri {docid: skor}. Skor büyükten küçüğe sıralanır, sıra 1'den başlar.
    RRF(d) = sum 1/(k + rank_i(d))."""
    out: Dict[str, float] = {}
    for r in rankings:
        for rank, (d, _) in enumerate(sorted(r.items(), key=lambda x: (-x[1], x[0])), 1):
            out[d] = out.get(d, 0.0) + 1.0 / (k + rank)
    return out


def rrf(runs: Sequence[Run], k: int = RRF_K_DEFAULT) -> Run:
    qids = set().union(*[set(r) for r in runs])
    return {q: rrf_one([r[q] for r in runs if q in r], k) for q in qids}


def minmax(scores: Dict[str, float]) -> Dict[str, float]:
    if not scores:
        return {}
    lo, hi = min(scores.values()), max(scores.values())
    if hi == lo:
        return {d: 1.0 for d in scores}
    return {d: (s - lo) / (hi - lo) for d, s in scores.items()}


def weighted_one(rankings: Sequence[Dict[str, float]], weights: Sequence[float]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for r, w in zip(rankings, weights):
        for d, s in minmax(r).items():
            out[d] = out.get(d, 0.0) + w * s  # listede olmayan doküman o listeden 0 alır
    return out


def weighted_fusion(runs: Sequence[Run], weights: Sequence[float]) -> Run:
    qids = set().union(*[set(r) for r in runs])
    return {q: weighted_one([r.get(q, {}) for r in runs], weights) for q in qids}
