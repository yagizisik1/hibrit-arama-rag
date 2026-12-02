"""Mock retriever: HRAG-02/04 bitmeden API ve arayüzü uçtan uca çalıştırmak için.

Gerçek bağlama aynı arayüzü (Backend) uygulayan başka bir sınıfla yapılır.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Tuple

Ranking = List[Tuple[str, float]]

CORPUS: Dict[str, Dict[str, str]] = {
    "d1": {"title": "Vitamin D and bone density", "text": "Low vitamin D intake is linked to reduced bone density and higher fracture risk in older adults."},
    "d2": {"title": "BRCA1 mutation and breast cancer", "text": "Mutations in the BRCA1 gene raise the lifetime risk of breast and ovarian cancer."},
    "d3": {"title": "Statins and cardiovascular events", "text": "Statin therapy lowers LDL cholesterol and reduces the rate of cardiovascular events."},
    "d4": {"title": "Sleep deprivation and memory", "text": "Chronic sleep deprivation impairs memory consolidation and attention in healthy adults."},
    "d5": {"title": "Gut microbiome and obesity", "text": "Differences in gut microbiome composition are associated with obesity and insulin resistance."},
    "d6": {"title": "CRISPR gene editing efficiency", "text": "CRISPR-Cas9 editing efficiency depends on guide RNA design and cell type."},
    "d7": {"title": "Exercise and depression", "text": "Regular aerobic exercise reduces depressive symptoms and improves mood in clinical trials."},
    "d8": {"title": "Antibiotic resistance spread", "text": "Overuse of antibiotics accelerates the spread of resistant bacteria in hospitals."},
    "d9": {"title": "Smoking and lung cancer", "text": "Tobacco smoking is the leading cause of lung cancer and raises mortality risk."},
    "d10": {"title": "Mediterranean diet and heart disease", "text": "A Mediterranean diet rich in olive oil lowers the risk of heart disease."},
}

_STOP = {"the", "and", "of", "in", "is", "a", "to", "with", "on", "for", "are", "by", "does", "do", "what", "how"}


def _tok(s: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9]+", s.lower()) if t not in _STOP]


def _trigrams(s: str) -> Counter:
    s = re.sub(r"[^a-z0-9]+", " ", s.lower())
    return Counter(s[i : i + 3] for i in range(len(s) - 2))


def _cos(a: Counter, b: Counter) -> float:
    num = sum(v * b.get(k, 0) for k, v in a.items())
    den = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
    return num / den if den else 0.0


class MockBackend:
    name = "mock"

    def __init__(self) -> None:
        self.corpus = CORPUS
        self._tokens = {d: _tok(v["title"] + " " + v["text"]) for d, v in CORPUS.items()}
        self._tri = {d: _trigrams(v["title"] + " " + v["text"]) for d, v in CORPUS.items()}

    def _bm25(self, q: str) -> Ranking:
        qt = _tok(q)
        n = len(self._tokens)
        scores = {}
        for d, toks in self._tokens.items():
            tf = Counter(toks)
            s = 0.0
            for t in set(qt):
                if tf[t]:
                    df = sum(1 for x in self._tokens.values() if t in x)
                    s += math.log(1 + (n - df + 0.5) / (df + 0.5)) * tf[t] * 2.2 / (tf[t] + 1.2)
            scores[d] = s
        return sorted(((d, s) for d, s in scores.items() if s > 0), key=lambda x: -x[1])

    def _dense(self, q: str) -> Ranking:
        qv = _trigrams(q)
        r = ((d, _cos(qv, v)) for d, v in self._tri.items())
        return sorted(((d, s) for d, s in r if s > 0), key=lambda x: -x[1])

    def search(self, query: str, method: str, top_k: int, rerank: bool) -> Ranking:
        if method == "bm25":
            ranked = self._bm25(query)
        elif method == "dense":
            ranked = self._dense(query)
        else:
            fused: Dict[str, float] = {}
            for lst in (self._bm25(query), self._dense(query)):
                for i, (d, _) in enumerate(lst):
                    fused[d] = fused.get(d, 0.0) + 1.0 / (60 + i + 1)
            ranked = sorted(fused.items(), key=lambda x: -x[1])
        if rerank:  # sahte rerank: başlık eşleşmesini öne çıkarır
            qt = set(_tok(query))
            ranked = sorted(
                ranked,
                key=lambda x: -(x[1] + 0.05 * len(qt & set(_tok(self.corpus[x[0]]["title"])))),
            )
        return ranked[:top_k]

    def ask(self, question: str, top_k: int = 3) -> Tuple[str, Ranking]:
        hits = self.search(question, "hybrid", top_k, True)
        if not hits:
            return "I could not find supporting documents for this question.", []
        parts = [f"{self.corpus[d]['text']} [{i + 1}]" for i, (d, _) in enumerate(hits)]
        return "(mock answer) " + " ".join(parts), hits
