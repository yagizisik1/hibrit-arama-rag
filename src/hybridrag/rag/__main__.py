"""python -m hybridrag.rag "soru"  -> kaynaklı cevap basar."""
from __future__ import annotations

import argparse
import sys

from ..rerank import RerankedRetriever, SubprocessCrossEncoder
from .generator import OllamaClient, OllamaError, RAGPipeline


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="hybridrag.rag")
    ap.add_argument("question")
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--top-n", type=int, default=50)
    a = ap.parse_args(argv)

    client = OllamaClient()
    # Ollama kapalıysa indeksleme yapmadan önce anlaşılır hata ver
    try:
        client.generate("ping")
    except OllamaError as e:
        print(f"HATA: {e}", file=sys.stderr)
        return 2

    from ..data.loader import load_dataset
    from ..retrieval.bm25 import BM25Retriever
    from ..retrieval.dense import DenseRetriever
    from ..retrieval.hybrid import HybridRetriever
    ds = load_dataset()
    dense = DenseRetriever("bge")
    dense.index(ds.corpus)  # indexes/embeddings önbelleğinden
    retr = HybridRetriever(BM25Retriever.load(), dense)
    if not a.no_rerank:
        retr = RerankedRetriever(retr, SubprocessCrossEncoder(), top_n=a.top_n)
        retr.set_corpus(ds.corpus)
    out = RAGPipeline(retr, ds.corpus, client).answer(a.question)
    print(out["answer"], "\n\nSources:")
    for s in out["sources"]:
        print(f"[{s['n']}] {s['docid']} | {s['title']} (score {s['score']:.3f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
