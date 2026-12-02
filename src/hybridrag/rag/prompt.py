"""RAG prompt'u. İngilizce tutuldu: Türkçe prompt'ta qwen2.5:3b kalitesiz çıktı verdi."""
from __future__ import annotations

from ..types import Corpus, Ranking

SYSTEM = (
    "You are a careful scientific assistant. Answer the question using the numbered "
    "sources below and cite them inline like [1] or [2]. Use the information the "
    "sources give, even if it only partly answers the question, and say what they "
    "do and do not show. Only if NONE of the sources is related to the question, "
    "reply exactly: \"I don't know based on the provided sources.\" "
    "Do not use outside knowledge. Keep the answer short (at most 4 sentences)."
)

MAX_SOURCE_CHARS = 1200


def build_sources(ranking: Ranking, corpus: Corpus, k: int = 5) -> list[dict]:
    out = []
    for i, (docid, score) in enumerate(ranking[:k], start=1):
        d = corpus[docid]
        out.append({"n": i, "docid": docid, "title": d.get("title", ""),
                    "text": d.get("text", ""), "score": float(score)})
    return out


def build_prompt(question: str, sources: list[dict]) -> str:
    blocks = []
    for s in sources:
        body = s["text"][:MAX_SOURCE_CHARS]
        blocks.append(f"[{s['n']}] {s['title']}\n{body}")
    return (f"{SYSTEM}\n\nSources:\n" + "\n\n".join(blocks)
            + f"\n\nQuestion: {question}\nAnswer:")
