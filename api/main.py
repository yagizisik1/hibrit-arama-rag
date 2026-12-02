"""FastAPI servisi. Başlatma: OMP_NUM_THREADS=1 uvicorn api.main:app --port 8000

HRAG_BACKEND=mock (varsayılan, testler için) | real (BM25, dense, hibrit, Cross-Encoder, RAG).
Retriever uygulama açılışında BİR KEZ yüklenir.
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Annotated, List, Literal, Optional

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, StringConstraints

os.environ.setdefault("OMP_NUM_THREADS", "1")  # R1: faiss+torch çökmesine karşı

from api.errors import OllamaUnavailable  # noqa: E402
from api.mock_backend import MockBackend  # noqa: E402

Method = Literal["bm25", "dense", "hybrid"]
# O-1/D-1: kenar boşlukları kırpılır; boş/yalnız-boşluk sorgu ve 2000 karakter üstü sorgu 422 döner.
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
NO_ANSWER = "I don't know based on the provided sources."  # D-2: prompt.py ile aynı sabit cümle


class SearchRequest(BaseModel):
    query: Text
    method: Method = "hybrid"
    rerank: bool = False
    top_k: int = Field(5, ge=1, le=100)


class Hit(BaseModel):
    doc_id: str
    title: str
    text: str
    score: float
    snippet: str


class SearchResponse(BaseModel):
    query: str
    method: Method
    rerank: bool
    hits: List[Hit]


class CompareRequest(BaseModel):
    query: Text
    rerank: bool = False
    top_k: int = Field(5, ge=1, le=100)


class CompareResponse(BaseModel):
    query: str
    results: dict  # {"bm25": [Hit], "dense": [Hit], "hybrid": [Hit]}


class AskRequest(BaseModel):
    question: Text
    top_k: int = Field(5, ge=1, le=10)  # D-4: rapordaki 5 kaynak


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: List[Hit]
    backend: str


def _load_backend():
    mode = os.environ.get("HRAG_BACKEND", "mock")
    if mode == "mock":
        return MockBackend()
    if mode == "real":
        from api.real_backend import RealBackend  # torch/faiss yalnız gerçek modda yüklenir

        return RealBackend()
    raise RuntimeError(f"Bilinmeyen HRAG_BACKEND={mode!r} (mock | real).")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.backend = _load_backend()
    yield


app = FastAPI(title="Hibrit Arama ve RAG", lifespan=lifespan)


def _backend(request: Request):
    b = getattr(request.app.state, "backend", None)
    if b is None:
        raise HTTPException(503, "Arama indeksi yüklenmedi.")
    return b


def _hits(b, ranking) -> List[Hit]:
    out = []
    for d, s in ranking:
        doc = b.corpus[d]
        out.append(Hit(doc_id=d, title=doc["title"], text=doc["text"], score=round(float(s), 4), snippet=doc["text"][:140]))
    return out


@app.get("/health")
def health(request: Request):
    b = getattr(request.app.state, "backend", None)
    return {"status": "ok" if b else "yukleniyor", "backend": getattr(b, "name", None), "docs": len(b.corpus) if b else 0}


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest, request: Request):
    b = _backend(request)
    return SearchResponse(query=req.query, method=req.method, rerank=req.rerank,
                          hits=_hits(b, b.search(req.query, req.method, req.top_k, req.rerank)))


@app.post("/compare", response_model=CompareResponse)
def compare(req: CompareRequest, request: Request):
    b = _backend(request)
    res = {m: _hits(b, b.search(req.query, m, req.top_k, req.rerank)) for m in ("bm25", "dense", "hybrid")}
    return CompareResponse(query=req.query, results=res)


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, request: Request):
    b = _backend(request)
    try:
        answer, ranking = b.ask(req.question, req.top_k)
    except ConnectionError as e:  # OllamaUnavailable mesajı nedene göre hazır gelir; ham hata sızmaz
        msg = str(e) if isinstance(e, OllamaUnavailable) else "Ollama'ya ulaşılamıyor, `ollama serve` çalışıyor mu?"
        raise HTTPException(503, msg) from e
    if not answer or answer.strip().strip("\"'.").upper() in ("", "NONE"):  # D-2
        answer = NO_ANSWER
    return AskResponse(question=req.question, answer=answer, sources=_hits(b, ranking), backend=b.name)
