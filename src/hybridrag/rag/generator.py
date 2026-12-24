"""Ollama istemcisi ve RAG hattı (Faz 6)."""
from __future__ import annotations

import json
import logging
import os
import socket
import urllib.error
import urllib.request

from ..base import BaseRetriever
from ..config import LLM_MODEL, OLLAMA_HOST
from ..types import Corpus
from .prompt import build_prompt, build_sources


log = logging.getLogger(__name__)

DEFAULT_OLLAMA_TIMEOUT = 120.0  # arayüz 150 sn'de bırakır; bu ondan ÖNCE dolmalı


def ollama_timeout() -> float:
    """HRAG_OLLAMA_TIMEOUT (sn); yok/geçersiz/<=0 ise 120."""
    try:
        v = float(os.environ.get("HRAG_OLLAMA_TIMEOUT", ""))
        return v if v > 0 else DEFAULT_OLLAMA_TIMEOUT
    except ValueError:
        return DEFAULT_OLLAMA_TIMEOUT


class OllamaError(RuntimeError):
    """kind: unreachable | model_missing | timeout | http. Mesaj kullanıcıya gösterilebilir
    (teknik ayrıntı yok; o log'a gider)."""

    def __init__(self, message: str, kind: str = "unreachable"):
        super().__init__(message)
        self.kind = kind


class OllamaClient:
    def __init__(self, model: str = LLM_MODEL, host: str = OLLAMA_HOST,
                 timeout: float | None = None):
        self.model, self.host = model, host.rstrip("/")
        self.timeout = ollama_timeout() if timeout is None else timeout

    def generate(self, prompt: str) -> str:
        body = json.dumps({"model": self.model, "prompt": prompt, "stream": False,
                           "options": {"temperature": 0.1, "seed": 42}}).encode()
        req = urllib.request.Request(self.host + "/api/generate", data=body,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read())["response"].strip()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise OllamaError(f"Model '{self.model}' yüklü değil: `ollama pull {self.model}`",
                                  "model_missing") from e
            log.warning("Ollama HTTP %s", e.code)
            raise OllamaError(f"Ollama hata verdi (HTTP {e.code}).", "http") from e
        except (urllib.error.URLError, OSError) as e:
            reason = getattr(e, "reason", e)
            log.warning("Ollama isteği başarısız: %r", e)
            if isinstance(e, (socket.timeout, TimeoutError)) or isinstance(reason, (socket.timeout, TimeoutError)):
                raise OllamaError(f"Ollama zamanında cevap vermedi ({self.timeout:g} sn). "
                                  "Model yavaş olabilir, tekrar dene. "
                                  "Ollama açık mı? `ollama serve` ile başlat.", "timeout") from e
            raise OllamaError("Ollama'ya ulaşılamıyor, `ollama serve` çalışıyor mu?",
                              "unreachable") from e


class RAGPipeline:
    def __init__(self, retriever: BaseRetriever, corpus: Corpus,
                 client: OllamaClient | None = None, k: int = 5):
        self.retriever, self.corpus, self.k = retriever, corpus, k
        self.client = client or OllamaClient()

    def answer(self, question: str) -> dict:
        ranking = self.retriever.search(question, top_k=max(self.k, 5))
        sources = build_sources(ranking, self.corpus, self.k)
        text = self.client.generate(build_prompt(question, sources))
        return {"answer": text, "sources": sources}
