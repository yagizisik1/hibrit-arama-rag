"""Dense arama. FAISS bu süreçte, torch hep ayrı süreçte (encoder_cli). Bu dosya torch'u HİÇ import etmez."""
from __future__ import annotations

import atexit
import hashlib
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Dict, List

import numpy as np

from ..base import BaseRetriever
from ..config import DENSE_MODEL, INDEX_DIR, ROOT
from ..types import Corpus, Queries, Ranking, Run

MODELS = {"bge": "BAAI/bge-small-en-v1.5", "minilm": "sentence-transformers/all-MiniLM-L6-v2"}
EMB_DIR = INDEX_DIR / "embeddings"


def _env(torch_side: bool = True):
    """torch süreci faiss yüklemez, çok iş parçacığı kullanabilir; faiss tarafı OMP_NUM_THREADS=1 ile koşar."""
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), TOKENIZERS_PARALLELISM="false")
    env.pop("KMP_DUPLICATE_LIB_OK", None)
    if torch_side:
        env.pop("OMP_NUM_THREADS", None)
    else:
        env["OMP_NUM_THREADS"] = "1"
    return env


def slug(model: str) -> str:
    return model.replace("/", "_")


def encode_docs_subprocess(model: str, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "hybridrag.retrieval.encoder_cli", "docs", "--model", model, "--out", str(out)],
                   check=True, env=_env())


class QueryEncoder:
    """Ayrı süreçte yaşayan torch modeli; sorgu metinlerini vektöre çevirir (süreç bir kez açılır)."""

    def __init__(self, model: str):
        self.model, self.proc, self.lock, self.cache = model, None, threading.Lock(), {}

    def _start(self):
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "hybridrag.retrieval.encoder_cli", "serve", "--model", self.model],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=_env())
        self.proc.stdout.readline()  # ready
        atexit.register(self.close)

    def encode(self, texts: List[str]) -> np.ndarray:
        todo = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if todo:
            with self.lock:
                if self.proc is None or self.proc.poll() is not None:
                    self._start()
                for i in range(0, len(todo), 256):
                    chunk = todo[i:i + 256]
                    self.proc.stdin.write(json.dumps({"texts": chunk}) + "\n")
                    self.proc.stdin.flush()
                    emb = json.loads(self.proc.stdout.readline())["emb"]
                    self.cache.update(zip(chunk, np.asarray(emb, dtype="float32")))
        return np.stack([self.cache[t] for t in texts])

    def close(self):
        if self.proc and self.proc.poll() is None:
            self.proc.stdin.close()
            self.proc.wait(timeout=10)


class DenseRetriever(BaseRetriever):
    def __init__(self, model: str = DENSE_MODEL):
        self.model = MODELS.get(model, model)
        self.doc_ids: List[str] = []
        self.index_: "faiss.Index | None" = None
        self.encoder = QueryEncoder(self.model)

    @property
    def emb_path(self) -> Path:
        return EMB_DIR / f"{slug(self.model)}_docs.npy"

    def index(self, corpus: Corpus) -> None:
        import faiss  # torch bu süreçte yok

        ids_path = Path(str(self.emb_path) + ".ids.json")
        ids = list(corpus)
        fresh = self.emb_path.exists() and ids_path.exists() and json.loads(ids_path.read_text(encoding="utf-8")) == ids
        if not fresh:  # model/korpus değişmedikçe yeniden üretme
            encode_docs_subprocess(self.model, self.emb_path)
        emb = np.load(self.emb_path)
        self.doc_ids = ids
        self.index_ = faiss.IndexFlatIP(emb.shape[1])
        self.index_.add(emb)

    def save(self) -> Path:
        import faiss

        p = INDEX_DIR / f"dense_{slug(self.model)}.faiss"
        faiss.write_index(self.index_, str(p))
        (INDEX_DIR / f"dense_{slug(self.model)}.doc_ids.json").write_text(json.dumps(self.doc_ids))
        return p

    def _search_vecs(self, q: np.ndarray, top_k: int):
        return self.index_.search(q, top_k)

    def search(self, query: str, top_k: int = 100) -> Ranking:
        s, i = self._search_vecs(self.encoder.encode([query]), top_k)
        return [(self.doc_ids[j], float(x)) for j, x in zip(i[0], s[0])]

    def search_batch(self, queries: Queries, top_k: int = 100) -> Run:
        qids = list(queries)
        s, i = self._search_vecs(self.encoder.encode([queries[q] for q in qids]), top_k)
        return {q: {self.doc_ids[j]: float(x) for j, x in zip(i[n], s[n])} for n, q in enumerate(qids)}
