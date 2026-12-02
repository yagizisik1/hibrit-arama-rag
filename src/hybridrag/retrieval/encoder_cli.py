"""torch + sentence-transformers tarafı. faiss ile AYNI süreçte çalıştırılmaz (OpenMP çökmesi);
bu dosya hep ayrı süreç olarak başlatılır.

  python -m hybridrag.retrieval.encoder_cli docs  --model M --out X.npy
  python -m hybridrag.retrieval.encoder_cli serve --model M      (stdin/stdout JSON satırları)
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

QUERY_PREFIX = {"BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: "}


def _model(name):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name, device="cpu")


def _encode(m, texts, bs=64):
    return m.encode(texts, batch_size=bs, normalize_embeddings=True, convert_to_numpy=True,
                    show_progress_bar=False).astype("float32")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["docs", "serve"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    m = _model(a.model)
    if a.mode == "docs":
        from hybridrag.data.loader import load_dataset
        from hybridrag.data.preprocess import prepare_for_dense

        ds = load_dataset()
        ids = list(ds.corpus)
        texts = [prepare_for_dense(ds.corpus[i]) for i in ids]
        np.save(a.out, _encode(m, texts))
        with open(a.out + ".ids.json", "w") as f:
            json.dump(ids, f)
        return
    prefix = QUERY_PREFIX.get(a.model, "")
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        req = json.loads(line)
        texts = [prefix + t for t in req["texts"]]
        print(json.dumps({"emb": _encode(m, texts).tolist()}), flush=True)


if __name__ == "__main__":
    main()
