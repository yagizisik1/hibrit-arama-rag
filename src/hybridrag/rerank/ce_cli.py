"""torch tarafı: Cross-Encoder ayrı süreçte çalışır (faiss ile aynı süreçte çökme riski).
  python -m hybridrag.rerank.ce_cli serve --model M
stdin/stdout JSON satırları: {"query": q, "docs": [metin, ...]} -> {"scores": [...], "ms": süre}"""
from __future__ import annotations

import argparse
import json
import sys
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["serve"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-length", type=int, default=512)
    a = ap.parse_args()
    from sentence_transformers import CrossEncoder

    m = CrossEncoder(a.model, max_length=a.max_length, device="cpu")
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        req = json.loads(line)
        t = time.perf_counter()
        s = m.predict([(req["query"], d) for d in req["docs"]], batch_size=32,
                      show_progress_bar=False) if req["docs"] else []
        print(json.dumps({"scores": [float(x) for x in s],
                          "ms": 1000 * (time.perf_counter() - t)}), flush=True)


if __name__ == "__main__":
    main()
