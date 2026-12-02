"""Tek sorgu gecikmesi: BM25, Dense, Hibrit seri, Hibrit paralel (ilk 100 sorgu, ısınma sonrası)."""
import json, statistics, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hybridrag.config import RESULTS_DIR
from hybridrag.data.loader import load_dataset
from hybridrag.retrieval.bm25 import BM25Retriever
from hybridrag.retrieval.dense import DenseRetriever
from hybridrag.retrieval.hybrid import HybridRetriever

ds = load_dataset()
qs = [ds.queries[q] for q in ds.qrels][:100]
bm, de = BM25Retriever.load(), DenseRetriever("bge")
de.index(ds.corpus)
de.encoder.encode(["warmup"])
de.encoder.cache.clear()


def timeit(fn):
    de.encoder.cache.clear()
    ts = []
    for q in qs:
        t = time.perf_counter(); fn(q); ts.append(1000 * (time.perf_counter() - t))
    return round(statistics.mean(ts), 2), round(statistics.median(ts), 2)


ser, par = HybridRetriever(bm, de, parallel=False), HybridRetriever(bm, de, parallel=True)
out = {n: dict(zip(("mean_ms", "median_ms"), timeit(f))) for n, f in
       [("bm25", lambda q: bm.search(q, 100)), ("dense", lambda q: de.search(q, 100)),
        ("hybrid_serial", lambda q: ser.search(q, 100)), ("hybrid_parallel", lambda q: par.search(q, 100))]}
(RESULTS_DIR / "latency.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
de.encoder.close()
