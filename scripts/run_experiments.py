"""Deney çalıştırıcı.
  python scripts/run_experiments.py --method bm25|bm25_scratch|dense|dense_minilm|hybrid|hybrid_weighted
  python scripts/run_experiments.py --all-methods     (results/main_table.csv)
  python scripts/run_experiments.py --all             (E1-E3, E7: results/summary.csv + results/figures/;
                                                       scripts/experiments_fatih.py varsa E4-E6 da koşar)
Dense kodlama ayrı süreçte yapılır (torch/faiss çökmesi); bu süreç torch import etmez.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hybridrag.config import RESULTS_DIR, TOP_K  # noqa: E402
from hybridrag.data.loader import load_dataset  # noqa: E402
from hybridrag.evaluation.metrics import evaluate  # noqa: E402

METHODS = ["bm25", "bm25_scratch", "dense", "dense_minilm", "hybrid", "hybrid_weighted"]
TABLE = ["bm25", "dense", "dense_minilm", "hybrid", "hybrid_weighted"]
_cache = {}


def write_trec(run, path, tag):
    with open(path, "w") as f:
        for qid, docs in run.items():
            for r, (d, s) in enumerate(sorted(docs.items(), key=lambda x: (-x[1], x[0])), 1):
                f.write(f"{qid} Q0 {d} {r} {s:.6f} {tag}\n")


def get_run(method, ds, qs):
    """(run, index_sn, sorgu_ms)"""
    from hybridrag.retrieval.bm25 import BM25Retriever
    from hybridrag.retrieval.bm25_scratch import BM25Scratch
    from hybridrag.retrieval.dense import DenseRetriever
    from hybridrag.retrieval.fusion import rrf, weighted_fusion

    if method in ("hybrid", "hybrid_weighted"):
        rb, rd = get_run("bm25", ds, qs)[0], get_run("dense", ds, qs)[0]
        t0 = time.time()
        run = rrf([rb, rd]) if method == "hybrid" else weighted_fusion([rb, rd], [0.5, 0.5])
        run = {q: dict(sorted(v.items(), key=lambda x: (-x[1], x[0]))[:TOP_K]) for q, v in run.items()}
        return run, 0.0, 1000 * (time.time() - t0) / len(qs)
    if method in _cache:
        return _cache[method]
    r = {"bm25": BM25Retriever, "bm25_scratch": BM25Scratch, "dense": lambda: DenseRetriever("bge"),
         "dense_minilm": lambda: DenseRetriever("minilm")}[method]()
    t0 = time.time()
    r.index(ds.corpus)
    if method == "bm25":
        r.save()
    if method.startswith("dense"):
        r.save()
    t_index = time.time() - t0
    t0 = time.time()
    run = r.search_batch(qs, TOP_K)
    out = (run, t_index, 1000 * (time.time() - t0) / len(qs))
    _cache[method] = out
    if hasattr(r, "encoder"):
        r.encoder.close()
    return out


def run_method(method, ds):
    qs = {q: t for q, t in ds.queries.items() if q in ds.qrels}
    run, t_index, ms = get_run(method, ds, qs)
    res = evaluate(run, ds.qrels)
    out = {k: round(v, 4) for k, v in res.items() if k != "per_query"}
    out.update(method=method, n_queries=len(qs), index_sec=round(t_index, 2), search_ms_per_query=round(ms, 2))
    (RESULTS_DIR / "runs").mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"{method}.json").write_text(json.dumps({**out, "per_query": res["per_query"]}, indent=1))
    write_trec(run, RESULTS_DIR / "runs" / f"{method}.trec", method)
    return out


def run_all(skip_fatih=False):
    import subprocess

    here = Path(__file__).resolve().parent
    subprocess.run([sys.executable, str(here / "experiments_yagiz.py")], check=True)
    fatih = here / "experiments_fatih.py"
    if skip_fatih or not fatih.exists():
        print("E4-E6 (experiments_fatih.py) atlandı:", "istendi" if skip_fatih else "dosya yok")
    else:
        subprocess.run([sys.executable, str(fatih)], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=METHODS)
    ap.add_argument("--all-methods", action="store_true")
    ap.add_argument("--all", action="store_true", help="tüm deneyler (E1-E3, E7; varsa E4-E6)")
    ap.add_argument("--skip-fatih", action="store_true", help="--all içinde E4-E6 betiğini atla")
    a = ap.parse_args()
    if not (a.method or a.all_methods or a.all):
        ap.error("--method, --all-methods ya da --all ver")
    if a.all:
        return run_all(a.skip_fatih)
    ds = load_dataset()
    if a.all_methods:
        rows = [run_method(m, ds) for m in TABLE]
        with open(RESULTS_DIR / "main_table.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["method", "ndcg_at_10", "recall_at_100", "mrr_at_10", "precision_at_5", "search_ms_per_query"])
            for r in rows:
                w.writerow([r["method"], r["ndcg_at_10"], r["recall_at_100"], r["mrr_at_10"], r["precision_at_5"], r["search_ms_per_query"]])
        print((RESULTS_DIR / "main_table.csv").read_text(encoding="utf-8"))
    else:
        print(json.dumps(run_method(a.method, ds), indent=1))


if __name__ == "__main__":
    main()
