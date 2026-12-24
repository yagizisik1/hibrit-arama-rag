"""Modül 2 deneyleri: E4 (yeniden sıralama katkısı), E5 (gecikme), E6 (RAG nitel değerlendirme).

Çalıştır:   python scripts/experiments_fatih.py [--stage e4|e5|e6|all] [--extra]
            (run_experiments.py --all bunu E1-E3'ten sonra çağırır)
Çıktılar:   results/e4_table.csv, e4_topn.csv, e4_wilcoxon.csv, e4_interp.csv, e5_latency.csv,
            e6_rag.jsonl, e6_rag.csv, results/figures/fig4_rerank.png, fig5_latency.png,
            summary.csv'ye E4/E5/E6 satırları eklenir (önceki E4-E6 satırları silinip yazılır).
            --extra: e4x_reranker.csv (başka bir reranker ile ek deney)

Süreçler: FAISS bu süreçte, torch (Cross-Encoder, bge kodlayıcı) ayrı süreçte. Bu süreç torch import etmez.
Bellek: deneyler bitip alt süreçler kapandıktan SONRA Ollama çağrılır (E6 en sonda, ardışık).
Tekrarlanabilirlik: Cross-Encoder skorları (sorgu, doküman) çiftleri için results/cache_ce_pairs*.json'da
saklanır; skor çiftin kendisinin fonksiyonudur, aday listesi değişse de geçerlidir. Sıfırdan için dosyayı sil.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"  # faiss tarafı; torch alt süreçte bunu görmez
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from hybridrag.config import CROSS_ENCODER_MODEL, RESULTS_DIR, TOP_K  # noqa: E402
from hybridrag.data.loader import load_dataset  # noqa: E402
from hybridrag.evaluation.metrics import evaluate  # noqa: E402
from hybridrag.rerank.cross_encoder import SubprocessCrossEncoder, _doc_text  # noqa: E402
from hybridrag.retrieval.fusion import rrf  # noqa: E402

RES = RESULTS_DIR
FIG = RES / "figures"
METHODS = ("bm25", "dense", "hybrid")
TOPNS = (10, 20, 50, 100)
MAIN_N = 50          # kartın ana ayarı (ilk 50)
LAT_Q = 100          # gecikme için ilk 100 sorgu
LAMBDAS = (0.25, 0.5, 0.75)
E6_TOPN = 50
SUMMARY_KEYS = ["experiment", "group", "method", "params", "n_queries", "ndcg_at_10", "recall_at_100", "mrr_at_10"]


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def update_summary(prefixes, rows):
    p = RES / "summary.csv"
    old = list(csv.DictReader(open(p, encoding="utf-8"))) if p.exists() else []
    keep = [r for r in old if not r["experiment"].startswith(prefixes)]
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_KEYS, lineterminator="\n")
        w.writeheader()
        w.writerows(keep + rows)


def top(d, k=TOP_K):
    return sorted(d.items(), key=lambda x: (-x[1], x[0]))[:k]


# ---------------------------------------------------------------- retriever'lar
def build_retrievers(ds):
    from hybridrag.retrieval.bm25 import BM25Retriever
    from hybridrag.retrieval.dense import DenseRetriever
    from hybridrag.retrieval.hybrid import HybridRetriever

    bm = BM25Retriever.load()
    de = DenseRetriever("bge")
    de.index(ds.corpus)  # gömmeler indexes/embeddings altında hazır; yoksa alt süreçte üretilir
    return bm, de, HybridRetriever(bm, de)


def base_runs(qs, bm, de):
    rb, rd = bm.search_batch(qs, TOP_K), de.search_batch(qs, TOP_K)
    rh = {q: dict(top(v)) for q, v in rrf([rb, rd]).items()}
    return {"bm25": rb, "dense": rd, "hybrid": rh}


# ---------------------------------------------------------------- CE skor önbelleği
class PairScores:
    def __init__(self, model, corpus, qs, ce):
        slug = "" if model == CROSS_ENCODER_MODEL else "_" + model.replace("/", "_")
        self.path = RES / f"cache_ce_pairs{slug}.json"
        self.data = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
        self.corpus, self.qs, self.ce = corpus, qs, ce

    def fill(self, wanted):
        """wanted: {qid: [docid, ...]}; eksik çiftleri alt süreçte hesaplar."""
        t0, n_new = time.time(), 0
        for i, (qid, docs) in enumerate(wanted.items(), 1):
            have = self.data.setdefault(qid, {})
            need = [d for d in docs if d not in have]
            if need:
                sc = self.ce.score(self.qs[qid], [_doc_text(self.corpus, d) for d in need])
                have.update(zip(need, sc))
                n_new += len(need)
            if i % 25 == 0:
                self.path.write_text(json.dumps(self.data))
                print(f"  CE {i}/{len(wanted)} sorgu, yeni çift {n_new}, {time.time()-t0:.0f}s", flush=True)
        self.path.write_text(json.dumps(self.data))

    def get(self, qid):
        return self.data[qid]


def rerank_run(base, scores, n, lam=None):
    """Her sorgunun ilk n adayını CE skoruyla (lam verilirse min-max'li karışımla) sırala, kalanı altına koy."""
    out = {}
    for qid, cand in base.items():
        c = top(cand)
        head, tail = c[:n], c[n:]
        ce = np.array([scores.get(qid)[d] for d, _ in head], dtype=float)
        if lam is not None:
            b = np.array([s for _, s in head], dtype=float)
            mm = lambda x: (x - x.min()) / (x.max() - x.min()) if x.max() > x.min() else np.zeros_like(x)  # noqa: E731
            ce = lam * mm(ce) + (1 - lam) * mm(b)
        h = sorted(zip([d for d, _ in head], ce), key=lambda x: (-x[1], x[0]))
        floor = h[-1][1] - 1.0 if h else 0.0
        out[qid] = dict(h) | {d: floor - i * 1e-6 for i, (d, _) in enumerate(tail)}
    return out


def metrics(res):
    return {k: round(res[k], 4) for k in ("ndcg_at_10", "recall_at_100", "mrr_at_10")}


# ---------------------------------------------------------------- E4
def e4(ds, qs, bases, ps):
    from scipy.stats import wilcoxon

    table, sweep, interp, wil, summ = [], [], [], [], []
    base_res = {m: evaluate(bases[m], ds.qrels) for m in METHODS}
    fam = len(METHODS) * 2
    for m in METHODS:
        table.append({"method": m, "cross_encoder": "yok", "top_n": 0, **metrics(base_res[m])})
        summ.append(dict(experiment="E4", group="tum_sorgular", method=m, params="ce=yok", n_queries=len(qs),
                         **metrics(base_res[m])))
        for n in TOPNS:
            r = evaluate(rerank_run(bases[m], ps, n), ds.qrels)
            row = {"method": m, "cross_encoder": "var", "top_n": n, **metrics(r)}
            sweep.append(row)
            summ.append(dict(experiment="E4", group="tum_sorgular", method=m, params=f"ce=var;top_n={n}",
                             n_queries=len(qs), **metrics(r)))
            if n == MAIN_N:
                table.append(row)
            if n in (20, MAIN_N):
                a = np.array([r["per_query"][q]["ndcg_at_10"] for q in qs])
                b = np.array([base_res[m]["per_query"][q]["ndcg_at_10"] for q in qs])
                d = a - b
                p = float(wilcoxon(a, b).pvalue) if np.any(d != 0) else 1.0
                wil.append({"yontem": m, "top_n": n, "n": len(qs), "ort_ndcg_ce_yok": round(b.mean(), 4),
                            "ort_ndcg_ce_var": round(a.mean(), 4), "ort_fark": round(d.mean(), 4),
                            "kazanan_sorgu": int((d > 0).sum()), "kaybeden_sorgu": int((d < 0).sum()),
                            "esit": int((d == 0).sum()), "wilcoxon_p": f"{p:.3g}",
                            "bonferroni_esik": f"{0.05/fam:.4f}", "anlamli": "evet" if p < 0.05 / fam else "hayir"})
        for lam in LAMBDAS:  # ek: CE + ilk aşama skoru karışımı
            r = evaluate(rerank_run(bases[m], ps, MAIN_N, lam), ds.qrels)
            interp.append({"method": m, "top_n": MAIN_N, "lambda_ce": lam, **metrics(r)})
    write_csv(RES / "e4_table.csv", table)
    write_csv(RES / "e4_topn.csv", sweep)
    write_csv(RES / "e4_wilcoxon.csv", wil)
    write_csv(RES / "e4_interp.csv", interp)
    update_summary(("E4",), summ)  # E5/E6 sonra eklenir
    return table, sweep, wil, interp


# ---------------------------------------------------------------- E5
def p95(x):
    return float(np.percentile(x, 95))


def e5(ds, qs, bm, de, hy, bases, ce, ps):
    ids = list(qs)[:LAT_Q]
    de.encoder.encode(["warmup"])
    retr = {}
    for name, r in (("bm25", bm), ("dense", de), ("hybrid", hy)):
        ts = []
        for q in ids:
            de.encoder.cache.clear()
            t = time.perf_counter()
            r.search(qs[q], TOP_K)
            ts.append(1000 * (time.perf_counter() - t))
        retr[name] = ts
    rows = []
    for m in METHODS:
        rows.append({"yontem": m, "top_n": 0, "n_sorgu": len(ids), "ort_ms": round(statistics.mean(retr[m]), 2),
                     "p95_ms": round(p95(retr[m]), 2), "ce_ort_ms": 0})
    plan = {"bm25": (20, 50), "dense": (20, 50), "hybrid": (10, 20, 50, 100)}
    for m, ns in plan.items():
        for n in ns:
            tot, cet = [], []
            for i, q in enumerate(ids):
                docs = [d for d, _ in top(bases[m][q])[:n]]
                ce.score(qs[q], [_doc_text(ds.corpus, d) for d in docs])
                cet.append(ce.last_ms)
                tot.append(retr[m][i] + ce.last_ms)
            rows.append({"yontem": f"{m}+ce", "top_n": n, "n_sorgu": len(ids), "ort_ms": round(statistics.mean(tot), 2),
                         "p95_ms": round(p95(tot), 2), "ce_ort_ms": round(statistics.mean(cet), 2)})
            print("  E5", rows[-1], flush=True)
    write_csv(RES / "e5_latency.csv", rows)
    return rows


# ---------------------------------------------------------------- grafikler
def figures(table, sweep, lat):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    col = {"bm25": "#4C78A8", "dense": "#F58518", "hybrid": "#54A24B"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    w = 0.38
    for i, m in enumerate(METHODS):
        no = [r for r in table if r["method"] == m and r["cross_encoder"] == "yok"][0]["ndcg_at_10"]
        ce = [r for r in table if r["method"] == m and r["cross_encoder"] == "var"][0]["ndcg_at_10"]
        ax[0].bar(i - w / 2, no, w, color=col[m], alpha=0.45)
        ax[0].bar(i + w / 2, ce, w, color=col[m])
        ax[0].text(i - w / 2, no + 0.004, f"{no:.3f}", ha="center", fontsize=8)
        ax[0].text(i + w / 2, ce + 0.004, f"{ce:.3f}", ha="center", fontsize=8)
        s = [r for r in sweep if r["method"] == m]
        ax[1].plot([r["top_n"] for r in s], [r["ndcg_at_10"] for r in s], marker="o", color=col[m], label=m)
        ax[1].axhline(no, ls=":", lw=0.8, color=col[m])
    ax[0].set_xticks(range(3)); ax[0].set_xticklabels(METHODS)
    ax[0].set_ylim(0.6, 0.76); ax[0].set_ylabel("NDCG@10")
    ax[0].set_title(f"Cross-Encoder yok (soluk) / var (top_n={MAIN_N})")
    ax[1].set_xlabel("top_n"); ax[1].set_ylabel("NDCG@10"); ax[1].set_title("top_n taraması (noktalı: CE yok)")
    ax[1].set_xticks(TOPNS); ax[1].legend()
    fig.tight_layout(); fig.savefig(FIG / "fig4_rerank.png", dpi=150); plt.close(fig)

    if not lat:
        return
    fig, ax = plt.subplots(figsize=(9, 4.2))
    labels = [f"{r['yontem']}" + (f"\nn={r['top_n']}" if r["top_n"] else "") for r in lat]
    x = np.arange(len(lat))
    ax.bar(x, [r["ort_ms"] for r in lat], 0.4, label="ortalama", color="#4C78A8")
    ax.bar(x + 0.4, [r["p95_ms"] for r in lat], 0.4, label="p95", color="#E45756")
    ax.set_yscale("log"); ax.set_ylabel("ms / sorgu (log)")
    ax.set_xticks(x + 0.2); ax.set_xticklabels(labels, fontsize=7)
    ax.set_title(f"Sorgu başına gecikme (ilk {LAT_Q} sorgu, MacBook CPU)"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "fig5_latency.png", dpi=150); plt.close(fig)


# ---------------------------------------------------------------- E6
def e6(ds, qs_all, bm, de, hy, ce):
    from hybridrag.rag.generator import OllamaClient, OllamaError
    from hybridrag.rag.prompt import build_prompt, build_sources

    qfile = ROOT / "data" / "rag_questions.jsonl"
    items = [json.loads(l) for l in qfile.read_text(encoding="utf-8").splitlines() if l.strip()]
    pre = []
    for it in items:  # önce arama + CE (torch süreci), sonra kapat, sonra Ollama
        cands = hy.search(it["question"], E6_TOPN)
        pre.append((it, ce.rerank(it["question"], cands, ds.corpus, E6_TOPN)))
    ce.close()
    de.encoder.close()
    client = OllamaClient()
    out = []
    for it, ranked in pre:
        src = build_sources(ranked, ds.corpus, 5)
        t = time.time()
        try:
            ans = client.generate(build_prompt(it["question"], src))
        except OllamaError as e:
            print("E6 atlandı:", e)
            return None
        out.append({**it, "answer": ans, "sources": [{"n": s["n"], "docid": s["docid"], "title": s["title"]} for s in src],
                    "sec": round(time.time() - t, 1)})
        print(f"  E6 {it['id']} {out[-1]['sec']}s", flush=True)
    (RES / "e6_rag.jsonl").write_text("\n".join(json.dumps(o, ensure_ascii=False) for o in out) + "\n")
    sc_path = RES / "e6_scores.csv"  # elle puanlanır; id, dogruluk, dayanma, halusinasyon_notu, cevap_sha
    sc = {r["id"]: r for r in csv.DictReader(open(sc_path, encoding="utf-8"))} if sc_path.exists() else {}
    rows = []
    for o in out:
        sha = hashlib.sha1(o["answer"].encode()).hexdigest()[:8]
        s = sc.get(o["id"], {})
        stale = s and s.get("cevap_sha") != sha
        rows.append({"id": o["id"], "tip": o["type"], "soru": o["question"], "cevap": o["answer"].replace("\n", " "),
                     "kaynaklar": "; ".join(f"[{x['n']}] {x['docid']}" for x in o["sources"]),
                     "dogruluk_1_3": "" if stale else s.get("dogruluk", ""),
                     "kaynaga_dayanma_1_3": "" if stale else s.get("dayanma", ""),
                     "halusinasyon_notu": "cevap değişti, yeniden puanla" if stale else s.get("halusinasyon_notu", ""),
                     "cevap_sha": sha})
    write_csv(RES / "e6_rag.csv", rows)
    return rows


# ---------------------------------------------------------------- ek deney
def extra(ds, qs, bases, model, method, n):
    ce = SubprocessCrossEncoder(model)
    ps = PairScores(model, ds.corpus, qs, ce)
    ps.fill({q: [d for d, _ in top(bases[method][q])[:n]] for q in qs})
    ce.close()
    rows = []
    r0 = evaluate(bases[method], ds.qrels)
    r1 = evaluate(rerank_run(bases[method], ps, n), ds.qrels)
    rows.append({"reranker": "yok", "method": method, "top_n": 0, **metrics(r0)})
    rows.append({"reranker": model, "method": method, "top_n": n, **metrics(r1)})
    write_csv(RES / "e4x_reranker.csv", rows)
    print(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["e4", "e5", "e6", "all"], default="all")
    ap.add_argument("--extra", nargs="?", const="BAAI/bge-reranker-base", help="ek reranker (varsayılan bge-reranker-base)")
    ap.add_argument("--extra-method", default="hybrid")
    ap.add_argument("--extra-n", type=int, default=20)
    a = ap.parse_args()
    ds = load_dataset()
    qs = {q: t for q, t in ds.queries.items() if q in ds.qrels}
    bm, de, hy = build_retrievers(ds)
    bases = base_runs(qs, bm, de)
    ce = SubprocessCrossEncoder()
    ps = PairScores(CROSS_ENCODER_MODEL, ds.corpus, qs, ce)
    st = a.stage
    if st in ("e4", "all"):
        t0 = time.time()
        ps.fill({q: sorted({d for m in METHODS for d, _ in top(bases[m][q])[:max(TOPNS)]}) for q in qs})
        table, sweep, wil, interp = e4(ds, qs, bases, ps)
        print("E4 tablo:", *table, sep="\n  ")
        print(f"E4 süre {time.time()-t0:.0f}s")
    else:
        table = list(csv.DictReader(open(RES / "e4_table.csv", encoding="utf-8")))
        sweep = list(csv.DictReader(open(RES / "e4_topn.csv", encoding="utf-8")))
        for r in table + sweep:
            r["ndcg_at_10"] = float(r["ndcg_at_10"]); r["top_n"] = int(r["top_n"])
    if st in ("e5", "all"):
        lat = e5(ds, qs, bm, de, hy, bases, ce, ps)
        update_summary(("E5",), [dict(experiment="E5", group="ilk_%d_sorgu" % LAT_Q, method=r["yontem"],
                                      params=f"top_n={r['top_n']};ort_ms={r['ort_ms']};p95_ms={r['p95_ms']}",
                                      n_queries=r["n_sorgu"], ndcg_at_10="", recall_at_100="", mrr_at_10="") for r in lat])
    else:
        lat = [dict(r, top_n=int(r["top_n"]), ort_ms=float(r["ort_ms"]), p95_ms=float(r["p95_ms"]))
               for r in csv.DictReader(open(RES / "e5_latency.csv", encoding="utf-8"))] if (RES / "e5_latency.csv").exists() else []
    figures(table, sweep, lat)
    if a.extra:
        ce.close()
        extra(ds, qs, bases, a.extra, a.extra_method, a.extra_n)
    if st in ("e6", "all"):
        ce.close()
        rows = e6(ds, qs, bm, de, hy, SubprocessCrossEncoder())
        if rows:
            update_summary(("E6",), [dict(experiment="E6", group=r["tip"], method="hybrid+ce+qwen2.5:3b",
                                          params=f"id={r['id']};dogruluk={r['dogruluk_1_3']};dayanma={r['kaynaga_dayanma_1_3']}",
                                          n_queries=1, ndcg_at_10="", recall_at_100="", mrr_at_10="") for r in rows])
    ce.close()
    print("bitti:", sorted(p.name for p in RES.glob("e[456]*")), sorted(p.name for p in FIG.glob("fig*")))


if __name__ == "__main__":
    main()
