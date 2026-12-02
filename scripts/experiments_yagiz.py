"""Modül 1 deneyleri: E1 (ana karşılaştırma), E2 (alt kümeler), E3 (birleştirme ayarları), E7 (anlamlılık).

Çalıştır:  python scripts/experiments_yagiz.py
Çıktılar:  results/summary.csv, results/e1_main.csv, results/e2_subsets.csv, results/e3_rrf_k.csv,
           results/e3_alpha.csv, results/e3_dev_protocol.csv, results/e7_wilcoxon.csv, results/run_config.json,
           results/figures/fig1_main.png, fig2_subsets.png, fig3_alpha.png, fig6_per_query_diff.png

Tekrarlanabilirlik: tüm rastgelelik SEED ile sabit (dev/test bölmesi). Torch bu süreçte yüklenmez (faiss çökmesi),
sorgu vektörleri ayrı süreçte üretilir.
"""
from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybridrag.config import BM25_B, BM25_K1, DENSE_MODEL, RESULTS_DIR, RRF_K, TOP_K  # noqa: E402
from hybridrag.data.loader import load_dataset  # noqa: E402
from hybridrag.data.preprocess import doc_text_for_bm25, tokenize_for_bm25  # noqa: E402
from hybridrag.evaluation.metrics import evaluate  # noqa: E402
from hybridrag.retrieval.fusion import rrf, weighted_fusion  # noqa: E402

SEED = 42
DEV_FRACTION = 0.20
RRF_KS = (10, 30, 60, 100)
ALPHAS = [round(i / 10, 1) for i in range(11)]
FIG_DIR = RESULTS_DIR / "figures"
SYN_PATH = ROOT / "data" / "synonym_queries.jsonl"
METRICS = ("ndcg_at_10", "recall_at_100", "mrr_at_10")
SUMMARY: list[dict] = []


def top(run, k=TOP_K):
    return {q: dict(sorted(v.items(), key=lambda x: (-x[1], x[0]))[:k]) for q, v in run.items()}


def rrf_run(rb, rd, k=RRF_K):
    return top(rrf([rb, rd], k))


def weighted_run(rb, rd, alpha):
    """alpha = dense ağırlığı (0 = yalnız BM25, 1 = yalnız dense)."""
    return top(weighted_fusion([rb, rd], [1 - alpha, alpha]))


def score(run, qrels, qids):
    sub = {q: qrels[q] for q in qids}
    res = evaluate(run, sub)
    return {m: res[m] for m in METRICS}, {q: v["ndcg_at_10"] for q, v in res["per_query"].items()}


def add(exp, group, method, params, n, m):
    SUMMARY.append({"experiment": exp, "group": group, "method": method, "params": params, "n_queries": n,
                    **{k: round(m[k], 4) for k in METRICS}})


def write_csv(name, rows):
    with open(RESULTS_DIR / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def overlap_scores(ds, qids):
    """overlap(q) = |Q ∩ D| / |Q|; Q ve D stem'lenmiş, stop-word'süz terim kümeleri.
    Birden çok alakalı doküman varsa onların overlap ortalaması alınır."""
    out = {}
    for q in qids:
        qt = set(tokenize_for_bm25(ds.queries[q]))
        if not qt:
            continue
        vals = []
        for d, r in ds.qrels[q].items():
            if r > 0 and d in ds.corpus:
                dt = set(tokenize_for_bm25(doc_text_for_bm25(ds.corpus[d])))
                vals.append(len(qt & dt) / len(qt))
        if vals:
            out[q] = sum(vals) / len(vals)
    return out


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import wilcoxon

    from hybridrag.retrieval.bm25 import BM25Retriever
    from hybridrag.retrieval.dense import DenseRetriever

    random.seed(SEED)
    np.random.seed(SEED)
    RESULTS_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    ds = load_dataset()
    qids = sorted(q for q in ds.queries if q in ds.qrels)
    syn = [json.loads(line) for line in SYN_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    syn_q = {s["id"]: s["text"] for s in syn}
    syn_qrels = {s["id"]: ds.qrels[s["orig_id"]] for s in syn}  # yeni sorgu orijinalin qrels'ini devralır
    all_q = {**{q: ds.queries[q] for q in qids}, **syn_q}
    all_qrels = {**ds.qrels, **syn_qrels}
    print(f"sorgu: {len(qids)}, eş anlamlı: {len(syn)}", flush=True)

    bm = BM25Retriever(BM25_K1, BM25_B)
    bm.index(ds.corpus)
    de = DenseRetriever("bge")
    de.index(ds.corpus)
    rb = bm.search_batch(all_q, TOP_K)
    rd = de.search_batch(all_q, TOP_K)
    de.encoder.close()
    rh = rrf_run(rb, rd)
    rw = weighted_run(rb, rd, 0.5)
    runs = {"bm25": top(rb), "dense": top(rd), "hybrid_rrf": rh, "hybrid_weighted": rw}

    # ---------- E1 ----------
    e1, per_q = [], {}
    for name, run in runs.items():
        m, pq = score(run, all_qrels, qids)
        per_q[name] = pq
        e1.append({"method": name, **{k: round(v, 4) for k, v in m.items()}})
        add("E1", "tum_sorgular", name, f"k={RRF_K};alpha=0.5", len(qids), m)
    write_csv("e1_main.csv", e1)
    print("E1:", *[f"{r['method']}={r['ndcg_at_10']}" for r in e1])

    # ---------- E2 ----------
    ov = overlap_scores(ds, qids)
    vals = np.array(list(ov.values()))
    lo_t, hi_t = np.percentile(vals, 25), np.percentile(vals, 75)
    low = [q for q, v in ov.items() if v <= lo_t]
    high = [q for q, v in ov.items() if v >= hi_t]
    syn_ids = [s["id"] for s in syn]
    orig_ids = [s["orig_id"] for s in syn]
    groups = {"tum": qids, "dusuk_ortusme": low, "yuksek_ortusme": high,
              "es_anlamli_orijinal": orig_ids, "es_anlamli_yeni": syn_ids}
    e2 = []
    for g, ids in groups.items():
        for name, run in runs.items():
            m, _ = score(run, all_qrels, ids)
            e2.append({"group": g, "n_queries": len(ids), "method": name,
                       **{k: round(v, 4) for k, v in m.items()}})
            add("E2", g, name, f"alt_kume;esik_dusuk={lo_t:.3f};esik_yuksek={hi_t:.3f}", len(ids), m)
    write_csv("e2_subsets.csv", e2)
    (RESULTS_DIR / "e2_overlap_thresholds.json").write_text(json.dumps(
        {"low_threshold_q25": round(float(lo_t), 4), "high_threshold_q75": round(float(hi_t), 4),
         "n_low": len(low), "n_high": len(high), "n_synonym": len(syn_ids),
         "tanim": "overlap = |Q ∩ D| / |Q|, stem'li ve stop-word'süz terim kümeleri; alakalı dokümanların ortalaması"},
        indent=1, ensure_ascii=False))
    print("E2 eşikler:", round(float(lo_t), 3), round(float(hi_t), 3), "n:", len(low), len(high), len(syn_ids))

    # ---------- E3 ----------
    e3k, e3a = [], []
    for k in RRF_KS:
        m, _ = score(rrf_run(rb, rd, k), all_qrels, qids)
        e3k.append({"rrf_k": k, **{x: round(v, 4) for x, v in m.items()}})
        add("E3", "tum_sorgular", "hybrid_rrf", f"k={k}", len(qids), m)
    for a in ALPHAS:
        m, _ = score(weighted_run(rb, rd, a), all_qrels, qids)
        e3a.append({"alpha": a, **{x: round(v, 4) for x, v in m.items()}})
        add("E3", "tum_sorgular", "hybrid_weighted", f"alpha={a}", len(qids), m)
    write_csv("e3_rrf_k.csv", e3k)
    write_csv("e3_alpha.csv", e3a)

    # Ayar protokolü: sorguların %20'si dev; en iyi k ve alpha dev'de seçilir, kalan %80 test'te raporlanır.
    rng = random.Random(SEED)
    shuffled = qids[:]
    rng.shuffle(shuffled)
    n_dev = round(DEV_FRACTION * len(qids))
    dev, test = sorted(shuffled[:n_dev]), sorted(shuffled[n_dev:])

    def ndcg_of(run, ids):
        return score(run, all_qrels, ids)[0]["ndcg_at_10"]

    best_k = max(RRF_KS, key=lambda k: (ndcg_of(rrf_run(rb, rd, k), dev), -abs(k - RRF_K)))
    best_a = max(ALPHAS, key=lambda a: (ndcg_of(weighted_run(rb, rd, a), dev), -abs(a - 0.5)))
    proto = [
        {"method": "hybrid_rrf", "ayar": f"k={RRF_K} (varsayılan)", "dev_ndcg": round(ndcg_of(rrf_run(rb, rd, RRF_K), dev), 4),
         "test_ndcg": round(ndcg_of(rrf_run(rb, rd, RRF_K), test), 4)},
        {"method": "hybrid_rrf", "ayar": f"k={best_k} (dev'de seçildi)", "dev_ndcg": round(ndcg_of(rrf_run(rb, rd, best_k), dev), 4),
         "test_ndcg": round(ndcg_of(rrf_run(rb, rd, best_k), test), 4)},
        {"method": "hybrid_weighted", "ayar": "alpha=0.5 (varsayılan)", "dev_ndcg": round(ndcg_of(weighted_run(rb, rd, 0.5), dev), 4),
         "test_ndcg": round(ndcg_of(weighted_run(rb, rd, 0.5), test), 4)},
        {"method": "hybrid_weighted", "ayar": f"alpha={best_a} (dev'de seçildi)", "dev_ndcg": round(ndcg_of(weighted_run(rb, rd, best_a), dev), 4),
         "test_ndcg": round(ndcg_of(weighted_run(rb, rd, best_a), test), 4)},
    ]
    write_csv("e3_dev_protocol.csv", proto)
    print("E3 dev protokolü:", proto)

    # ---------- E7 ----------
    pairs = [("hybrid_rrf", "bm25", qids), ("hybrid_rrf", "dense", qids), ("hybrid_weighted", "bm25", qids),
             ("hybrid_weighted", "dense", qids), ("dense", "bm25", qids),
             ("hybrid_rrf", "bm25", syn_ids), ("dense", "bm25", syn_ids)]
    alpha_family = 0.05 / len(pairs)
    e7 = []
    for a, b, ids in pairs:
        va = np.array([score(runs[a], all_qrels, ids)[1][q] for q in ids])
        vb = np.array([score(runs[b], all_qrels, ids)[1][q] for q in ids])
        d = va - vb
        p = float(wilcoxon(va, vb).pvalue) if np.any(d != 0) else 1.0
        e7.append({"karsilastirma": f"{a} vs {b}", "sorgu_seti": "tum" if ids is qids else "es_anlamli_yeni",
                   "n": len(ids), "ort_ndcg_a": round(float(va.mean()), 4), "ort_ndcg_b": round(float(vb.mean()), 4),
                   "ort_fark": round(float(d.mean()), 4), "kazanan_sorgu": int((d > 0).sum()),
                   "kaybeden_sorgu": int((d < 0).sum()), "esit": int((d == 0).sum()),
                   "wilcoxon_p": f"{p:.3g}", "bonferroni_esik": f"{alpha_family:.4f}",
                   "anlamli": "evet" if p < alpha_family else "hayir"})
    write_csv("e7_wilcoxon.csv", e7)
    for r in e7:
        print("E7:", r["karsilastirma"], r["sorgu_seti"], r["ort_fark"], r["wilcoxon_p"], r["anlamli"])

    # ---------- özet + yapılandırma ----------
    write_csv("summary.csv", SUMMARY)
    (RESULTS_DIR / "run_config.json").write_text(json.dumps({
        "seed": SEED, "dataset": ds.name, "n_queries": len(qids), "n_synonym_queries": len(syn_ids),
        "bm25_k1": BM25_K1, "bm25_b": BM25_B, "dense_model": DENSE_MODEL, "rrf_k_default": RRF_K,
        "rrf_k_sweep": list(RRF_KS), "alpha_sweep": ALPHAS, "top_k": TOP_K,
        "dev_fraction": DEV_FRACTION, "n_dev": len(dev), "n_test": len(test),
        "dev_secilen_k": best_k, "dev_secilen_alpha": best_a}, indent=1))

    # ---------- grafikler ----------
    names = list(runs)
    fig, ax = plt.subplots(figsize=(6, 4))
    vals1 = [r["ndcg_at_10"] for r in e1]
    bars = ax.bar(names, vals1, color=["#888", "#4c78a8", "#f58518", "#54a24b"])
    ax.bar_label(bars, fmt="%.3f")
    ax.set_ylim(min(vals1) - 0.05, max(vals1) + 0.03)
    ax.set_ylabel("NDCG@10")
    ax.set_title(f"SciFact, {len(qids)} sorgu")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_main.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.2))
    gl = list(groups)
    w = 0.2
    for i, name in enumerate(names):
        ys = [next(r["ndcg_at_10"] for r in e2 if r["group"] == g and r["method"] == name) for g in gl]
        ax.bar(np.arange(len(gl)) + (i - 1.5) * w, ys, w, label=name)
    ax.set_xticks(np.arange(len(gl)))
    ax.set_xticklabels([f"{g}\n(n={len(groups[g])})" for g in gl], fontsize=8)
    ax.set_ylabel("NDCG@10")
    ax.legend(fontsize=8)
    ax.set_title("Alt kümelere göre NDCG@10")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_subsets.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ALPHAS, [r["ndcg_at_10"] for r in e3a], marker="o")
    ax.set_xlabel("alpha (0 = yalnız BM25, 1 = yalnız dense)")
    ax.set_ylabel("NDCG@10")
    ax.set_title("Ağırlıklı birleştirmede alpha taraması")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_alpha.png", dpi=150)
    plt.close(fig)

    diff = np.array(sorted((per_q["hybrid_rrf"][q] - per_q["bm25"][q] for q in qids), reverse=True))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar(range(len(diff)), diff, width=1.0, color=np.where(diff >= 0, "#54a24b", "#e45756"))
    ax.set_xlabel("sorgular (farka göre sıralı)")
    ax.set_ylabel("NDCG@10 farkı (Hibrit - BM25)")
    ax.set_title(f"Hibrit kazanan {int((diff > 0).sum())}, kaybeden {int((diff < 0).sum())}, eşit {int((diff == 0).sum())}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_per_query_diff.png", dpi=150)
    plt.close(fig)
    print("bitti")


if __name__ == "__main__":
    main()
