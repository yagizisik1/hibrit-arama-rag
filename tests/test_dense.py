"""Dense testleri. Gerçek indeks (indexes/embeddings) yoksa atlanır: önce scripts/build_index.py."""
import json
import sys

import numpy as np
import pytest

from hybridrag.retrieval.dense import EMB_DIR, DenseRetriever, QueryEncoder, slug
from hybridrag.retrieval.fusion import rrf
from hybridrag.retrieval.hybrid import HybridRetriever

BGE = "BAAI/bge-small-en-v1.5"
have_index = (EMB_DIR / f"{slug(BGE)}_docs.npy").exists()


@pytest.fixture(scope="module")
def dense():
    from hybridrag.data.loader import load_dataset

    ds = load_dataset()
    r = DenseRetriever("bge")
    r.index(ds.corpus)
    yield ds, r
    r.encoder.close()


@pytest.mark.skipif(not have_index, reason="indeks yok")
def test_embeddings_normalized_and_shape(dense):
    ds, r = dense
    emb = np.load(r.emb_path)
    assert emb.shape == (len(ds.corpus), 384)
    assert np.allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-4)
    assert json.loads(open(str(r.emb_path) + ".ids.json").read()) == list(ds.corpus)


@pytest.mark.skipif(not have_index, reason="indeks yok")
def test_search_order_and_self_retrieval(dense):
    ds, r = dense
    d = next(iter(ds.corpus))
    res = r.search(ds.corpus[d]["title"], 10)
    assert len(res) == 10
    scores = [s for _, s in res]
    assert scores == sorted(scores, reverse=True)
    assert d in [x for x, _ in res[:5]]  # başlığıyla kendi dokümanı üst sıralarda gelmeli


@pytest.mark.skipif(not have_index, reason="indeks yok")
def test_search_batch_matches_search(dense):
    ds, r = dense
    qs = dict(list(ds.queries.items())[:3])
    b = r.search_batch(qs, 10)
    for q, t in qs.items():
        assert [d for d, _ in r.search(t, 10)] == list(b[q])


@pytest.mark.skipif(not have_index, reason="indeks yok")
def test_hybrid_serial_equals_parallel(dense):
    from hybridrag.retrieval.bm25 import BM25Retriever

    ds, r = dense
    bm = BM25Retriever()
    bm.index(ds.corpus)
    q = next(iter(ds.queries.values()))
    s = HybridRetriever(bm, r, parallel=False).search(q, 20)
    p = HybridRetriever(bm, r, parallel=True).search(q, 20)
    assert s == p
    # RRF fonksiyonuyla aynı sonuç
    ref = rrf([{"q": dict(bm.search(q, 100))}, {"q": dict(r.search(q, 100))}])["q"]
    assert [d for d, _ in s][:5] == [d for d, _ in sorted(ref.items(), key=lambda x: (-x[1], x[0]))[:5]]


def test_dense_module_never_imports_torch():
    # dense.py faiss ile yaşar; torch bu süreçte yüklenmemeli
    import hybridrag.retrieval.dense  # noqa: F401

    assert "torch" not in sys.modules
