from fastapi.testclient import TestClient

from api.main import app


def _client():
    return TestClient(app)


def test_health():
    with _client() as c:
        r = c.get("/health")
        assert r.status_code == 200 and r.json()["status"] == "ok"


def test_search_methods():
    with _client() as c:
        for m in ("bm25", "dense", "hybrid"):
            r = c.post("/search", json={"query": "vitamin D bone", "method": m, "top_k": 3})
            assert r.status_code == 200
            hits = r.json()["hits"]
            assert 0 < len(hits) <= 3 and hits[0]["doc_id"] == "d1"


def test_search_validation():
    with _client() as c:
        assert c.post("/search", json={"query": ""}).status_code == 422
        assert c.post("/search", json={"query": "x", "method": "foo"}).status_code == 422


def test_compare():
    with _client() as c:
        r = c.post("/compare", json={"query": "breast cancer gene", "top_k": 3})
        assert r.status_code == 200
        assert set(r.json()["results"]) == {"bm25", "dense", "hybrid"}


def test_ask():
    with _client() as c:
        r = c.post("/ask", json={"question": "Does exercise help depression?"})
        assert r.status_code == 200 and r.json()["sources"] and r.json()["answer"]


def test_real_backend_dense_and_rerank_no_crash():
    """R1 regresyonu: gerçek dense (faiss + ayrı torch süreci) ve rerank API sürecini çökertmemeli.
    Ayrı süreçte, OMP_NUM_THREADS=1 ile koşar; indeks yoksa atlanır."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    import pytest

    root = Path(__file__).resolve().parents[1]
    if not (root / "indexes" / "embeddings").exists() or not (root / "data" / "processed").exists():
        pytest.skip("gerçek indeks yok")
    code = (
        "from fastapi.testclient import TestClient\n"
        "from api.main import app\n"
        "with TestClient(app) as c:\n"
        "    assert c.get('/health').json()['backend'] == 'real'\n"
        "    for m in ('bm25','dense','hybrid'):\n"
        "        for rr in (False, True):\n"
        "            r = c.post('/search', json={'query':'vitamin D bone density','method':m,'rerank':rr,'top_k':3})\n"
        "            assert r.status_code == 200 and len(r.json()['hits']) == 3, (m, rr, r.text)\n"
        "    assert set(c.post('/compare', json={'query':'gene','top_k':2}).json()['results']) == {'bm25','dense','hybrid'}\n"
        "print('ok')\n"
    )
    env = dict(os.environ, HRAG_BACKEND="real", OMP_NUM_THREADS="1", PYTHONPATH=str(root))
    env.pop("KMP_DUPLICATE_LIB_OK", None)
    r = subprocess.run([sys.executable, "-c", code], env=env, cwd=root, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr[-800:]


def test_blank_query_422():
    with _client() as c:
        for q in ("   ", "\t\n"):
            assert c.post("/search", json={"query": q}).status_code == 422
            assert c.post("/compare", json={"query": q}).status_code == 422
            assert c.post("/ask", json={"question": q}).status_code == 422


def test_query_is_stripped():
    with _client() as c:
        r = c.post("/search", json={"query": "  vitamin D bone  ", "top_k": 1})
        assert r.status_code == 200 and r.json()["query"] == "vitamin D bone"


def test_long_query_422():
    with _client() as c:
        assert c.post("/search", json={"query": "a" * 2001}).status_code == 422
        assert c.post("/compare", json={"query": "a" * 2001}).status_code == 422
        assert c.post("/ask", json={"question": "a" * 2001}).status_code == 422
        assert c.post("/search", json={"query": "a" * 2000}).status_code == 200


def test_ask_none_answer_fixed_sentence():
    with _client() as c:
        b = c.app.state.backend
        orig = b.ask
        try:
            for raw in ("NONE", " none. ", "", '"NONE"'):
                b.ask = lambda q, k, _r=raw: (_r, [])
                r = c.post("/ask", json={"question": "x y"})
                assert r.status_code == 200
                assert r.json()["answer"] == "I don't know based on the provided sources."
            b.ask = lambda q, k: ("None of the sources mention it, but X.", [])
            assert c.post("/ask", json={"question": "x y"}).json()["answer"].startswith("None of")
        finally:
            b.ask = orig


def test_ask_default_top_k_is_5():
    with _client() as c:
        b = c.app.state.backend
        orig, seen = b.ask, []
        b.ask = lambda q, k: (seen.append(k), orig(q, k))[1]
        try:
            assert c.post("/ask", json={"question": "Does exercise help depression?"}).status_code == 200
            assert c.post("/ask", json={"question": "x", "top_k": 11}).status_code == 422
            assert c.post("/ask", json={"question": "x", "top_k": 0}).status_code == 422
        finally:
            b.ask = orig
        assert seen == [5]


def _ask_with_error(kind, msg):
    from api.errors import OllamaUnavailable
    with _client() as c:
        b = c.app.state.backend
        orig = b.ask

        def boom(q, k):
            raise OllamaUnavailable(msg, kind)
        b.ask = boom
        try:
            return c.post("/ask", json={"question": "x y"})
        finally:
            b.ask = orig


def test_ask_503_unreachable():
    r = _ask_with_error("unreachable", "Ollama'ya ulaşılamıyor, `ollama serve` çalışıyor mu?")
    assert r.status_code == 503 and "ollama serve" in r.json()["detail"]


def test_ask_503_model_missing_has_no_serve_question():
    r = _ask_with_error("model_missing", "Model 'm:1b' yüklü değil: `ollama pull m:1b`")
    d = r.json()["detail"]
    assert r.status_code == 503 and "ollama pull m:1b" in d and "ollama serve" not in d


def test_ask_503_timeout_not_called_unreachable():
    r = _ask_with_error("timeout", "Ollama zamanında cevap vermedi (120 sn). Model yavaş olabilir, tekrar dene.")
    d = r.json()["detail"]
    assert r.status_code == 503 and "zamanında cevap vermedi" in d and "ulaşılamıyor" not in d


def test_ask_503_plain_connection_error_no_leak():
    with _client() as c:
        b = c.app.state.backend
        orig = b.ask
        b.ask = lambda q, k: (_ for _ in ()).throw(ConnectionError("urlopen error [Errno 61]"))
        try:
            r = c.post("/ask", json={"question": "x y"})
        finally:
            b.ask = orig
    assert r.status_code == 503 and "Errno" not in r.json()["detail"]
