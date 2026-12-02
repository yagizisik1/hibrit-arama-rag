import pytest

from hybridrag.base import BaseRetriever
from hybridrag.rag import OllamaClient, OllamaError, RAGPipeline
from hybridrag.rag.prompt import build_prompt, build_sources

CORPUS = {f"d{i}": {"title": f"Title {i}", "text": f"Body of document {i}."} for i in range(8)}


class Mock(BaseRetriever):
    def index(self, corpus): ...

    def search(self, query, top_k=100):
        return [(f"d{i}", 1.0 - i / 10) for i in range(8)][:top_k]


class FakeClient:
    def __init__(self):
        self.prompt = None

    def generate(self, prompt):
        self.prompt = prompt
        return "Answer from sources [1]."


def test_pipeline_returns_answer_and_five_sources():
    c = FakeClient()
    out = RAGPipeline(Mock(), CORPUS, c).answer("what?")
    assert out["answer"] == "Answer from sources [1]."
    assert [s["n"] for s in out["sources"]] == [1, 2, 3, 4, 5]
    assert out["sources"][0]["docid"] == "d0"
    assert "what?" in c.prompt


def test_prompt_rules_and_numbering():
    p = build_prompt("q?", build_sources([("d0", 1.0), ("d1", 0.5)], CORPUS))
    assert "[1] Title 0" in p and "[2] Title 1" in p
    assert "I don't know" in p  # kaynakta yoksa bilmiyorum kuralı
    assert "outside knowledge" in p


def test_ollama_down_gives_clear_error():
    cl = OllamaClient(host="http://127.0.0.1:9", timeout=2)
    with pytest.raises(OllamaError) as e:
        cl.generate("hi")
    assert "ollama serve" in str(e.value)


def test_ollama_client_parses_response(monkeypatch):
    import io, json
    import urllib.request as ur

    class R(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): pass

    monkeypatch.setattr(ur, "urlopen", lambda req, timeout=0: R(json.dumps({"response": " hi "}).encode()))
    assert OllamaClient().generate("x") == "hi"


# --- HRAG-12a: hata nedenleri + zaman aşımı sabiti ---
def _raise_urlopen(exc):
    import urllib.request as ur

    def f(req, timeout=0):
        raise exc
    return f


def test_ollama_timeout_default_120_and_env(monkeypatch):
    monkeypatch.delenv("HRAG_OLLAMA_TIMEOUT", raising=False)
    assert OllamaClient().timeout == 120.0
    monkeypatch.setenv("HRAG_OLLAMA_TIMEOUT", "45")
    assert OllamaClient().timeout == 45.0
    monkeypatch.setenv("HRAG_OLLAMA_TIMEOUT", "abc")
    assert OllamaClient().timeout == 120.0
    monkeypatch.setenv("HRAG_OLLAMA_TIMEOUT", "0")
    assert OllamaClient().timeout == 120.0
    assert OllamaClient(timeout=7).timeout == 7  # açık parametre env'i ezer


def test_ollama_error_kinds(monkeypatch):
    import socket, urllib.error, urllib.request as ur
    cl = OllamaClient(model="yok:1b", timeout=5)
    cases = [
        (urllib.error.URLError(ConnectionRefusedError(61, "refused")), "unreachable"),
        (urllib.error.HTTPError("u", 404, "nf", {}, None), "model_missing"),
        (socket.timeout("timed out"), "timeout"),
        (urllib.error.URLError(socket.timeout("timed out")), "timeout"),
    ]
    for exc, kind in cases:
        monkeypatch.setattr(ur, "urlopen", _raise_urlopen(exc))
        with pytest.raises(OllamaError) as e:
            cl.generate("x")
        assert e.value.kind == kind, (exc, e.value)
        assert "Errno" not in str(e.value) and "urlopen" not in str(e.value)
    monkeypatch.setattr(ur, "urlopen", _raise_urlopen(urllib.error.HTTPError("u", 404, "nf", {}, None)))
    with pytest.raises(OllamaError) as e:
        cl.generate("x")
    assert "yüklü değil" in str(e.value) and "ollama pull yok:1b" in str(e.value)
    assert "ollama serve" not in str(e.value)
