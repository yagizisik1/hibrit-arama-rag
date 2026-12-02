"""Ortam kontrolü: Python, importlar, SciFact, Ollama."""
import importlib
import json
import sys
import urllib.request

ok = True


def step(name, fn):
    global ok
    try:
        print(f"[OK]   {name}: {fn()}")
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"[FAIL] {name}: {type(e).__name__}: {e}")


def py():
    assert sys.version_info[:2] == (3, 11), sys.version
    return sys.version.split()[0]


step("python", py)

for m in ["rank_bm25", "bm25s", "sentence_transformers", "ir_datasets", "beir", "ranx",
          "nltk", "fastapi", "uvicorn", "streamlit", "transformers", "ollama", "pytest",
          "matplotlib", "numpy", "scipy"]:
    step(f"import {m}", lambda m=m: getattr(importlib.import_module(m), "__version__", "ok"))
# torch ve faiss ayrı süreçte kullanılmalı (README R1); burada yalnız sürüm bakılır.
step("import torch", lambda: importlib.import_module("torch").__version__)


def nltk_data():
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem.snowball import SnowballStemmer
    for p in ("stopwords", "punkt", "punkt_tab"):
        nltk.download(p, quiet=True)
    return f"stopwords={len(stopwords.words('english'))}, stem(running)={SnowballStemmer('english').stem('running')}"


step("nltk veri", nltk_data)


def scifact():
    import ir_datasets
    ds = ir_datasets.load("beir/scifact/test")
    ndocs = sum(1 for _ in ds.docs_iter())
    nq = sum(1 for _ in ds.queries_iter())
    assert (ndocs, nq) == (5183, 300), (ndocs, nq)
    return f"{ndocs} doküman / {nq} sorgu"


step("SciFact", scifact)


def ollama():
    body = json.dumps({"model": "qwen2.5:3b", "stream": False,
                       "messages": [{"role": "user", "content": "What is the capital of France? Answer in one word."}]}).encode()
    req = urllib.request.Request("http://127.0.0.1:11434/api/chat", body, {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=120))
    return r["message"]["content"].strip()


step("Ollama qwen2.5:3b", ollama)
print("SONUÇ:", "TEMİZ" if ok else "HATA VAR")
sys.exit(0 if ok else 1)
