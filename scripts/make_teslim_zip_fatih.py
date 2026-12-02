"""Fatih zip'ini hazırlar: docs/teslim/fatih-modul2.zip (Modül 2: API, arayüz, rerank, RAG, E4-E6).
Veri, indeks, .venv, .env, önbellek (cache_*) girmez. Yağız zip'inin üstüne açılır.
Çalıştır: python scripts/make_teslim_zip_fatih.py
"""
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "teslim" / "fatih-modul2.zip"
PREFIX = "hibrit-arama-rag/"

INCLUDE_DIRS = ["api", "ui", "src/hybridrag/rerank", "src/hybridrag/rag", "docs/screens"]
INCLUDE_FILES = ["tests/test_api.py", "tests/test_rag.py", "tests/test_rerank.py",
                 "data/rag_questions.jsonl", "scripts/experiments_fatih.py", "scripts/make_teslim_zip_fatih.py",
                 "results/summary.csv", "results/figures/fig4_rerank.png", "results/figures/fig5_latency.png"]
RESULT_PREFIX = ("e4_", "e4x_", "e5_", "e6_")  # cache_* bilerek yok
EXCLUDE_PARTS = {"__pycache__", ".pytest_cache", ".venv", "indexes"}
EXCLUDE_SUFFIX = (".faiss", ".npy", ".pyc", ".env", ".log")


def ok(p: Path) -> bool:
    rel = p.relative_to(ROOT)
    return not (EXCLUDE_PARTS & set(rel.parts) or p.suffix in EXCLUDE_SUFFIX or p.name in (".env", ".DS_Store"))


def main():
    files = [ROOT / f for f in INCLUDE_FILES]
    for d in INCLUDE_DIRS:
        files += [p for p in sorted((ROOT / d).rglob("*")) if p.is_file()]
    files += [p for p in sorted((ROOT / "results").glob("*")) if p.is_file() and p.name.startswith(RESULT_PREFIX)]
    files = sorted({p for p in files if p.exists() and ok(p)})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        OUT.unlink()
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, PREFIX + p.relative_to(ROOT).as_posix())
    print(f"{OUT} ({len(files)} dosya)")


if __name__ == "__main__":
    sys.exit(main())
