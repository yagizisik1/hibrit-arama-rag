"""Yağız zip'ini hazırlar: docs/teslim/yagiz-modul1.zip (Modül 1 dosyaları; Fatih modülü, veri ve indeks girmez).
Çalıştır: python scripts/make_teslim_zip.py
"""
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "teslim" / "yagiz-modul1.zip"
PREFIX = "hibrit-arama-rag/"

INCLUDE_DIRS = ["src/hybridrag/data", "src/hybridrag/retrieval", "src/hybridrag/evaluation", "tests", "results", "report"]
INCLUDE_FILES = ["src/hybridrag/__init__.py", "src/hybridrag/config.py", "src/hybridrag/base.py", "src/hybridrag/types.py",
                 "data/synonym_queries.jsonl", "README.md", "requirements.txt", ".gitignore", "pytest.ini",
                 "scripts/build_index.py", "scripts/check_env.py", "scripts/measure_latency.py",
                 "scripts/run_experiments.py", "scripts/experiments_yagiz.py", "scripts/make_teslim_zip.py"]
# Fatih modülüne ait testler ve sonuçlar zip'e girmez
EXCLUDE_TESTS = {"test_api.py", "test_rag.py", "test_rerank.py"}
EXCLUDE_RESULT_PREFIX = ("e4_", "e4x_", "e5_", "e6_", "cache_")
EXCLUDE_FIGURES = {"fig4_rerank.png", "fig5_latency.png"}  # Fatih (E4/E5)
SUMMARY_DROP = ("E4,", "E5,", "E6,")  # summary.csv içinde Fatih satırları
EXCLUDE_PARTS = {"__pycache__", ".pytest_cache", ".venv", "indexes", "rerank", "rag", "api", "ui"}
EXCLUDE_SUFFIX = (".faiss", ".npy", ".pyc", ".env", ".log")


def ok(p: Path) -> bool:
    rel = p.relative_to(ROOT)
    if EXCLUDE_PARTS & set(rel.parts) or p.suffix in EXCLUDE_SUFFIX or p.name == ".env" or p.name == ".DS_Store":
        return False
    if rel.parts[0] == "tests" and p.name in EXCLUDE_TESTS:
        return False
    if rel.parts[0] == "results" and p.name.startswith(EXCLUDE_RESULT_PREFIX):
        return False
    if p.name in EXCLUDE_FIGURES:
        return False
    return True


def summary_for_zip(text: str) -> str:
    return "".join(l for l in text.splitlines(keepends=True) if not l.startswith(SUMMARY_DROP))


def readme_for_zip(text: str) -> str:
    return re.sub(r"<!-- FATIH-BASLA -->.*?<!-- FATIH-BITIS -->\n*", "", text, flags=re.S)


def main():
    files = [ROOT / f for f in INCLUDE_FILES]
    for d in INCLUDE_DIRS:
        files += [p for p in sorted((ROOT / d).rglob("*")) if p.is_file()]
    files = [p for p in files if p.exists() and ok(p)]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        OUT.unlink()
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            arc = PREFIX + p.relative_to(ROOT).as_posix()
            if p.name == "README.md" and p.parent == ROOT:
                z.writestr(arc, readme_for_zip(p.read_text(encoding="utf-8")))
            elif p.name == "summary.csv" and p.parent.name == "results":
                z.writestr(arc, summary_for_zip(p.read_text(encoding="utf-8")))
            else:
                z.write(p, arc)
    print(f"{OUT} ({len(files)} dosya)")


if __name__ == "__main__":
    sys.exit(main())
