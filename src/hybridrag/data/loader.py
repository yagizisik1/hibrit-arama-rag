"""SciFact (BEIR test) yükleyici. İlk çalıştırmada ir_datasets ile indirir,
sonra data/processed/ altındaki JSONL önbellekten okur."""
from __future__ import annotations

import json
from pathlib import Path

from ..config import DATA_DIR, DATASET_NAME
from ..types import Corpus, Dataset, Qrels, Queries

PROCESSED = DATA_DIR / "processed"


def make_chunk_id(doc_id: str, idx: int) -> str:
    """Uzun dokümanlar bölünürse kullanılacak id biçimi: '<docid>#<n>'."""
    return f"{doc_id}#{idx}"


def split_chunk_id(chunk_id: str) -> str:
    """chunk_id'den asıl doküman id'sini verir (chunk yoksa aynısı)."""
    return chunk_id.split("#", 1)[0]


def _cache_dir(name: str) -> Path:
    return PROCESSED / name.replace("/", "_")


def _write_jsonl(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def _download(name: str, d: Path) -> None:
    import ir_datasets

    ds = ir_datasets.load(name)
    d.mkdir(parents=True, exist_ok=True)
    _write_jsonl(d / "corpus.jsonl", ({"id": x.doc_id, "title": x.title, "text": x.text} for x in ds.docs_iter()))
    _write_jsonl(d / "queries.jsonl", ({"id": q.query_id, "text": q.text} for q in ds.queries_iter()))
    _write_jsonl(
        d / "qrels.jsonl",
        ({"qid": r.query_id, "docid": r.doc_id, "rel": int(r.relevance)} for r in ds.qrels_iter()),
    )


def load_dataset(name: str = DATASET_NAME) -> Dataset:
    d = _cache_dir(name)
    if not (d / "qrels.jsonl").exists():
        _download(name, d)
    corpus: Corpus = {r["id"]: {"title": r["title"], "text": r["text"]} for r in _read_jsonl(d / "corpus.jsonl")}
    queries: Queries = {r["id"]: r["text"] for r in _read_jsonl(d / "queries.jsonl")}
    qrels: Qrels = {}
    for r in _read_jsonl(d / "qrels.jsonl"):
        qrels.setdefault(r["qid"], {})[r["docid"]] = r["rel"]
    return Dataset(corpus=corpus, queries=queries, qrels=qrels, name=name)


def stats(ds: Dataset) -> dict:
    lens = [len((d["title"] + " " + d["text"]).split()) for d in ds.corpus.values()]
    judged = [q for q in ds.queries if q in ds.qrels]
    return {
        "dataset": ds.name,
        "docs": len(ds.corpus),
        "avg_doc_words": round(sum(lens) / len(lens), 1),
        "queries": len(ds.queries),
        "queries_with_qrels": len(judged),
        "qrel_pairs": sum(len(v) for v in ds.qrels.values()),
    }


if __name__ == "__main__":
    s = stats(load_dataset())
    print(f"veri seti          : {s['dataset']}")
    print(f"doküman sayısı     : {s['docs']}")
    print(f"ort. doküman uzunluğu: {s['avg_doc_words']} kelime")
    print(f"sorgu sayısı       : {s['queries']} (qrels'li: {s['queries_with_qrels']})")
    print(f"qrels çifti        : {s['qrel_pairs']}")
