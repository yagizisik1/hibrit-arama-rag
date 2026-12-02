import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("exp_y", ROOT / "scripts" / "experiments_yagiz.py")
exp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp)


def test_synonym_file_shape():
    rows = [json.loads(x) for x in (ROOT / "data" / "synonym_queries.jsonl").read_text(encoding="utf-8").splitlines()]
    assert 30 <= len(rows) <= 50
    assert len({r["id"] for r in rows}) == len(rows)
    for r in rows:
        assert r["id"] == "syn_" + r["orig_id"]
        assert r["text"].strip() and r["text"] != r["original"]


def test_weighted_run_alpha_ends():
    rb = {"q": {"a": 3.0, "b": 1.0}}
    rd = {"q": {"b": 0.9, "a": 0.1}}
    assert max(exp.weighted_run(rb, rd, 0.0)["q"], key=exp.weighted_run(rb, rd, 0.0)["q"].get) == "a"
    assert max(exp.weighted_run(rb, rd, 1.0)["q"], key=exp.weighted_run(rb, rd, 1.0)["q"].get) == "b"


def test_overlap_definition():
    class DS:
        queries = {"q": "heart attack risk"}
        qrels = {"q": {"d": 1, "x": 0}}
        corpus = {"d": {"title": "Heart", "text": "A risk study."}, "x": {"title": "", "text": "nothing"}}

    ov = exp.overlap_scores(DS, ["q"])
    assert abs(ov["q"] - 2 / 3) < 1e-9  # heart, risk ortak; attack yok
