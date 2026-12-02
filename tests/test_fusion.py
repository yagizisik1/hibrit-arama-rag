import math

from hybridrag.retrieval.fusion import minmax, rrf, rrf_one, weighted_fusion

# elle hesap (k=60): A: bm25 sıra1, dense sıra2 ; B: bm25 sıra2, dense sıra1 ; C: yalnız bm25 sıra3
BM25 = {"q": {"A": 9.0, "B": 5.0, "C": 1.0}}
DENSE = {"q": {"B": 0.9, "A": 0.8}}


def test_rrf_by_hand():
    out = rrf([BM25, DENSE], k=60)["q"]
    assert math.isclose(out["A"], 1 / 61 + 1 / 62)
    assert math.isclose(out["B"], 1 / 62 + 1 / 61)
    assert math.isclose(out["C"], 1 / 63)
    assert out["A"] > out["C"]


def test_rrf_k_changes_scores():
    assert math.isclose(rrf_one([{"a": 1.0}], k=10)["a"], 1 / 11)


def test_rrf_ignores_score_scale():
    big = {"q": {"A": 9000.0, "B": 5000.0, "C": 1000.0}}
    assert rrf([big, DENSE])["q"] == rrf([BM25, DENSE])["q"]


def test_rrf_query_in_only_one_run():
    out = rrf([{"q1": {"a": 1.0}}, {"q2": {"b": 1.0}}])
    assert set(out) == {"q1", "q2"}


def test_minmax():
    assert minmax({"a": 2.0, "b": 4.0, "c": 6.0}) == {"a": 0.0, "b": 0.5, "c": 1.0}
    assert minmax({"a": 3.0, "b": 3.0}) == {"a": 1.0, "b": 1.0}
    assert minmax({}) == {}


def test_weighted_by_hand():
    out = weighted_fusion([BM25, DENSE], [0.7, 0.3])["q"]
    # bm25 norm: A=1, B=0.5, C=0 ; dense norm: B=1, A=0
    assert math.isclose(out["A"], 0.7)
    assert math.isclose(out["B"], 0.35 + 0.3)
    assert math.isclose(out["C"], 0.0)
