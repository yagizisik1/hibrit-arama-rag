import math

from ranx import Qrels as RQrels, Run as RRun, evaluate as ranx_eval

from hybridrag.evaluation.metrics import evaluate, mrr_at_k, ndcg_at_k, precision_at_k, recall_at_k

# 3 sorgu, elle hesaplandı
QRELS = {"q1": {"a": 1, "c": 1}, "q2": {"x": 1}, "q3": {"m": 2, "n": 1}}
RUN = {
    "q1": {"a": 3.0, "b": 2.0, "c": 1.0},
    "q2": {"y": 3.0, "z": 2.0, "x": 1.0},
    "q3": {"n": 3.0, "m": 2.0},
}


def test_hand_q1():
    r = ["a", "b", "c"]
    # DCG = 1/log2(2) + 1/log2(4) = 1.5 ; IDCG = 1 + 1/log2(3)
    assert math.isclose(ndcg_at_k(r, QRELS["q1"], 10), 1.5 / (1 + 1 / math.log2(3)))
    assert recall_at_k(r, QRELS["q1"], 100) == 1.0
    assert mrr_at_k(r, QRELS["q1"], 10) == 1.0
    assert math.isclose(precision_at_k(r, QRELS["q1"], 5), 2 / 5)


def test_hand_q2():
    r = ["y", "z", "x"]
    assert math.isclose(ndcg_at_k(r, QRELS["q2"], 10), 1 / math.log2(4))  # 0.5
    assert mrr_at_k(r, QRELS["q2"], 10) == 1 / 3
    assert mrr_at_k(r, QRELS["q2"], 2) == 0.0


def test_hand_q3_graded():
    r = ["n", "m"]
    dcg = 1 / math.log2(2) + 3 / math.log2(3)
    idcg = 3 / math.log2(2) + 1 / math.log2(3)
    assert math.isclose(ndcg_at_k(r, QRELS["q3"], 10), dcg / idcg)


def test_filters_queries_not_in_qrels():
    res = evaluate({**RUN, "ekstra": {"a": 1.0}}, QRELS)
    assert set(res["per_query"]) == set(QRELS)


def test_matches_ranx():
    res = evaluate(RUN, QRELS)
    r = ranx_eval(RQrels.from_dict(QRELS), RRun.from_dict(RUN),
                  ["ndcg_burges@10", "recall@100", "mrr@10", "precision@5"])
    assert abs(res["ndcg_at_10"] - r["ndcg_burges@10"]) < 1e-6
    assert abs(res["recall_at_100"] - r["recall@100"]) < 1e-6
    assert abs(res["mrr_at_10"] - r["mrr@10"]) < 1e-6
    assert abs(res["precision_at_5"] - r["precision@5"]) < 1e-6


def test_matches_ranx_on_real_bm25_run():
    import json
    from pathlib import Path

    from hybridrag.data.loader import load_dataset

    trec = Path(__file__).resolve().parents[1] / "results" / "runs" / "bm25.trec"
    if not trec.exists():
        return
    run = {}
    for line in trec.read_text().splitlines():
        q, _, d, _, s, _ = line.split()
        run.setdefault(q, {})[d] = float(s)
    qrels = load_dataset().qrels
    res = evaluate(run, qrels)
    r = ranx_eval(RQrels.from_dict(qrels), RRun.from_dict(run),
                  ["ndcg_burges@10", "recall@100", "mrr@10", "precision@5"])
    assert abs(res["ndcg_at_10"] - r["ndcg_burges@10"]) < 1e-6
    assert abs(res["recall_at_100"] - r["recall@100"]) < 1e-6
    assert abs(res["mrr_at_10"] - r["mrr@10"]) < 1e-6
    assert abs(res["precision_at_5"] - r["precision@5"]) < 1e-6
