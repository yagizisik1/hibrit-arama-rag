from hybridrag.base import BaseRetriever, Reranker
from hybridrag.rerank import RerankedRetriever

CORPUS = {f"d{i}": {"title": f"t{i}", "text": f"text {i}"} for i in range(10)}


class MockRetriever(BaseRetriever):
    def index(self, corpus):
        self.indexed = True

    def search(self, query, top_k=100):
        return [(f"d{i}", 10.0 - i) for i in range(10)][:top_k]


class ReverseReranker(Reranker):
    """Sırayı ters çevirir: yeniden sıralamanın gerçekten uygulandığını gösterir."""

    def rerank(self, query, candidates, corpus, top_n=50):
        c = list(candidates)[:top_n]
        return sorted([(d, -s) for d, s in c], key=lambda x: -x[1])


def make(top_n):
    r = RerankedRetriever(MockRetriever(), ReverseReranker(), top_n=top_n)
    r.index(CORPUS)
    return r


def test_index_forwards_to_base():
    assert make(5).base.indexed


def test_head_reordered_tail_kept_below():
    ids = [d for d, _ in make(5).search("q", 10)]
    assert ids[:5] == ["d4", "d3", "d2", "d1", "d0"]
    assert ids[5:] == ["d5", "d6", "d7", "d8", "d9"]


def test_scores_descending_and_top_k():
    res = make(5).search("q", 7)
    assert len(res) == 7
    s = [x for _, x in res]
    assert s == sorted(s, reverse=True)


def test_search_batch_run_format():
    run = make(5).search_batch({"1": "a", "2": "b"}, top_k=6)
    assert set(run) == {"1", "2"}
    assert all(isinstance(v, float) for v in run["1"].values())
    assert len(run["1"]) == 6


def test_empty_candidates():
    class Empty(MockRetriever):
        def search(self, query, top_k=100):
            return []
    r = RerankedRetriever(Empty(), ReverseReranker(), top_n=5)
    r.index(CORPUS)
    assert r.search("q") == []
