import inspect

from hybridrag import config
from hybridrag.base import BaseRetriever, Reranker


def test_config_constants():
    assert (config.BM25_K1, config.BM25_B, config.RRF_K, config.TOP_K) == (1.2, 0.75, 60, 100)


def test_interface_signatures():
    assert list(inspect.signature(BaseRetriever.search).parameters) == ["self", "query", "top_k"]
    assert list(inspect.signature(BaseRetriever.search_batch).parameters) == ["self", "queries", "top_k"]
    assert list(inspect.signature(Reranker.rerank).parameters) == ["self", "query", "candidates", "corpus", "top_n"]
