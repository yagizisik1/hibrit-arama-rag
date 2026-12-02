from hybridrag.retrieval.bm25 import BM25Retriever
from hybridrag.retrieval.bm25_scratch import BM25Scratch

CORPUS = {
    "d1": {"title": "Gene therapy", "text": "Gene therapy treats inherited disease by editing genes."},
    "d2": {"title": "Protein folding", "text": "Protein folding is driven by hydrophobic effects in cells."},
    "d3": {"title": "Cancer cells", "text": "Cancer cells divide fast and gene mutations are common."},
    "d4": {"title": "Neurons", "text": "Neurons transmit signals across synapses in the brain."},
    "d5": {"title": "Vaccines", "text": "Vaccines train the immune system against a disease."},
}
QUERIES = ["gene mutations in cancer", "immune disease", "brain signals", "protein"]


def test_scratch_same_ranking_and_scores_as_library():
    a, b = BM25Retriever(), BM25Scratch()
    a.index(CORPUS)
    b.index(CORPUS)
    for q in QUERIES:
        ra, rb = a.search(q, 5), b.search(q, 5)
        assert [d for d, _ in ra] == [d for d, _ in rb]
        for (_, s1), (_, s2) in zip(ra, rb):
            assert abs(s1 - s2) < 1e-6


def test_real_corpus_same_ranking():
    from hybridrag.data.loader import load_dataset

    ds = load_dataset()
    a, b = BM25Retriever(), BM25Scratch()
    a.index(ds.corpus)
    b.index(ds.corpus)
    for qid in list(ds.queries)[:25]:
        ra, rb = a.search(ds.queries[qid], 20), b.search(ds.queries[qid], 20)
        assert [d for d, _ in ra][:10] == [d for d, _ in rb][:10]
        assert abs(ra[0][1] - rb[0][1]) < 1e-6


def test_pickle_roundtrip(tmp_path):
    a = BM25Retriever()
    a.index(CORPUS)
    a.save(tmp_path / "x.pkl")
    b = BM25Retriever.load(tmp_path / "x.pkl")
    assert a.search("gene", 3) == b.search("gene", 3)
