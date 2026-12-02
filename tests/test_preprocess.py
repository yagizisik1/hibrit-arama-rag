from hybridrag.data.preprocess import prepare_for_dense, tokenize_for_bm25
from hybridrag.data.loader import make_chunk_id, split_chunk_id


def test_lowercase_punct_stopword_stem():
    assert tokenize_for_bm25("The Cats, are RUNNING!") == ["cat", "run"]


def test_same_function_same_output_for_query_and_doc():
    assert tokenize_for_bm25("Gene expression.") == tokenize_for_bm25("gene   expression")


def test_empty_and_only_stopwords():
    assert tokenize_for_bm25("") == []
    assert tokenize_for_bm25("the of and") == []


def test_dense_keeps_text():
    assert prepare_for_dense({"title": "T", "text": "The Cats."}) == "T. The Cats."
    assert prepare_for_dense({"title": "", "text": "x"}) == "x"


def test_chunk_id():
    assert split_chunk_id(make_chunk_id("123", 4)) == "123"
    assert split_chunk_id("123") == "123"
