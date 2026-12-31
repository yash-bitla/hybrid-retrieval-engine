import numpy as np
import pytest

from corpora import assert_same_top_k, random_corpus, random_queries
from hybrid_retrieval import BM25Index
from hybrid_retrieval.bm25 import Method

METHODS: list[Method] = ["exhaustive", "daat", "maxscore"]


@pytest.fixture(scope="module")
def index() -> BM25Index:
    docs = random_corpus(seed=1, num_docs=2000)
    return BM25Index(list(docs), list(docs.values()))


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("k", [1, 10, 100])
@pytest.mark.parametrize("share", [0.5, 0.1, 0.01])
def test_filtered_search_matches_truth(
    index: BM25Index, method: Method, k: int, share: float
) -> None:
    allowed = np.random.default_rng(0).random(len(index)) < share
    for query in random_queries(seed=2, n=50):
        assert_same_top_k(index, query, k, method, allowed)


@pytest.mark.parametrize("method", METHODS)
def test_filter_edges(index: BM25Index, method: Method) -> None:
    query = "the w1 w2"
    none = np.zeros(len(index), dtype=np.bool_)
    assert index.search(query, method=method, allowed=none) == []

    best = index.search(query, k=5, method=method)
    one = none.copy()
    one[index.doc_ids.index(best[3][0])] = True
    assert [d for d, _ in index.search(query, method=method, allowed=one)] == [best[3][0]]

    assert index.search(query, k=5, method=method, allowed=~none) == best


@pytest.mark.parametrize("method", METHODS)
def test_bad_filter_raises(index: BM25Index, method: Method) -> None:
    n = len(index)
    for bad in (np.ones(n - 1, dtype=np.bool_), np.ones((n, 1), dtype=np.bool_), np.ones(n, int)):
        with pytest.raises(ValueError, match="allowed"):
            index.search("the w1", method=method, allowed=bad)


@pytest.mark.parametrize("method", METHODS)
def test_bad_terms_raise(index: BM25Index, method: Method) -> None:
    # Compiled code has no bounds check, so an unknown term number must not reach it.
    for bad in ([-1], [index.num_terms], [0, index.num_terms]):
        with pytest.raises(ValueError, match="term"):
            index.search_terms(np.array(bad), method=method)


@pytest.mark.parametrize("method", METHODS)
def test_repeated_terms_count_once(index: BM25Index, method: Method) -> None:
    terms = index.term_ids("the w1 w2")
    docs, scores = index.search_terms(terms, method=method)
    docs2, scores2 = index.search_terms(np.concatenate([terms, terms]), method=method)
    assert docs.tolist() == docs2.tolist()
    assert scores.tolist() == scores2.tolist()


@pytest.mark.parametrize("method", METHODS)
def test_strided_filter(index: BM25Index, method: Method) -> None:
    view = (np.random.default_rng(1).random(2 * len(index)) < 0.2)[::2]
    assert index.search("the w1", method=method, allowed=view) == index.search(
        "the w1", method=method, allowed=view.copy()
    )
    assert_same_top_k(index, "the w1", 10, method, view)


@pytest.mark.parametrize("method", METHODS)
def test_k_limits(index: BM25Index, method: Method) -> None:
    assert index.search("the w1", k=0, method=method) == []
    assert index.search("the w1", k=-3, method=method) == []
    assert_same_top_k(index, "the w1", len(index) + 50, method)
