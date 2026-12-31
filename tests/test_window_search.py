import numpy as np
import pytest

from corpora import assert_same_top_k, random_corpus, random_queries
from hybrid_retrieval import BM25Index
from hybrid_retrieval.bm25 import Method
from hybrid_retrieval.window_search import SHORT_LIST, build_blocks


@pytest.fixture(scope="module")
def corpus_index() -> BM25Index:
    docs = random_corpus(seed=1, num_docs=2000)
    return BM25Index(list(docs), list(docs.values()))


def test_blocks() -> None:
    # Term 0 has 300 postings, term 1 has 1.
    offsets = np.array([0, 300, 301], dtype=np.int64)
    postings = np.append(np.arange(0, 900, 3), 5).astype(np.int32)
    impacts = np.random.default_rng(0).random(301).astype(np.float32)
    block_offsets, block_last, block_max = build_blocks(offsets, postings, impacts, size=128)
    assert block_offsets.tolist() == [0, 3, 4]
    assert block_last.tolist() == [postings[127], postings[255], postings[299], 5]
    assert block_max.tolist() == [
        impacts[:128].max(), impacts[128:256].max(), impacts[256:300].max(), impacts[300]
    ]


@pytest.mark.parametrize("window", [1, 7, 64, 4096])
@pytest.mark.parametrize("k", [1, 10, 100])
@pytest.mark.parametrize("share", [None, 0.5, 0.1, 0.01, 0.0])
def test_window_matches_truth(
    corpus_index: BM25Index, monkeypatch: pytest.MonkeyPatch, window: int, k: int,
    share: float | None,
) -> None:
    monkeypatch.setattr(corpus_index, "WINDOW", window)
    allowed = None
    if share is not None:
        allowed = np.random.default_rng(0).random(len(corpus_index)) < share
    for query in random_queries(seed=2, n=50):
        assert_same_top_k(corpus_index, query, k, "window_scan", allowed)


@pytest.mark.parametrize("window", [2, 4096])
def test_ties(monkeypatch: pytest.MonkeyPatch, window: int) -> None:
    # With a window of 2 the five identical documents are in three windows.
    index = BM25Index(list("abcde"), ["cat dog"] * 5)
    monkeypatch.setattr(index, "WINDOW", window)
    got = index.search("cat dog", k=3, method="window_scan")
    assert [d for d, _ in got] == ["a", "b", "c"]


@pytest.mark.parametrize("num_docs", [1, 127, 128, 129])
def test_small_collections(num_docs: int) -> None:
    docs = random_corpus(seed=4, num_docs=num_docs)
    index = BM25Index(list(docs), list(docs.values()))
    for query in random_queries(seed=5, n=20):
        assert_same_top_k(index, query, 10, "window_scan")


def test_empty_collection_and_unknown_term(corpus_index: BM25Index) -> None:
    assert BM25Index([], []).search("cat", method="window_scan") == []
    assert corpus_index.search("zebra", method="window_scan") == []


def test_window_skips_work(monkeypatch: pytest.MonkeyPatch) -> None:
    docs = random_corpus(seed=3, num_docs=5000)
    index = BM25Index(list(docs), list(docs.values()))
    monkeypatch.setattr(index, "WINDOW", 64)
    index.search("the w1 w2 w3", method="window_scan")
    assert 0 < index.last_postings_scored < index.num_postings("the w1 w2 w3") / 2


@pytest.mark.parametrize("k", [1, 10, 100])
@pytest.mark.parametrize("share", [1.0, 0.5, 0.1, 0.01, 0.0])
def test_allowed_scan_matches_truth(corpus_index: BM25Index, k: int, share: float) -> None:
    allowed = np.random.default_rng(0).random(len(corpus_index)) < share
    for query in random_queries(seed=2, n=50):
        assert_same_top_k(corpus_index, query, k, "allowed_scan", allowed)


def test_allowed_scan_needs_a_filter(corpus_index: BM25Index) -> None:
    with pytest.raises(ValueError, match="allowed_scan"):
        corpus_index.search("the w1", method="allowed_scan")


def test_paths_agree(corpus_index: BM25Index) -> None:
    allowed = np.random.default_rng(3).random(len(corpus_index)) < 0.05
    for query in random_queries(seed=6, n=50):
        terms = corpus_index.term_ids(query)
        a, b, c = (
            corpus_index.search_terms(terms, 10, m, allowed)[1].tolist()
            for m in ("window", "window_scan", "allowed_scan")
        )
        assert a == pytest.approx(b, rel=1e-9)
        assert a == pytest.approx(c, rel=1e-9)


def test_path_choice(corpus_index: BM25Index, monkeypatch: pytest.MonkeyPatch) -> None:
    allowed = np.random.default_rng(3).random(len(corpus_index)) < 0.05
    query = "the w1 w2 w3"

    def work(method: Method) -> int:
        corpus_index.search(query, method=method, allowed=allowed)
        return corpus_index.last_postings_scored

    # The two paths score a different number of postings, which shows the one that ran.
    assert work("window_scan") != work("allowed_scan")
    monkeypatch.setattr(corpus_index, "PATH_RATIO", 0.0)
    assert work("window") == work("window_scan")
    monkeypatch.setattr(corpus_index, "PATH_RATIO", float("inf"))
    assert work("window") == work("allowed_scan")
    # Without a filter there is only one path.
    assert_same_top_k(corpus_index, query, 10, "window")


@pytest.fixture(scope="module")
def long_list_index() -> BM25Index:
    """Lists longer than SHORT_LIST, whose limits come from blocks and not from postings."""
    rng = np.random.default_rng(7)
    n = 12_000
    # "c0" is in one continuous part of the collection only. The rest are spread out.
    present = {f"c{i}": rng.random(n) < p for i, p in enumerate([0.9, 0.7, 0.4, 0.25, 0.01])}
    present["c0"][:4_000] = False
    present["c0"][8_000:] = False
    counts = rng.integers(1, 6, size=(n, len(present)))
    texts = [
        " ".join(
            [w for j, w in enumerate(present) if present[w][i] for _ in range(counts[i, j])]
            + ["pad"] * int(rng.integers(0, 20))
        )
        for i in range(n)
    ]
    index = BM25Index([str(i) for i in range(n)], texts)
    lengths = [index.num_postings(w) for w in present]
    assert min(lengths[:4]) > SHORT_LIST > lengths[4]
    return index


@pytest.mark.parametrize("window", [100, 1024, 8192])
@pytest.mark.parametrize("share", [None, 0.1, 0.01])
def test_long_lists_match_truth(
    long_list_index: BM25Index, monkeypatch: pytest.MonkeyPatch, window: int, share: float | None
) -> None:
    monkeypatch.setattr(long_list_index, "WINDOW", window)
    allowed = None
    if share is not None:
        allowed = np.random.default_rng(0).random(len(long_list_index)) < share
    methods: list[Method] = ["window_scan"] if allowed is None else ["window_scan", "allowed_scan"]
    for query in ["c0", "c1 c2", "c0 c3", "c0 c1 c2 c3", "c1 c4", "c0 c1 c2 c3 c4 pad"]:
        for k in [1, 10, 100]:
            for method in methods:
                assert_same_top_k(long_list_index, query, k, method, allowed)
