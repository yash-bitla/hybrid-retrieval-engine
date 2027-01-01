import numpy as np
import pytest
from benchmarks.compare_bm25s import (
    correct,
    fastest,
    make_filters,
    pick,
    rival_settings,
    share_index,
    tuning_queries,
    verdict,
)

from corpora import random_corpus, random_queries
from hybrid_retrieval import BM25Index, tokenize


def test_filters() -> None:
    filters = make_filters(10_050)
    assert list(filters) == ["none", "random 10%", "random 1%", "block 1%"]
    assert filters["none"] is None

    ten, one, block = (filters[n] for n in ["random 10%", "random 1%", "block 1%"])
    assert ten is not None and one is not None and block is not None
    assert ten.mean() == pytest.approx(0.1, abs=0.02)
    assert one.mean() == pytest.approx(0.01, abs=0.005)
    assert np.flatnonzero(block).tolist() == list(range(5025, 5125))

    again = make_filters(10_050)["random 1%"]
    assert again is not None and (again == one).all()


def test_verdict() -> None:
    theirs = {"p50_ms": 2.0, "p95_ms": 5.0}
    assert verdict({"p50_ms": 1.0, "p95_ms": 5.0}, theirs, all_correct=True)
    assert not verdict({"p50_ms": 1.01, "p95_ms": 5.0}, theirs, all_correct=True)
    assert not verdict({"p50_ms": 1.0, "p95_ms": 5.01}, theirs, all_correct=True)
    assert not verdict({"p50_ms": 1.0, "p95_ms": 5.0}, theirs, all_correct=False)


def test_correct_rejects_wrong_results() -> None:
    truth = np.array([0.0, 3.0, 1.0, 2.0])  # document 0 does not match or is blocked
    assert correct(np.array([1, 3]), np.array([3.0, 2.0]), truth, k=2)
    assert correct(np.array([1, 3, 2]), np.array([3.0, 2.0, 1.0]), truth, k=10)
    assert not correct(np.array([1, 2]), np.array([3.0, 1.0]), truth, k=2)  # missed document 3
    assert not correct(np.array([1, 0]), np.array([3.0, 2.0]), truth, k=2)  # blocked document
    assert not correct(np.array([1]), np.array([3.0]), truth, k=2)  # too short
    assert not correct(np.array([1, 1]), np.array([3.0, 2.0]), truth, k=2)  # repeated


def test_correct_with_more_documents_than_k() -> None:
    truth = np.random.default_rng(0).random(5000)
    best = np.argsort(-truth)[:10]
    assert correct(best, truth[best], truth, k=10)
    second = np.argsort(-truth)[1:11]
    assert not correct(second, truth[second], truth, k=10)


def test_pick_queries() -> None:
    queries = [f"q{i}" for i in range(50)]
    assert pick(queries, 5, seed=None) == queries[:5]
    sample = pick(queries, 5, seed=0)
    assert sample == pick(queries, 5, seed=0) != queries[:5]
    assert len(set(sample)) == 5 and set(sample) <= set(queries)


def test_pick_takes_all_queries_of_a_small_set() -> None:
    assert sorted(pick(["a", "b", "c"], 10, seed=0)) == ["a", "b", "c"]


@pytest.mark.parametrize("seed", [None, 0])
def test_tuning_queries_are_not_in_the_comparison(seed: int | None) -> None:
    queries = [f"q{i % 90}" for i in range(100)]  # some texts occur twice
    tuning = tuning_queries(queries, 20, seed, size=30)
    assert len(tuning) == 30
    assert not set(tuning) & set(pick(queries, 20, seed))


def test_fastest_takes_the_lowest_value_of_each_statistic() -> None:
    a = {"p50_ms": 1.0, "p95_ms": 9.0, "mean_ms": 3.0}
    b = {"p50_ms": 2.0, "p95_ms": 8.0, "mean_ms": 2.5}
    assert fastest([a, b]) == {"p50_ms": 1.0, "p95_ms": 8.0, "mean_ms": 2.5}


@pytest.mark.parametrize("shared", [True, False])
def test_both_bm25s_settings_return_a_correct_top_k(shared: bool) -> None:
    bm25s = pytest.importorskip("bm25s")
    corpus = random_corpus(3, 3000)
    index = BM25Index(list(corpus), corpus.values())
    if shared:
        rival = share_index(index)
    else:
        rival = bm25s.BM25(k1=1.2, b=0.75, method="lucene", backend="numba")
        rival.index([tokenize(t) for t in corpus.values()], show_progress=False)
    settings = rival_settings(rival)
    assert len(settings) == 2
    for name, mask in make_filters(len(index)).items():
        weights = None if mask is None else mask.astype(np.float32)
        for query in random_queries(4, 20):
            truth = index.scores(query).astype(np.float64)
            if mask is not None:
                truth *= mask
            terms = [rival.vocab_dict[w] for w in sorted(set(tokenize(query)))]
            for label, retrieve in settings.items():
                docs, scores = retrieve([terms], weights)
                docs, scores = docs[0][scores[0] > 0], scores[0][scores[0] > 0] * 2.2
                assert correct(docs, scores, truth, k=10), (label, name, query)
