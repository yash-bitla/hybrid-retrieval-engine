"""Shared random collections and the reference check for top-k searches."""

import random

import numpy as np
import pytest

from hybrid_retrieval import BM25Index
from hybrid_retrieval.bm25 import Mask, Method


def random_corpus(seed: int, num_docs: int) -> dict[str, str]:
    rng = random.Random(seed)
    # "the" is in almost every document, like a stopword. The other words are rare.
    vocab = [f"w{i}" for i in range(300)]
    return {
        f"d{i}": " ".join(["the"] * rng.randint(0, 3) + rng.choices(vocab, k=rng.randint(1, 30)))
        for i in range(num_docs)
    }


def random_queries(seed: int, n: int) -> list[str]:
    rng = random.Random(seed)
    vocab = [f"w{i}" for i in range(300)]
    return [" ".join(["the"] + rng.choices(vocab, k=rng.randint(1, 6))) for _ in range(n)]


def assert_same_top_k(
    index: BM25Index, query: str, k: int, method: Method, allowed: Mask | None = None
) -> None:
    """The result must be a correct top k of the allowed documents, by brute-force scores.

    Document lists can differ from another method's only where scores are equal to
    within float rounding, so this checks scores, and each document against its score.
    """
    truth = index.scores(query).astype(np.float64)
    if allowed is not None:
        truth[~allowed] = 0.0
    expected = np.sort(truth[truth > 0])[::-1][:k]
    docs, scores = index.search_terms(index.term_ids(query), k=k, method=method, allowed=allowed)
    assert len(set(docs.tolist())) == len(docs) == len(expected)
    assert scores.tolist() == pytest.approx(expected.tolist(), rel=1e-5)
    # A blocked document has truth 0, so this also proves that every result is allowed.
    assert truth[docs].tolist() == pytest.approx(scores.tolist(), rel=1e-5)
