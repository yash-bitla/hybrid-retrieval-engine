import random
import tracemalloc
from collections import Counter

import numpy as np
import pytest

from corpora import random_corpus
from hybrid_retrieval import BM25Index, tokenize
from hybrid_retrieval.postings import build_postings


@pytest.mark.parametrize("chunk", [1, 50, 10**6])
def test_postings_match_a_simple_index(chunk: int) -> None:
    texts = [*random_corpus(1, 300).values(), "", "last last document"]
    expected: dict[str, list[tuple[int, int]]] = {}
    for doc, text in enumerate(texts):
        for term, count in Counter(tokenize(text)).items():
            expected.setdefault(term, []).append((doc, count))

    built = build_postings(iter(texts), chunk=chunk)

    assert list(built.term_ids) == list(expected)  # numbered by first appearance
    assert built.doc_lens.tolist() == [len(tokenize(t)) for t in texts]
    for term, t in built.term_ids.items():
        span = slice(built.offsets[t], built.offsets[t + 1])
        found = zip(built.docs[span].tolist(), built.counts[span].tolist(), strict=True)
        assert list(found) == expected[term]


def test_index_reads_texts_as_a_stream() -> None:
    corpus = random_corpus(2, 200)
    streamed = BM25Index(list(corpus), (text for text in corpus.values()))
    assert streamed.search("the w1 w2") == BM25Index(
        list(corpus), list(corpus.values())
    ).search("the w1 w2")


def test_stream_with_wrong_length_raises() -> None:
    with pytest.raises(ValueError, match="same length"):
        BM25Index(["a", "b"], iter(["one text"]))


def test_build_memory_is_small() -> None:
    """Python lists for each term need about 55 bytes per posting. Arrays need under 25."""
    rng = random.Random(0)
    vocab = [f"w{i}" for i in range(2000)]
    n = 4000
    ids = [str(i) for i in range(n)]
    BM25Index(["a"], ["compile first"])
    tracemalloc.start()
    index = BM25Index(ids, (" ".join(rng.sample(vocab, 100)) for _ in range(n)))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert int(np.sum(np.diff(index._offsets))) == n * 100
    assert peak / (n * 100) < 25
