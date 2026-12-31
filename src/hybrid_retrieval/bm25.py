from collections import Counter
from collections.abc import Sequence
from typing import Literal, get_args

import numpy as np
import numpy.typing as npt

from hybrid_retrieval.maxscore import daat_topk
from hybrid_retrieval.tokenizer import tokenize
from hybrid_retrieval.window_search import allowed_topk, build_blocks, window_topk

Method = Literal["exhaustive", "daat", "maxscore", "window_scan", "allowed_scan", "window"]
Mask = npt.NDArray[np.bool_]

_METHODS = frozenset(get_args(Method))
_NO_FILTER: Mask = np.zeros(0, dtype=np.bool_)


class BM25Index:
    """Inverted index with BM25 scoring (Lucene idf variant, never negative).

    score(q, d) = sum over query terms t of
        idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avg_len))
    idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5))

    Everything in that formula is known at build time, so the index stores one finished
    score contribution (an "impact") per posting. A query only adds impacts together.

    Postings are stored as three flat arrays. Term t owns the slice
    offsets[t]:offsets[t + 1] of `doc_ids` (sorted ascending) and of `impacts`.
    `max_impact[t]` is the largest impact in that slice: the most that term t can add
    to any document's score. MaxScore pruning uses it to skip documents.
    """

    # Documents per window in the "window_scan" search.
    WINDOW = 8192
    # "window" uses "allowed_scan" when allowed documents x terms < PATH_RATIO x postings.
    PATH_RATIO = 0.15

    def __init__(
        self,
        doc_ids: Sequence[str],
        texts: Sequence[str],
        k1: float = 1.2,
        b: float = 0.75,
    ) -> None:
        if len(doc_ids) != len(texts):
            raise ValueError("doc_ids and texts must have the same length")
        self.doc_ids = list(doc_ids)
        self.k1 = k1
        self.b = b

        n = len(texts)
        doc_lens = np.zeros(n, dtype=np.float32)
        raw: dict[str, tuple[list[int], list[int]]] = {}
        for i, text in enumerate(texts):
            counts = Counter(tokenize(text))
            doc_lens[i] = sum(counts.values())
            for term, tf in counts.items():
                docs, tfs = raw.setdefault(term, ([], []))
                docs.append(i)
                tfs.append(tf)

        self._term_ids = {term: t for t, term in enumerate(raw)}
        dfs = np.asarray([len(docs) for docs, _ in raw.values()], dtype=np.int64)
        self._offsets = np.concatenate(([0], np.cumsum(dfs))).astype(np.int64)
        self._postings = np.fromiter(
            (d for docs, _ in raw.values() for d in docs), dtype=np.int32, count=int(dfs.sum())
        )
        term_freqs = np.fromiter(
            (f for _, freqs in raw.values() for f in freqs), dtype=np.float32, count=int(dfs.sum())
        )

        avg_len = float(doc_lens.mean()) if n else 0.0
        norm = k1 * (1.0 - b + b * doc_lens / avg_len) if avg_len else doc_lens
        idf = np.log(1.0 + (n - dfs + 0.5) / (dfs + 0.5))
        self._impacts: npt.NDArray[np.float32] = (
            np.repeat(idf, dfs) * term_freqs * (k1 + 1.0) / (term_freqs + norm[self._postings])
        ).astype(np.float32)
        self._max_impact: npt.NDArray[np.float32] = (
            np.maximum.reduceat(self._impacts, self._offsets[:-1])
            if len(dfs)
            else np.zeros(0, dtype=np.float32)
        )
        self._block_offsets, self._block_last, self._block_max = build_blocks(
            self._offsets, self._postings, self._impacts
        )
        # Postings read by the last compiled search, for measuring pruning.
        self.last_postings_scored = 0

    def __len__(self) -> int:
        return len(self.doc_ids)

    @property
    def num_terms(self) -> int:
        return len(self._term_ids)

    def term_ids(self, query: str) -> npt.NDArray[np.int64]:
        """Sorted ids of the distinct query terms that the index contains."""
        ids = sorted({self._term_ids[t] for t in tokenize(query) if t in self._term_ids})
        return np.array(ids, dtype=np.int64)

    def num_postings(self, query: str) -> int:
        """Total posting-list length of the query's terms: the work an exhaustive search does."""
        return self._num_postings(self.term_ids(query))

    def _num_postings(self, terms: npt.NDArray[np.int64]) -> int:
        return int((self._offsets[terms + 1] - self._offsets[terms]).sum())

    def scores(self, query: str) -> npt.NDArray[np.float32]:
        """BM25 score of every document for the query (term-at-a-time)."""
        return self._scores(self.term_ids(query))

    def _scores(self, terms: npt.NDArray[np.int64]) -> npt.NDArray[np.float32]:
        acc = np.zeros(len(self.doc_ids), dtype=np.float32)
        for t in terms:
            start, end = self._offsets[t], self._offsets[t + 1]
            acc[self._postings[start:end]] += self._impacts[start:end]
        return acc

    def search(
        self,
        query: str,
        k: int = 10,
        method: Method = "exhaustive",
        allowed: Mask | None = None,
    ) -> list[tuple[str, float]]:
        """Top-k (doc_id, score) pairs, best first. Documents that match no term are left out.

        "exhaustive" scores every posting with NumPy, one term at a time.
        "daat" scores every posting in compiled code, one document at a time.
        "maxscore" is "daat" plus MaxScore pruning: it returns the same top k but skips
        documents that cannot reach it.
        "window_scan" is MaxScore on windows of documents, with limits per block of postings.
        "allowed_scan" looks up each allowed document, and needs a filter.
        "window" selects one of the last two for each query. It is the fast choice for a
        small k, such as 10. Its cost grows with k, so use "exhaustive" for a k in the thousands.

        `allowed` is an optional filter: one flag per document, in index order. Only
        documents whose flag is True can be returned.
        """
        docs, scores = self.search_terms(self.term_ids(query), k, method, allowed)
        return [(self.doc_ids[d], float(s)) for d, s in zip(docs, scores, strict=True)]

    def search_terms(
        self,
        terms: npt.NDArray[np.int64],
        k: int = 10,
        method: Method = "exhaustive",
        allowed: Mask | None = None,
    ) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float64]]:
        """`search` on arrays: term ids in, document indexes and scores out."""
        terms = np.unique(np.asarray(terms, dtype=np.int64))
        if len(terms) and (terms[0] < 0 or terms[-1] >= self.num_terms):
            raise ValueError(f"term ids must be from 0 to {self.num_terms - 1}")
        if allowed is None:
            mask = _NO_FILTER
        elif allowed.dtype != np.bool_ or allowed.shape != (len(self.doc_ids),):
            raise ValueError("allowed must be a boolean array with one value per document")
        else:
            mask = np.ascontiguousarray(allowed)

        if method not in _METHODS:
            raise ValueError(f"unknown method: {method}")
        if method == "allowed_scan" and allowed is None:
            raise ValueError("allowed_scan needs a filter")

        self.last_postings_scored = 0
        k = min(k, len(self.doc_ids))
        if k < 1 or len(terms) == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64)

        if method == "exhaustive":
            acc = self._scores(terms)
            if len(mask):
                acc *= mask
            k = min(k, int(np.count_nonzero(acc)))
            if k == 0:
                return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64)
            top = np.argpartition(-acc, k - 1)[:k]
            # Sort by score descending, then by doc index so ties are deterministic.
            top = top[np.lexsort((top, -acc[top]))]
            return top.astype(np.int32), acc[top].astype(np.float64)

        if method == "window":
            work = np.count_nonzero(mask) * len(terms)
            few = len(mask) > 0 and work < self.PATH_RATIO * self._num_postings(terms)
            method = "allowed_scan" if few else "window_scan"
        if method == "allowed_scan":
            docs, scores, self.last_postings_scored = allowed_topk(
                self._offsets, self._postings, self._impacts, self._max_impact,
                terms, k, np.flatnonzero(mask),
            )
            return docs, scores
        if method == "window_scan":
            docs, scores, self.last_postings_scored = window_topk(
                self._offsets, self._postings, self._impacts,
                self._block_offsets, self._block_last, self._block_max,
                terms, k, mask, len(self.doc_ids), self.WINDOW,
            )
            return docs, scores

        docs, scores, self.last_postings_scored = daat_topk(
            self._offsets, self._postings, self._impacts, self._max_impact,
            terms, k, method == "maxscore", mask,
        )
        return docs, scores
