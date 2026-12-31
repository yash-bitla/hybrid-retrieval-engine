"""Build posting lists from a stream of texts, with a small peak memory."""

from array import array
from collections import Counter, deque
from collections.abc import Iterable
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from numba import njit

from hybrid_retrieval.tokenizer import tokenize

CHUNK = 1 << 22  # postings in one chunk

Int32s = npt.NDArray[np.int32]


class Postings(NamedTuple):
    """Term t owns the slice offsets[t]:offsets[t + 1] of `docs` (ascending) and `counts`."""

    term_ids: dict[str, int]  # numbered by first appearance
    offsets: npt.NDArray[np.int64]
    docs: Int32s
    counts: npt.NDArray[np.float32]  # how often the term is in the document
    doc_lens: npt.NDArray[np.float32]


def build_postings(texts: Iterable[str], chunk: int = CHUNK) -> Postings:
    """Read the texts once, then sort the postings by term with a counting sort.

    The first pass appends plain integers to chunks, in document order. The second pass
    moves each chunk into its final place and frees it. A posting takes 8 bytes in a chunk
    and 8 bytes in the result, and no Python object.
    """
    term_ids: dict[str, int] = {}
    doc_lens = array("i")
    chunks: deque[tuple[Int32s, Int32s, Int32s]] = deque()
    terms, counts, sizes = array("i"), array("i"), array("i")

    def close_chunk() -> None:
        nonlocal terms, counts, sizes
        chunks.append((_int32s(terms), _int32s(counts), _int32s(sizes)))
        terms, counts, sizes = array("i"), array("i"), array("i")

    for text in texts:
        found = Counter(tokenize(text))
        terms.extend([term_ids.setdefault(term, len(term_ids)) for term in found])
        counts.extend(found.values())
        sizes.append(len(found))
        doc_lens.append(found.total())
        if len(terms) >= chunk:
            close_chunk()
    close_chunk()

    dfs = np.zeros(len(term_ids), dtype=np.int64)
    for chunk_terms, _, _ in chunks:
        part = np.bincount(chunk_terms)
        dfs[: len(part)] += part
    offsets = np.concatenate(([0], np.cumsum(dfs))).astype(np.int64)

    out_docs = np.empty(offsets[-1], dtype=np.int32)
    out_counts = np.empty(offsets[-1], dtype=np.float32)
    heads = offsets[:-1].copy()
    first_doc = 0
    while chunks:
        part_terms, part_counts, part_sizes = chunks.popleft()
        _place(part_terms, part_counts, part_sizes, first_doc, heads, out_docs, out_counts)
        first_doc += len(part_sizes)
    return Postings(term_ids, offsets, out_docs, out_counts, _int32s(doc_lens).astype(np.float32))


def _int32s(values: "array[int]") -> Int32s:
    return np.frombuffer(values, dtype=np.int32) if values else np.empty(0, dtype=np.int32)


@njit(cache=True)  # type: ignore[untyped-decorator]
def _place(
    terms: Int32s,
    counts: Int32s,
    sizes: Int32s,
    first_doc: int,
    heads: npt.NDArray[np.int64],
    out_docs: Int32s,
    out_counts: npt.NDArray[np.float32],
) -> None:
    """Move one chunk into place. `heads` holds the next free position of each term."""
    pos = 0
    for j in range(len(sizes)):
        for _ in range(sizes[j]):
            head = heads[terms[pos]]
            out_docs[head] = first_doc + j
            out_counts[head] = counts[pos]
            heads[terms[pos]] = head + 1
            pos += 1


@njit(cache=True)  # type: ignore[untyped-decorator]
def counts_to_impacts(
    offsets: npt.NDArray[np.int64],
    docs: Int32s,
    values: npt.NDArray[np.float32],
    idf: npt.NDArray[np.float64],
    norm: npt.NDArray[np.float32],
    k1: float,
) -> None:
    """Replace each count in `values` by its finished BM25 score contribution."""
    for t in range(len(offsets) - 1):
        for pos in range(offsets[t], offsets[t + 1]):
            tf = values[pos]
            values[pos] = idf[t] * tf * (k1 + 1.0) / np.float64(tf + norm[docs[pos]])
