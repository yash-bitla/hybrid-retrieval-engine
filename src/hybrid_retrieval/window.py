"""MaxScore over windows of documents, with one score limit per block of postings."""

import numpy as np
import numpy.typing as npt
from numba import njit

BLOCK_SIZE = 128


@njit(cache=True)  # type: ignore[untyped-decorator]
def build_blocks(
    offsets: npt.NDArray[np.int64],
    postings: npt.NDArray[np.int32],
    impacts: npt.NDArray[np.float32],
    size: int = BLOCK_SIZE,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int32], npt.NDArray[np.float32]]:
    """Divide each posting list into blocks of `size` postings.

    Term t owns blocks block_offsets[t]:block_offsets[t + 1]. For each block, returns its
    last document index and its largest impact: the most that the term can add to any
    document in that block.
    """
    num_terms = len(offsets) - 1
    block_offsets = np.zeros(num_terms + 1, dtype=np.int64)
    for t in range(num_terms):
        length = offsets[t + 1] - offsets[t]
        block_offsets[t + 1] = block_offsets[t] + (length + size - 1) // size
    block_last = np.empty(block_offsets[-1], dtype=np.int32)
    block_max = np.empty(block_offsets[-1], dtype=np.float32)
    for t in range(num_terms):
        for b in range(block_offsets[t], block_offsets[t + 1]):
            start = offsets[t] + (b - block_offsets[t]) * size
            end = min(start + size, offsets[t + 1])
            block_last[b] = postings[end - 1]
            block_max[b] = impacts[start:end].max()
    return block_offsets, block_last, block_max


@njit(cache=True)  # type: ignore[untyped-decorator]
def _seek(postings: npt.NDArray[np.int32], start: int, end: int, doc: int) -> int:
    """First position in start:end whose document is >= doc, or end. Fast when it is near start."""
    step = 1
    hi = start
    while hi < end and postings[hi] < doc:
        start = hi + 1
        hi += step
        step *= 2
    hi = min(hi, end)
    while start < hi:
        mid = (start + hi) // 2
        if postings[mid] < doc:
            start = mid + 1
        else:
            hi = mid
    return start


@njit(cache=True)  # type: ignore[untyped-decorator]
def _worst(top_scores: npt.NDArray[np.float64], top_docs: npt.NDArray[np.int32]) -> int:
    """Position of the lowest score. Among equal scores, the one with the largest document."""
    worst = 0
    for j in range(1, len(top_scores)):
        if top_scores[j] < top_scores[worst] or (
            top_scores[j] == top_scores[worst] and top_docs[j] > top_docs[worst]
        ):
            worst = j
    return worst


@njit(cache=True)  # type: ignore[untyped-decorator]
def _best_first(
    top_docs: npt.NDArray[np.int32], top_scores: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float64]]:
    """Sort by score descending, then by document ascending."""
    idx = np.argsort(top_docs)
    idx = idx[np.argsort(-top_scores[idx], kind="mergesort")]
    return top_docs[idx], top_scores[idx]


@njit(cache=True)  # type: ignore[untyped-decorator]
def window_topk(
    offsets: npt.NDArray[np.int64],
    postings: npt.NDArray[np.int32],
    impacts: npt.NDArray[np.float32],
    block_offsets: npt.NDArray[np.int64],
    block_last: npt.NDArray[np.int32],
    block_max: npt.NDArray[np.float32],
    terms: npt.NDArray[np.int64],
    k: int,
    allowed: npt.NDArray[np.bool_],
    num_docs: int,
    window: int,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float64], int]:
    """Exact top-k, one window of documents at a time.

    Returns (doc indexes, scores, postings scored), best first.

    Let theta be the k-th best score so far. In each window, every term has an upper
    bound: the largest impact of its blocks that overlap the window. If all bounds
    together cannot beat theta, the window is skipped. If not, MaxScore splits the terms
    of this window: the ones with the smallest bounds, whose sum cannot beat theta, are
    non-essential. The others are added into a small array of scores, one term at a time.
    Only documents in that array that can still beat theta are looked up in the
    non-essential lists.

    Windows and the documents in them are visited in ascending order, so a later
    document with a score equal to theta loses the tie, as in an exhaustive search.
    `allowed` holds one flag per document. An empty array means no filter.
    """
    m = len(terms)
    cur = offsets[terms].copy()
    end = offsets[terms + 1]
    block = block_offsets[terms].copy()
    block_end = block_offsets[terms + 1]

    bound = np.zeros(m, dtype=np.float64)
    prefix = np.zeros(m, dtype=np.float64)
    order = np.arange(m)
    acc = np.zeros(window, dtype=np.float64)

    top_scores = np.full(k, -np.inf)
    top_docs = np.full(k, -1, dtype=np.int32)
    size = 0
    worst = 0
    theta = -np.inf
    scored = 0

    for lo in range(0, num_docs, window):
        hi = min(lo + window, num_docs)
        if len(allowed) > 0 and not allowed[lo:hi].any():
            continue

        total = 0.0
        for i in range(m):
            while block[i] < block_end[i] and block_last[block[i]] < lo:
                block[i] += 1
            best = 0.0
            b = block[i]
            while b < block_end[i]:
                best = max(best, block_max[b])
                if block_last[b] >= hi - 1:
                    break
                b += 1
            bound[i] = best
            total += best
        if total <= theta or total == 0.0:
            continue

        # Insertion sort by bound. The order changes little from one window to the next.
        for a in range(1, m):
            term = order[a]
            j = a - 1
            while j >= 0 and bound[order[j]] > bound[term]:
                order[j + 1] = order[j]
                j -= 1
            order[j + 1] = term
        running = 0.0
        first = 0
        for a in range(m):
            running += bound[order[a]]
            prefix[a] = running
            if running <= theta:
                first = a + 1

        for a in range(first, m):
            i = order[a]
            pos = _seek(postings, cur[i], end[i], lo)
            start = pos
            stop = end[i]
            while pos < stop and postings[pos] < hi:
                acc[postings[pos] - lo] += impacts[pos]
                pos += 1
            cur[i] = pos
            scored += pos - start

        rest = prefix[first - 1] if first > 0 else 0.0
        for slot in range(hi - lo):
            score = acc[slot]
            if score == 0.0:
                continue
            acc[slot] = 0.0
            if score + rest <= theta:
                continue
            doc = lo + slot
            if len(allowed) > 0 and not allowed[doc]:
                continue
            alive = True
            for a in range(first - 1, -1, -1):
                if score + prefix[a] <= theta:
                    alive = False
                    break
                i = order[a]
                cur[i] = _seek(postings, cur[i], end[i], doc)
                if cur[i] < end[i] and postings[cur[i]] == doc:
                    score += impacts[cur[i]]
                    scored += 1
            if not alive or score <= theta:
                continue
            if size < k:
                top_scores[size], top_docs[size] = score, doc
                size += 1
            else:
                top_scores[worst], top_docs[worst] = score, doc
            if size == k:
                worst = _worst(top_scores, top_docs)
                theta = top_scores[worst]

    docs, scores = _best_first(top_docs[:size], top_scores[:size])
    return docs, scores, scored


@njit(cache=True)  # type: ignore[untyped-decorator]
def allowed_topk(
    offsets: npt.NDArray[np.int64],
    postings: npt.NDArray[np.int32],
    impacts: npt.NDArray[np.float32],
    max_impact: npt.NDArray[np.float32],
    terms: npt.NDArray[np.int64],
    k: int,
    allowed_docs: npt.NDArray[np.int64],
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float64], int]:
    """Exact top-k by looking up each allowed document. Good when few documents are allowed.

    `allowed_docs` holds the allowed document indexes, ascending. Terms are looked up from
    the largest possible impact to the smallest. A document is dropped as soon as the
    terms that are left cannot lift it above the k-th best score.
    """
    terms = terms[np.argsort(max_impact[terms])]
    m = len(terms)
    prefix = np.cumsum(max_impact[terms].astype(np.float64))
    cur = offsets[terms].copy()
    end = offsets[terms + 1]

    top_scores = np.full(k, -np.inf)
    top_docs = np.full(k, -1, dtype=np.int32)
    size = 0
    worst = 0
    theta = 0.0  # a document that matches no term is not a result
    scored = 0

    for doc in allowed_docs:
        score = 0.0
        alive = True
        for i in range(m - 1, -1, -1):
            if score + prefix[i] <= theta:
                alive = False
                break
            cur[i] = _seek(postings, cur[i], end[i], doc)
            if cur[i] < end[i] and postings[cur[i]] == doc:
                score += impacts[cur[i]]
                scored += 1
        if not alive or score <= theta:
            continue
        if size < k:
            top_scores[size], top_docs[size] = score, doc
            size += 1
        else:
            top_scores[worst], top_docs[worst] = score, doc
        if size == k:
            worst = _worst(top_scores, top_docs)
            theta = top_scores[worst]

    docs, scores = _best_first(top_docs[:size], top_scores[:size])
    return docs, scores, scored
