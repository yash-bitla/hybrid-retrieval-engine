"""MaxScore over windows of documents, with one score limit per block of postings."""

import numpy as np
import numpy.typing as npt
from numba import njit

BLOCK_SIZE = 128
# Posting lists up to this length are read in full to get exact limits per window.
SHORT_LIST = 2048
# One lookup costs about as much as adding this many postings.
LOOKUP_COST = 4
# The same, when the lookups replace the essential lists of a window.
ESSENTIAL_LOOKUP_COST = 8
# Adding one posting costs about as much as clearing this many scores.
CLEARED_PER_POSTING = 16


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
def _window_limits(
    offsets: npt.NDArray[np.int64],
    postings: npt.NDArray[np.int32],
    impacts: npt.NDArray[np.float32],
    block_offsets: npt.NDArray[np.int64],
    block_last: npt.NDArray[np.int32],
    block_max: npt.NDArray[np.float32],
    terms: npt.NDArray[np.int64],
    num_windows: int,
    window: int,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """For each window and term: the largest possible impact, and where the postings are.

    Returns (limits, start, stop). The postings of term i in window w are all inside
    start[w, i]:stop[w, i], which can also hold postings of the windows next to it.
    Short lists are read directly, which gives exact limits. Long lists use their blocks.
    """
    m = len(terms)
    limits = np.zeros((num_windows, m), dtype=np.float64)
    start = np.zeros((num_windows, m), dtype=np.int64)
    stop = np.zeros((num_windows, m), dtype=np.int64)
    for i in range(m):
        t = terms[i]
        lo, hi = offsets[t], offsets[t + 1]
        if hi - lo <= SHORT_LIST:
            for pos in range(lo, hi):
                w = postings[pos] // window
                if limits[w, i] == 0.0:
                    start[w, i] = pos
                stop[w, i] = pos + 1
                limits[w, i] = max(limits[w, i], impacts[pos])
            continue
        first_doc = 0
        for b in range(block_offsets[t], block_offsets[t + 1]):
            pos = lo + (b - block_offsets[t]) * BLOCK_SIZE
            last_doc = block_last[b]
            for w in range(first_doc // window, last_doc // window + 1):
                if limits[w, i] == 0.0:
                    start[w, i] = pos
                stop[w, i] = min(pos + BLOCK_SIZE, hi)
                limits[w, i] = max(limits[w, i], block_max[b])
            first_doc = last_doc + 1
    return limits, start, stop


@njit(cache=True)  # type: ignore[untyped-decorator]
def _copy_flags(source: npt.NDArray[np.bool_], out: npt.NDArray[np.bool_]) -> int:
    """Copy the flags to the start of `out`, clear the rest, and return how many are set.

    Both arrays are read as bytes, because Numba has no SIMD code for boolean arrays.
    """
    a, b = source.view(np.uint8), out.view(np.uint8)
    for i in range(len(a)):
        b[i] = a[i]
    b[len(a) :] = 0
    total = 0
    for flag in b:
        total += flag
    return total


@njit(cache=True)  # type: ignore[untyped-decorator]
def _set_slots(flags: npt.NDArray[np.bool_], out: npt.NDArray[np.int64]) -> int:
    """Write the positions of the set flags to `out`, ascending, and return how many.

    Looks at eight flags at a time, because most groups are empty when few flags are set.
    `len(flags)` must be a multiple of 8, and `out` needs one more place than set flags.
    """
    n = 0
    for i, word in enumerate(flags.view(np.uint64)):
        if word != 0:
            for slot in range(8 * i, 8 * i + 8):
                out[n] = slot
                n += flags[slot]
    return n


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
    """Exact top-k, one window of documents at a time, the most promising window first.

    Returns (doc indexes, scores, postings read), best first.

    Let theta be the k-th best score so far. In each window, every term has a limit: the
    most that it can add to a document there. Windows are visited from the largest sum of
    limits to the smallest, so theta rises fast, and the search ends at the first window
    whose sum is below theta.

    In a window, MaxScore splits the terms. The ones with the smallest limits, whose sum
    is below theta, are non-essential: a document that has only those cannot be a result.
    The essential terms are added into a small array of scores, which gives the
    candidates. Then each non-essential term is added, from the largest limit to the
    smallest, and candidates that can no longer reach theta are dropped after each one.

    With a filter, a window with no allowed document is skipped. In a window with few of
    them, all allowed documents are the candidates, and no term is essential. Each term is
    then looked up, which skips most of its postings.

    Windows are not in document order, so ties are decided by the document index. A
    document is dropped only when it is strictly below theta. The order of addition can
    differ between windows. A float64 has 29 more bits than the float32 impacts, so
    these sums normally do not round, and equal documents get equal scores.

    `allowed` holds one flag per document. An empty array means no filter.
    """
    m = len(terms)
    num_windows = (num_docs + window - 1) // window
    limits, start, stop = _window_limits(
        offsets, postings, impacts, block_offsets, block_last, block_max,
        terms, num_windows, window,
    )
    totals = limits.sum(axis=1)

    prefix = np.zeros(m, dtype=np.float64)
    order = np.arange(m)
    acc = np.zeros(window, dtype=np.float64)
    touched = np.empty(window + 1, dtype=np.int64)
    cand = np.empty(window + 1, dtype=np.int64)
    flags = np.zeros((window + 7) // 8 * 8, dtype=np.bool_)  # `allowed` in one window

    top_scores = np.full(k, -np.inf)
    top_docs = np.full(k, -1, dtype=np.int32)
    size = 0
    worst = 0
    theta = 0.0
    scored = 0

    for w in np.argsort(-totals):
        if totals[w] < theta or totals[w] == 0.0:
            break
        lo = w * window
        hi = min(lo + window, num_docs)
        num_allowed = _copy_flags(allowed[lo:hi], flags) if len(allowed) > 0 else hi - lo
        if num_allowed == 0:
            continue

        # Insertion sort of the terms by their limit in this window.
        limit = limits[w]
        for a in range(1, m):
            term = int(order[a])
            j = a - 1
            while j >= 0 and limit[order[j]] > limit[term]:
                order[j + 1] = order[j]
                j -= 1
            order[j + 1] = term
        running = 0.0
        first = 0
        for a in range(m):
            running += limit[order[a]]
            prefix[a] = running
            if running < theta:
                first = a + 1

        num_touched = 0
        if len(allowed) > 0:
            lookups, length = 0, 0
            for a in range(first, m):
                i = order[a]
                lookups += num_allowed * (limit[i] > 0.0)
                length += stop[w, i] - start[w, i]
            if lookups * ESSENTIAL_LOOKUP_COST < length:
                # Few allowed documents: they are the candidates, and no term is essential.
                first = m
                num_touched = _set_slots(flags, touched)

        # Essential terms. `touched` collects each slot when its score leaves 0.
        for a in range(first, m):
            i = order[a]
            if limit[i] == 0.0:
                continue
            pos = _seek(postings, start[w, i], stop[w, i], lo)
            begin, last = pos, stop[w, i]
            while pos < last and postings[pos] < hi:
                slot = postings[pos] - lo
                touched[num_touched] = slot
                num_touched += acc[slot] == 0.0
                acc[slot] += impacts[pos]
                pos += 1
            scored += pos - begin

        rest = prefix[first - 1] if first > 0 else 0.0
        n = 0
        if len(allowed) > 0:
            for j in range(num_touched):
                slot = touched[j]
                cand[n] = slot
                n += (acc[slot] + rest >= theta) & flags[slot]
        else:
            for j in range(num_touched):
                slot = touched[j]
                cand[n] = slot
                n += acc[slot] + rest >= theta

        dirty = False  # does `acc` have scores in slots that are not in `touched`?
        for a in range(first - 1, -1, -1):
            if n == 0:
                break
            i = order[a]
            if limit[i] == 0.0:
                break
            pos, last = start[w, i], stop[w, i]
            clearing = 0 if dirty else window // CLEARED_PER_POSTING
            if n * LOOKUP_COST > last - pos + clearing:
                # Many candidates: adding the whole list is cheaper than the lookups.
                pos = _seek(postings, pos, last, lo)
                begin = pos
                while pos < last and postings[pos] < hi:
                    acc[postings[pos] - lo] += impacts[pos]
                    pos += 1
                scored += pos - begin
                dirty = True
            else:
                previous = -1
                for j in range(n):
                    slot = cand[j]
                    if slot < previous:  # candidates are ascending within each term only
                        pos = start[w, i]
                    previous = slot
                    pos = _seek(postings, pos, last, lo + slot)
                    if pos < last and postings[pos] == lo + slot:
                        acc[slot] += impacts[pos]
                        scored += 1
            rest = prefix[a - 1] if a > 0 else 0.0
            kept = 0
            for j in range(n):
                slot = cand[j]
                cand[kept] = slot
                kept += acc[slot] + rest >= theta
            n = kept

        for j in range(n):
            score = acc[cand[j]]
            doc = lo + cand[j]
            if score == 0.0:  # an allowed document that matches no term
                continue
            if size < k:
                top_scores[size], top_docs[size] = score, doc
                size += 1
            elif score > theta or (score == theta and doc < top_docs[worst]):
                top_scores[worst], top_docs[worst] = score, doc
            else:
                continue
            if size == k:
                worst = _worst(top_scores, top_docs)
                theta = top_scores[worst]

        if dirty:
            acc[:] = 0.0
        else:
            for j in range(num_touched):
                acc[touched[j]] = 0.0

    docs, scores = _best_first(top_docs[:size], top_scores[:size])
    return docs, scores, scored
