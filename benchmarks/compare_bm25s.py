"""Compare this repo's BM25 search with bm25s, on one thread, with and without filters.

    python -m benchmarks.compare_bm25s --dataset quora --methods maxscore

`--tune` prints the times that WINDOW and PATH_RATIO in BM25Index are chosen from. It
uses queries that the comparison does not use, and it does not run bm25s.

`--shared-index` is for a collection that is too large to index twice. It reads the texts
as a stream, and bm25s searches the postings and scores that this repo's index holds:

    python -m benchmarks.compare_bm25s --dataset msmarco --split dev --query-seed 0 \\
        --shared-index --methods window_scan allowed_scan window

bm25s runs in two settings, and the speedups are against the faster one for each filter.

The conditions and the pass rule were fixed before the first run, in
docs/design/stage-1-bm25.md. That file also lists each later change, with its reason.
"""

import os

os.environ["NUMBA_NUM_THREADS"] = "1"

import argparse
import json
import platform
import random
import resource
import time
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path
from typing import Any, get_args

import numpy as np
import numpy.typing as npt

from benchmarks.run import ROOT
from hybrid_retrieval import BM25Index, tokenize
from hybrid_retrieval.beir import download, load_queries, stream_corpus
from hybrid_retrieval.bm25 import Mask, Method

K = 10
K1 = 1.2
B = 0.75
MAX_QUERIES = 1000
REPETITIONS = 5
VERDICT_FILTERS = ["none", "random 10%", "random 1%"]
MIN_SPEEDUP = 2.0

Result = tuple[npt.NDArray[Any], npt.NDArray[Any]]  # document indexes, scores
Search = Callable[[int, str], Result]  # (query number, filter name)
Weights = npt.NDArray[np.float32]
Retrieve = Callable[[list[list[int]], Weights | None], Result]  # one row per query


def make_filters(n: int, seed: int = 0) -> dict[str, Mask | None]:
    """One flag per document. The block is a continuous range, like one customer's files."""
    rng = np.random.default_rng(seed)
    block = np.zeros(n, dtype=np.bool_)
    block[n // 2 : n // 2 + n // 100] = True
    return {
        "none": None,
        "random 10%": rng.random(n) < 0.1,
        "random 1%": rng.random(n) < 0.01,
        "block 1%": block,
    }


def pick(queries: list[str], n: int, seed: int | None) -> list[str]:
    """The first n queries, or a random sample of n if there is a seed."""
    return (
        queries[:n] if seed is None else random.Random(seed).sample(queries, min(n, len(queries)))
    )


def tuning_queries(queries: list[str], n: int, seed: int | None, size: int = 500) -> list[str]:
    """The first `size` queries whose text is not in `pick(queries, n, seed)`."""
    used = set(pick(queries, n, seed))
    return [q for q in queries if q not in used][:size]


def rival_settings(rival: Any) -> dict[str, Retrieve]:
    """Two ways to search the same bm25s index with compiled code.

    "bm25s" is `backend="numba"`, which puts the filtered scores in a new array. The other
    one is the default backend with `activate_numba_scorer()` and the compiled top-k. It
    filters in place, which is faster on a large collection.
    """
    import bm25s

    in_place = bm25s.BM25(k1=rival.k1, b=rival.b, method=rival.method, backend="numpy")
    in_place.activate_numba_scorer()
    for name in ["scores", "nonoccurrence_array", "vocab_dict", "unique_token_ids_set"]:
        setattr(in_place, name, getattr(rival, name))

    def setting(searcher: Any) -> Retrieve:
        def retrieve(terms: list[list[int]], weights: Weights | None) -> Result:
            docs, scores = searcher.retrieve(
                terms, k=K, show_progress=False, weight_mask=weights, backend_selection="numba"
            )
            return docs, scores

        return retrieve

    return {"bm25s": setting(rival), "bm25s, in-place filter": setting(in_place)}


def fastest(times: list[dict[str, float]]) -> dict[str, float]:
    """The lowest value of each statistic."""
    return {name: min(t[name] for t in times) for name in times[0]}


def share_index(index: BM25Index) -> Any:
    """A bm25s searcher on the postings and scores of `index`, without its own build.

    Both engines store the same data: for each term, the ascending document numbers and a
    finished float32 score. Only the constant factor k1 + 1 differs, which bm25s leaves out.
    """
    import bm25s

    rival = bm25s.BM25(k1=index.k1, b=index.b, method="lucene", backend="numba")
    rival.scores = {
        "data": index._impacts / np.float32(index.k1 + 1),
        "indices": index._postings,
        "indptr": index._offsets,
        "num_docs": len(index),
    }
    rival.nonoccurrence_array = None
    rival.vocab_dict = dict(index._term_ids)
    rival.unique_token_ids_set = set(rival.vocab_dict.values())
    return rival


def verdict(ours: dict[str, float], theirs: dict[str, float], all_correct: bool) -> bool:
    return (
        all_correct
        and theirs["p50_ms"] / ours["p50_ms"] >= MIN_SPEEDUP
        and ours["p95_ms"] <= theirs["p95_ms"]
    )


def correct(
    docs: npt.NDArray[Any], scores: npt.NDArray[Any], truth: npt.NDArray[Any], k: int
) -> bool:
    """Is this a correct top k? `truth` has every document's score, and 0 if it is blocked."""
    expected = truth[truth > 0]
    if len(expected) > k:
        expected = np.partition(expected, len(expected) - k)[-k:]
    expected = np.sort(expected)[::-1]
    return (
        len(docs) == len(expected)
        and len(np.unique(docs)) == len(docs)
        and np.allclose(scores, expected, rtol=1e-5, atol=0)
        and np.allclose(truth[docs], scores, rtol=1e-5, atol=0)
    )


def one_pass(search: Search, num_queries: int, name: str) -> npt.NDArray[np.float64]:
    out = np.empty(num_queries)
    for i in range(num_queries):
        start = time.perf_counter()
        search(i, name)
        out[i] = (time.perf_counter() - start) * 1000.0
    return out


def summarize(passes: list[npt.NDArray[np.float64]]) -> dict[str, float]:
    """Median over the repetitions of each statistic, with its lowest and highest value."""
    out = {}
    stats = {
        "p50_ms": [float(np.percentile(p, 50)) for p in passes],
        "p95_ms": [float(np.percentile(p, 95)) for p in passes],
        "mean_ms": [float(p.mean()) for p in passes],
    }
    for name, values in stats.items():
        out[name] = float(np.median(values))
        out[f"{name}_min"], out[f"{name}_max"] = min(values), max(values)
    return out


def tune(index: BM25Index, queries: list[str]) -> None:
    terms = [index.term_ids(q) for q in queries]
    postings = np.array([index.num_postings(q) for q in queries])
    lengths = np.array([len(t) for t in terms])

    def fastest(method: Method, mask: Mask | None) -> npt.NDArray[np.float64]:
        def search(i: int, _: str) -> Result:
            return index.search_terms(terms[i], K, method, mask)

        one_pass(search, len(terms), "")
        passes = [one_pass(search, len(terms), "") for _ in range(3)]
        return np.asarray(np.min(passes, axis=0))

    def show(label: str, ms: npt.NDArray[np.float64]) -> None:
        p50, p95 = np.percentile(ms, [50, 95])
        print(f"{label}: P50 {p50:.3f} P95 {p95:.3f} mean {ms.mean():.3f}", flush=True)

    masks = {s: np.random.default_rng(1).random(len(index)) < s for s in [0.1, 0.03, 0.01, 0.003]}
    default = index.WINDOW
    for window in [1024, 2048, 4096, 8192, 16384]:
        index.WINDOW = window
        show(f"window {window}, no filter", fastest("window_scan", None))
        show(f"window {window}, random 10%", fastest("window_scan", masks[0.1]))
    index.WINDOW = default

    ratios, window_ms, allowed_ms = [], [], []
    for share, mask in masks.items():
        window_ms.append(fastest("window_scan", mask))
        allowed_ms.append(fastest("allowed_scan", mask))
        ratios.append(mask.sum() * lengths / postings)
        show(f"window_scan, random {share:.1%}", window_ms[-1])
        show(f"allowed_scan, random {share:.1%}", allowed_ms[-1])
    ratio, by_window, by_allowed = map(np.concatenate, (ratios, window_ms, allowed_ms))
    for limit in [0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, np.inf]:
        show(f"PATH_RATIO {limit}, all filters", np.where(ratio < limit, by_allowed, by_window))


def main() -> None:
    import bm25s

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="quora")
    parser.add_argument("--methods", nargs="+", choices=get_args(Method), default=["maxscore"])
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--split", default="test")
    parser.add_argument("--query-seed", type=int, help="random queries, not the first ones")
    parser.add_argument("--shared-index", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "benchmarks" / "results")
    args = parser.parse_args()

    path = download(args.dataset, args.data_dir)
    all_queries = list(load_queries(path, args.split).values())
    doc_ids = [doc_id for doc_id, _ in stream_corpus(path)]
    n = len(doc_ids)
    stream = (text for _, text in stream_corpus(path))
    texts = stream if args.shared_index else list(stream)

    start = time.perf_counter()
    index = BM25Index(doc_ids, texts, k1=K1, b=B)
    our_build_s = time.perf_counter() - start
    print(f"built in {our_build_s:.1f} s, {len(index._postings):,} postings", flush=True)
    our_bytes = sum(v.nbytes for v in vars(index).values() if isinstance(v, np.ndarray))

    if args.tune:
        tune(index, tuning_queries(all_queries, MAX_QUERIES, args.query_seed))
        return

    # With a shared index, our time includes reading the texts from disk.
    build_s = {"ours_with_reading" if args.shared_index else "ours": our_build_s}
    if args.shared_index:
        rival = share_index(index)
    else:
        start = time.perf_counter()
        rival = bm25s.BM25(k1=K1, b=B, method="lucene", backend="numba")
        # 0.3.18 does not do this by default, and builds slower without it.
        rival.activate_numba_csc()
        rival.index([tokenize(t) for t in texts], show_progress=False)
        build_s["bm25s"] = time.perf_counter() - start
    rival_bytes = sum(v.nbytes for v in rival.scores.values() if isinstance(v, np.ndarray))

    asked = pick(all_queries, MAX_QUERIES, args.query_seed)
    queries = [q for q in asked if len(index.term_ids(q))]
    our_terms = [index.term_ids(q) for q in queries]
    # The same distinct, known terms, as ids from the vocabulary of bm25s.
    known = set(rival.vocab_dict)
    rival_terms = [[rival.vocab_dict[t] for t in sorted(set(tokenize(q)) & known)] for q in queries]
    assert [len(t) for t in our_terms] == [len(t) for t in rival_terms]

    filters = make_filters(n)
    weights = {f: None if m is None else m.astype(np.float32) for f, m in filters.items()}

    rivals = rival_settings(rival)

    def rival_search(retrieve: Retrieve) -> Search:
        def search(i: int, name: str) -> Result:
            docs, scores = retrieve([rival_terms[i]], weights[name])
            return docs[0], scores[0]

        return search

    def our_search(method: Method) -> Search:
        return lambda i, name: index.search_terms(our_terms[i], K, method, filters[name])

    all_engines = {name: rival_search(retrieve) for name, retrieve in rivals.items()}
    all_engines |= {m: our_search(m) for m in args.methods}
    print(f"{args.dataset}: {n:,} documents, {len(queries)} queries of {len(asked)}", flush=True)

    rows = []
    for name, mask in filters.items():
        # "allowed_scan" exists only with a filter.
        engines = {e: s for e, s in all_engines.items() if mask is not None or e != "allowed_scan"}

        # Correctness, which is also the untimed first run that compiles the code.
        wrong = dict.fromkeys(engines, 0)
        scored = dict.fromkeys(engines, 0)
        total = 0
        for i, query in enumerate(queries):
            truth = index.scores(query).astype(np.float64)
            if mask is not None:
                truth *= mask
            total += index.num_postings(query)
            for engine, search in engines.items():
                docs, scores = search(i, name)
                if engine in rivals:
                    # bm25s leaves out the constant k1 + 1, and pads with documents of score 0.
                    docs, scores = docs[scores > 0], scores[scores > 0] * (K1 + 1)
                    scored[engine] += index.num_postings(query)
                else:
                    scored[engine] += index.last_postings_scored
                wrong[engine] += not correct(docs, scores, truth, K)

        passes: dict[str, list[npt.NDArray[np.float64]]] = {e: [] for e in engines}
        batch: dict[str, list[float]] = {name: [] for name in rivals}
        for r in range(REPETITIONS):
            order = list(engines) if r % 2 == 0 else list(engines)[::-1]
            for engine in order:
                passes[engine].append(one_pass(engines[engine], len(queries), name))
            for engine, retrieve in rivals.items():
                start = time.perf_counter()
                retrieve(rival_terms, weights[name])
                batch[engine].append((time.perf_counter() - start) * 1000.0 / len(queries))

        times = {e: summarize(p) for e, p in passes.items()}
        rival_times = fastest([times[name] for name in rivals])
        rival_batch = min(float(np.median(b)) for b in batch.values())
        for engine in engines:
            row: dict[str, Any] = {
                "filter": name,
                "allowed": n if mask is None else int(mask.sum()),
                "engine": engine,
                **times[engine],
                "wrong_queries": wrong[engine],
                "postings_scored": scored[engine] / total,
            }
            if engine in rivals:
                row["batch_mean_ms"] = float(np.median(batch[engine]))
            else:
                row["speedup_p50"] = rival_times["p50_ms"] / row["p50_ms"]
                row["speedup_p95"] = rival_times["p95_ms"] / row["p95_ms"]
                row["speedup_mean_batch"] = rival_batch / row["mean_ms"]
                if name in VERDICT_FILTERS:
                    row["pass"] = verdict(times[engine], rival_times, wrong[engine] == 0)
            rows.append(row)

    lines = [
        "| Filter | Engine | P50 ms | P95 ms | Mean ms | P50 speedup | P95 speedup "
        "| Mean speedup, batch | Postings scored | Wrong | Pass |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        ours = row["engine"] not in rivals
        gains = (
            f"{row['speedup_p50']:.2f} | {row['speedup_p95']:.2f} | {row['speedup_mean_batch']:.2f}"
            if ours
            else " | | "
        )
        result = {True: "yes", False: "no"}.get(row.get("pass"), "")  # type: ignore[arg-type]
        lines.append(
            f"| {row['filter']} | {row['engine']} "
            f"| {row['p50_ms']:.3f} [{row['p50_ms_min']:.3f}, {row['p50_ms_max']:.3f}] "
            f"| {row['p95_ms']:.3f} [{row['p95_ms_min']:.3f}, {row['p95_ms_max']:.3f}] "
            f"| {row['mean_ms']:.3f} | {gains} "
            f"| {row['postings_scored']:.1%} | {row['wrong_queries']} | {result} |"
        )
    table = "\n".join(lines)
    print(table)

    payload = {
        "machine": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}",
        "versions": {p: version(p) for p in ["bm25s", "numba", "numpy"]},
        "dataset": args.dataset,
        "split": args.split,
        "query_seed": args.query_seed,
        "shared_index": args.shared_index,
        "documents": n,
        "postings": len(index._postings),
        "window": index.WINDOW,
        "path_ratio": index.PATH_RATIO,
        "queries": len(queries),
        "queries_without_known_term": len(asked) - len(queries),
        "k": K,
        "repetitions": REPETITIONS,
        "build_s": build_s,
        "peak_memory_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "index_bytes": {"ours": our_bytes, "bm25s": rival_bytes},
        "rows": rows,
    }
    print(json.dumps({k: v for k, v in payload.items() if k != "rows"}))
    stem = f"{args.dataset}-shared-bm25s" if args.shared_index else f"{args.dataset}-bm25s"
    (args.out_dir / f"{stem}.json").write_text(json.dumps(payload, indent=2) + "\n")
    (args.out_dir / f"{stem}.md").write_text(table + "\n")


if __name__ == "__main__":
    main()
