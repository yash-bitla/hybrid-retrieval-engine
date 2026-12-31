"""Compare this repo's BM25 search with bm25s, on one thread, with and without filters.

    python -m benchmarks.bm25s_compare --dataset quora --methods maxscore

The conditions and the pass rule were fixed before the first run, in
docs/superpowers/specs/2026-12-31-stage-1-bm25-design.md.
"""

import os

os.environ["NUMBA_NUM_THREADS"] = "1"

import argparse
import json
import platform
import time
from collections.abc import Callable
from importlib.metadata import version
from itertools import islice
from pathlib import Path
from typing import Any, get_args

import numpy as np
import numpy.typing as npt

from benchmarks.run import ROOT
from hybrid_retrieval import BM25Index, tokenize
from hybrid_retrieval.beir import download, load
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
    expected = np.sort(truth[truth > 0])[::-1][:k]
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


def main() -> None:
    import bm25s

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="quora")
    parser.add_argument("--methods", nargs="+", choices=get_args(Method), default=["maxscore"])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "benchmarks" / "results")
    args = parser.parse_args()

    dataset = load(download(args.dataset, args.data_dir))
    texts = list(dataset.corpus.values())
    n = len(texts)

    start = time.perf_counter()
    index = BM25Index(list(dataset.corpus), texts, k1=K1, b=B)
    our_build_s = time.perf_counter() - start
    our_bytes = sum(v.nbytes for v in vars(index).values() if isinstance(v, np.ndarray))

    start = time.perf_counter()
    rival = bm25s.BM25(k1=K1, b=B, method="lucene", backend="numba")
    rival.activate_numba_csc()  # 0.3.18 does not do this by default, and builds slower without it
    rival.index([tokenize(t) for t in texts], show_progress=False)
    rival_build_s = time.perf_counter() - start
    rival_bytes = sum(v.nbytes for v in rival.scores.values() if isinstance(v, np.ndarray))

    asked = list(islice(dataset.queries.values(), MAX_QUERIES))
    queries = [q for q in asked if len(index.term_ids(q))]
    our_terms = [index.term_ids(q) for q in queries]
    # The same distinct, known terms, as ids from the vocabulary of bm25s.
    known = set(rival.vocab_dict)
    rival_terms = [[rival.vocab_dict[t] for t in sorted(set(tokenize(q)) & known)] for q in queries]
    assert [len(t) for t in our_terms] == [len(t) for t in rival_terms]

    filters = make_filters(n)
    weights = {f: None if m is None else m.astype(np.float32) for f, m in filters.items()}

    def rival_search(i: int, name: str) -> Result:
        docs, scores = rival.retrieve(
            [rival_terms[i]], k=K, show_progress=False, weight_mask=weights[name]
        )
        return docs[0], scores[0]

    def our_search(method: Method) -> Search:
        return lambda i, name: index.search_terms(our_terms[i], K, method, filters[name])

    engines: dict[str, Search] = {"bm25s": rival_search}
    engines |= {m: our_search(m) for m in args.methods}
    print(f"{args.dataset}: {n:,} documents, {len(queries)} queries of {len(asked)}", flush=True)

    rows = []
    for name, mask in filters.items():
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
                if engine == "bm25s":
                    # bm25s leaves out the constant k1 + 1, and pads with documents of score 0.
                    docs, scores = docs[scores > 0], scores[scores > 0] * (K1 + 1)
                    scored[engine] += index.num_postings(query)
                else:
                    scored[engine] += index.last_postings_scored
                wrong[engine] += not correct(docs, scores, truth, K)

        passes: dict[str, list[npt.NDArray[np.float64]]] = {e: [] for e in engines}
        batch = []
        for r in range(REPETITIONS):
            order = list(engines) if r % 2 == 0 else list(engines)[::-1]
            for engine in order:
                passes[engine].append(one_pass(engines[engine], len(queries), name))
            start = time.perf_counter()
            rival.retrieve(rival_terms, k=K, show_progress=False, weight_mask=weights[name])
            batch.append((time.perf_counter() - start) * 1000.0 / len(queries))

        times = {e: summarize(p) for e, p in passes.items()}
        for engine in engines:
            row: dict[str, Any] = {
                "filter": name,
                "allowed": n if mask is None else int(mask.sum()),
                "engine": engine,
                **times[engine],
                "wrong_queries": wrong[engine],
                "postings_scored": scored[engine] / total,
            }
            if engine == "bm25s":
                row["batch_mean_ms"] = float(np.median(batch))
            else:
                rival_times = times["bm25s"]
                row["speedup_p50"] = rival_times["p50_ms"] / row["p50_ms"]
                row["speedup_p95"] = rival_times["p95_ms"] / row["p95_ms"]
                row["speedup_mean_batch"] = float(np.median(batch)) / row["mean_ms"]
                if name in VERDICT_FILTERS:
                    row["pass"] = verdict(times[engine], rival_times, wrong[engine] == 0)
            rows.append(row)

    lines = [
        "| Filter | Engine | P50 ms | P95 ms | Mean ms | P50 speedup | P95 speedup "
        "| Mean speedup, batch | Postings scored | Wrong | Pass |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        ours = row["engine"] != "bm25s"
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
        "documents": n,
        "queries": len(queries),
        "queries_without_known_term": len(asked) - len(queries),
        "k": K,
        "repetitions": REPETITIONS,
        "build_s": {"ours": our_build_s, "bm25s": rival_build_s},
        "index_bytes": {"ours": our_bytes, "bm25s": rival_bytes},
        "rows": rows,
    }
    print(json.dumps({k: v for k, v in payload.items() if k != "rows"}))
    (args.out_dir / "bm25s.json").write_text(json.dumps(payload, indent=2) + "\n")
    (args.out_dir / "bm25s.md").write_text(table + "\n")


if __name__ == "__main__":
    main()
