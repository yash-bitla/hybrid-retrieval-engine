# Stage 1 design: BM25 search that is faster than bm25s, with filters

Date: 2026-12-31. Status: approved 2026-12-31, built. Passed on MS MARCO. On Quora, the random 1% filter failed after a correction on 2027-01-01. After a change of the search on the same day, both collections pass.

## Intent

This repo measures which retrieval methods work. It does not yet show that its own engine is faster than a tool that people use. Its best speed result (9.6 times at P50, on Quora) is against its own NumPy code, and no search method accepts a filter.

Stage 1 fixes both points for keyword search. The result must be a claim that a reader can reproduce with one command.

Later stages add a filtered vector scan, a method chooser and a full hybrid comparison. They each get their own design.

## Goals

1. Exact top-k BM25 search, with an optional filter, on one thread.
2. A fair benchmark against bm25s.
3. A report that shows where the engine loses, not only where it wins.

## Non-goals

- Vector search, fusion, reranking, a server, saved indexes, updates, deletes.
- More than one query thread.
- Better ranking quality. The formula and the tokenizer stay the same, so the quality stays the same.
- A comparison with Tantivy, Lucene or PISA. The README must not claim a win over them.

A fast result that returns a different top k is a failure, not a trade-off.

## The opponent

[bm25s](https://github.com/xhluca/bm25s) 0.3.18, released 2026-12-28, with `backend="numba"`. These facts come from its source at that tag:

- It adds the stored score of every posting of every query term into one array with a slot for each document. It then selects the top k from the full array. (`scoring.py`, `numba/retrieve_utils.py`, `numba/selection.py`)
- Its filter is `weight_mask`. It multiplies the finished scores by the mask, so a filter removes no scoring work.
- A word that occurs twice in a query counts twice. This repo counts it once.
- Its Lucene formula leaves out the constant factor `k1 + 1`. This repo includes it. The order of results is the same.
- It fills the result with documents of score 0 when fewer than k documents match.

## Benchmark

### Equal conditions

- Same machine, one thread, `k = 10`, `k1 = 1.2`, `b = 0.75`, `method="lucene"`, float32 scores.
- Both engines index the token lists from this repo's `tokenize`.
- Both engines receive integer term numbers from their own vocabulary, for the same distinct terms. Tokenizing and the vocabulary lookup are outside the timer for both.
- Both engines return document numbers and scores. Neither builds a list of string IDs inside the timer.
- Queries with no known term are left out for both engines, and their count is reported. A single bm25s call with such a query raises an error.
- `weight_mask` is a float32 array of 0 and 1. Our filter is a boolean array. Both are made before the timer starts. All other filter work is inside the timer, for example finding which windows contain an allowed document.
- The bm25s index is built with its Numba sorter activated by hand. At this version, the automatic activation does not run by default, and the build would use the slower NumPy sort.
- Each engine runs all queries once before timing, so compilation is not measured.
- Five repetitions. The engine that runs first alternates. The reported P50 and P95 are the medians over the five repetitions, and the range is reported too.

bm25s has some Python cost for each `retrieve` call, and a smaller one for each term. To show that a win does not come from that cost, the benchmark also sends all queries to bm25s in one call and reports its mean time for each query. This removes the cost of each call, but not the cost of each term. If our mean is not at least 2 times faster than that number, the README must say so beside the claim.

### Data

| Data | Documents | Queries | When |
|---|---:|---|---|
| Quora (BEIR) | 522,931 | the 1,000 that `benchmarks/pruning.py` uses | first |
| MS MARCO passages (BEIR) | about 8.8 million | 1,000 from the `dev` split, fixed seed | only after a pass on Quora |

Downloads: `quora.zip` is 15.9 MB, `msmarco.zip` is 1.08 GB (server headers, 2026-12-31). The bm25s wheel is 78 kB. Each download needs approval first.

### Filters

| Filter | Allowed documents | Used for the verdict |
|---|---|---|
| none | 100% | yes |
| random 10% | each document allowed with p = 0.1, fixed seed | yes |
| random 1% | each document allowed with p = 0.01, fixed seed | yes |
| one block, 1% | a continuous range of documents, like one customer's files | no, reported only |

### Correctness

For every query and every filter, the ten scores must equal those of an exhaustive search over the allowed documents, with relative tolerance 1e-5. The scores of bm25s, multiplied by `k1 + 1`, must match too, after its zero scores are removed. Document lists may differ only where scores are equal within the tolerance.

### Pass rule (written before any run)

Stage 1 passes on Quora if all of these are true for **each** of the three verdict filters:

- bm25s P50 / our P50 is at least 2.0.
- Our P95 is not higher than the P95 of bm25s.
- Every query passes the correctness check.

If one filter fails, the stage does not pass. The README then shows the full table and claims only the filters that passed. If no filter passes, the README reports the comparison as a loss. MS MARCO uses the same rule and gets its own verdict.

## Approaches

| Approach | For | Against |
|---|---|---|
| A. Keep the current document-at-a-time MaxScore and add a filter check | Smallest change | Its loop is slow: with pruning off, it takes 6.61 ms at P50 on Quora against 4.30 ms for NumPy |
| **B. MaxScore over windows of documents (chosen)** | Simple inner loops like bm25s, and it can skip full windows | More code, and a window size to tune |
| C. Copy bm25s and optimize its loops | Simple | Still reads every posting, so a filter still saves little |

B is my recommendation. It joins the two ideas already discussed: skip blocks, and filter first. Lucene is known to use a similar method, but I did not check its source for this document.

## How approach B works

**Index.** The three flat arrays stay. Each posting list is also divided into blocks of 128 postings. Each block stores its last document number and its largest score. A full block uses 128 x 8 = 1,024 bytes, and the extra data is 8 bytes, or about 0.8%. Rare terms cost more in proportion, because each term needs at least one block. The report gives the measured total.

**Search.** Documents are processed in ascending windows, for example 4,096 documents each.

1. If the filter allows no document in the window, skip the window. This helps the block filter. It almost never happens with the random filters: at 1%, a window of 4,096 documents has about 41 allowed documents.
2. For each term, find the largest score of its blocks that overlap the window. If the sum over all terms cannot beat the current k-th best score, skip the window.
3. Divide the terms into essential and non-essential for this window, with the MaxScore rule.
4. Add the scores of the essential terms into a small array, one term at a time.
5. For each allowed document in that array, in ascending order, add the non-essential terms by lookup. Stop early if the document cannot win.
6. Update the top k.

**Changed during the build (2026-12-31).** Ascending windows gave 1.6 times at P50 on the tuning queries, and P95 was slower than bm25s. The built version visits windows from the highest sum of limits to the lowest, and it reads short lists directly to get exact limits. Ties are decided by the document number, and a document is dropped only when it is strictly below the k-th best score. The two paragraphs around this note describe the first version.

**Exactness.** Sums and limits use float64, as today. A document that ties with the current worst result loses, because its number is higher. This is the existing tie rule, and windows in ascending order keep it.

**Small filters.** With 1% allowed, step 4 still adds scores for many blocked documents. A second path goes through the allowed document numbers in ascending order and looks up each term. On Quora, 1% is about 5,229 documents. Its results must be the same as those of the window path. The engine selects a path from the number of allowed documents and the lengths of the posting lists. The limit is tuned on queries outside the benchmark.

## Interface

```python
index.search("refund policy", k=10, method="window", allowed=mask)   # (doc_id, score) pairs
index.search_terms(term_ids, k=10, method="window", allowed=mask)    # document numbers and scores, as arrays
```

- `search` finds the term numbers, calls `search_terms` and converts the result. The benchmark times `search_terms`.
- `allowed` is a boolean array with one value for each document, in index order. `None` means no filter. A wrong length or type raises `ValueError`.
- `allowed` works with every method. `"exhaustive"` with a filter is the reference for the tests.
- The existing methods and the default stay, so the published tables can still be reproduced.

## Order of work

1. **Harness and baseline.** Add `allowed` to the existing methods, add the bm25s benchmark, and run it with the current MaxScore. This shows the real gap.
2. **Window search without a filter**, with tests against the exhaustive search.
3. **Window search with a filter, and the small-filter path.** Measure each alone, so the report shows what each one adds.
4. **Verdict on Quora.** If it fails after step 3, stop and report. Do not change the rule.
5. **MS MARCO**, only after a pass and an approved download. The current index builder keeps Python lists for every term. I expect that to exceed 18 GB of memory at this size, so this step first needs a compact builder with the same output. bm25s has the same problem with token lists, so it receives prepared integer lists, and each engine runs in its own process. If either engine still does not fit, both use the same smaller part of the collection, and the report states its size.
6. **README.** This step runs after a pass or a failure. Put the bm25s comparison above the "9.6 times" result, including the losses.

**Changed before the MS MARCO run (2026-12-31).** These rules were fixed before the first search on MS MARCO:

- Both engines search one shared index, in one process. The builder of bm25s needed about 116 bytes for each posting on Quora (one measurement, not in a result file), which does not fit in 18 GB at this size. On Quora, bm25s has the same speed on the shared index (P50 0.579 ms) as on its own (0.578 to 0.579 ms), and its scores agree to a relative 3e-7. The build time of bm25s is therefore not compared.
- The queries are 1,000 random ones of the `dev` split, with seed 0.
- The verdict is for `window`, with the `WINDOW` and `PATH_RATIO` that were tuned on Quora. The pass rule does not change. The other methods are reported, but they do not count.
- If the result is a failure, it is reported as a failure. A result after new tuning gets its own label, and uses other queries for the tuning.

**The first MS MARCO run was interrupted (2027-01-01).** It passed for all three filters (P50 10.69, 5.20 and 3.13 times faster, no wrong result), but the laptop entered sleep 136 times while it ran. The timer does not count sleep, but the speed of the processor just after each wake is not known. The run is therefore repeated once, with the same code, queries and settings, on a laptop that stays awake. The repeat is the published result, also if it is worse, and the numbers of the first run stay here.

**The comparison was not fair to bm25s with a filter (found in review, 2027-01-01).** All runs up to this date used `backend="numba"`. That setting puts the filtered scores in a new array. bm25s has a second compiled setting that filters in place: the default backend with `activate_numba_scorer()` and `backend_selection="numba"`. The reviewer measured it on Quora: with the random 1% filter, the window search was then 1.83 times faster at P50, which is less than 2. So the rule changes, before any new official run:

- Each run measures both settings of bm25s. For each filter and each statistic, the faster setting counts.
- The limits stay the same: 2 times at P50, a P95 that is not worse, and no wrong result. The search code and its settings stay the same too.
- Quora and MS MARCO both run again under this rule. The results replace the old ones, also where a pass becomes a failure. The speedups of the first MS MARCO run are against the slower setting.

With a shared index, the check for wrong results compares all engines with the same postings. It cannot find an error in the index builder. The evidence for the builder is that its index is bit-identical to that of the old builder on Quora and on random collections. It was not compared at the size of MS MARCO.

**Final result (2027-01-01).** P50 speedups for no filter, random 10% and random 1%: MS MARCO 10.43, 4.39, 2.62 (pass, pass, pass), Quora 3.17, 2.45, 1.94 (pass, pass, **fail**). No wrong result, and the laptop did not sleep.

If the baseline in step 1 already passes, do not build the window search for Quora. Report the result and decide again.

### Change: choose the lookup in each window (rule written 2027-01-01, before any measurement)

**Problem.** With the random 1% filter on MS MARCO, `window` looks up each allowed document (P50 3.911 ms), while `window_scan` takes 2.351 ms. The switch compares the number of lookups with all postings of the query. The window search skips most postings of a large collection, so the switch overestimates its cost there. The switch also counts the allowed documents first. With the random 10% filter, `window` therefore takes 2.334 ms and `window_scan` 2.081 ms.

**Candidates.**

- A: keep one switch for each query, with a better cost estimate.
- B: no switch for the query. In each window that the search visits, compare the allowed documents there with the postings there. Look up the allowed documents if that is cheaper.

**Tuning.** Only on the 500 tuning queries of each collection, which the comparison does not use, and with random filters from another seed (10%, 3%, 1%, 0.3%), no filter and the block. Take B if its P50 and its mean are at most 5% above the faster of `window_scan` and `allowed_scan` (before the change), for every filter on both collections. If B fails, test A in the same way. If both fail, the code does not change.

**Final run.** One run for each collection, with the queries and the two bm25s settings of the published runs. The speedups against bm25s are compared, because they depend less on the state of the laptop. The change is a success if all of these are true:

- MS MARCO, random 1%: the P50 speedup is at least 4.14, which is that of `window_scan` in the published run (4.35), less 5%.
- No filter on either collection has a P50 or P95 speedup more than 5% below the published one.
- No wrong result.

The rule against bm25s (2 times at P50) does not change, and its result is reported for each filter, also if Quora fails again.

The weak point was found with the benchmark queries, so they are not fully unseen for this change. The choice between A and B and every constant come from the tuning queries.

**Tuning result (2027-01-01).** B passes, so A was not built. The time of B, divided by the faster of the two old paths, on the 500 tuning queries of each collection:

| Filter | Quora P50 | Quora mean | MS MARCO P50 | MS MARCO mean |
|---|---:|---:|---:|---:|
| none | 0.89 | 0.93 | 0.85 | 0.84 |
| random 10% | 0.79 | 0.82 | 0.52 | 0.58 |
| random 3% | 0.81 | 0.83 | 0.46 | 0.49 |
| random 1% | 0.77 | 0.80 | 0.56 | 0.61 |
| random 0.3% | 1.01 | 1.03 | 0.68 | 0.73 |
| block 1% | 0.57 | 0.57 | 0.37 | 0.39 |

- The first versions of B failed for the random 0.3% filter on Quora. Three improvements followed, all measured on the tuning queries: the flags of the filter are read as bytes, the cost of clearing the scores counts in the choice, and one search finds the first document of a term instead of two.
- The reading of the flags was a large hidden cost of every filtered query, so a part of the gain does not come from the new choice.
- The rule did not include P95. For the random 0.3% filter on Quora, P95 is 0.356 ms, and it was 0.323 ms with the old switch.
- B is also faster than both old paths with 0.01% and with 10 allowed documents. `allowed_scan`, `window_scan` and `PATH_RATIO` are therefore removed. If no document is allowed, B needs 0.48 ms on MS MARCO, and the fastest old path 0.26 ms.

**Final result (2027-01-01, commit `3c28b42`, on battery, no sleep).** One of the three conditions failed by a small margin:

- MS MARCO, random 1%: the P50 speedup is 7.27 (limit 4.14). **Pass.**
- At most 5% below the published P50 and P95 speedups: true for 15 of 16 values. With no filter on Quora, the P95 speedup is 1.63, and it was 1.74 (6.1% lower). **Fail.** In 60 paired repetitions on the tuning queries, the new P95 was 1.7% slower and the new P50 7.7% faster, so most of the difference is probably variation between runs.
- No wrong result. **Pass.**

The change stays, because the loss is small and the other gains are large. That is a decision after the result, not a pass of the rule. Against bm25s, both collections now pass the 2 times rule for all three filters: MS MARCO 13.32, 8.91 and 7.27, Quora 3.25, 3.12 and 2.46.

## Tests

- Random collections, with and without filters: every method equals the exhaustive search, for k = 1, 10 and 100.
- Filters that allow no document, one document, all documents, and fewer than k matches.
- Documents on both sides of a window edge and a block edge.
- The window path and the small-filter path return the same result for the same filter.
- Ties inside one window and across two windows.
- CI runs the tests only, not the benchmark. bm25s is an optional benchmark dependency, pinned to 0.3.18.

## Report

`benchmarks/results/<dataset>-bm25s.json` and `.md` (`<dataset>-shared-bm25s` for a shared index) hold, for each data set, filter and engine: P50, P95 and mean with ranges, the correctness result, the build time, the index size, the share of postings read, the versions and the machine.

## Risks

- **The gain may be under 2 times.** bm25s in Numba mode is compiled, so it may be faster than the NumPy code behind the 9.6 times result.
- **P95 is the hard part.** The current MaxScore gains only 2.4 times there against NumPy. Queries with only common words prune badly.
- **Random filters are easy to make but not realistic.** The block filter is a first check. The README must state this limit.
- **One laptop.** Only the ratios are claims, not the absolute times.

## Left to the builder

The window size, the block search method, the top-k structure, file names inside `src/`, and the filter seed. Tune the window size on Quora queries that are not among the 1,000 benchmark queries.
