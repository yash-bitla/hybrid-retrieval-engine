import numpy as np
import pytest
from benchmarks.bm25s_compare import correct, make_filters, verdict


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
