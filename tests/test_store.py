import numpy as np
import pytest
from store import VectorStore


@pytest.fixture
def store():
    s = VectorStore(dim=3)
    s.add_bulk(["a", "b", "c"],
               np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=float))
    return s


def test_len_and_dim(store):
    assert len(store) == 3
    assert store.dim == 3


def test_add_increases_len(store):
    store.add("d", np.array([0.0, 0.0, 1.0]))
    assert len(store) == 4


def test_duplicate_id_raises(store):
    with pytest.raises(ValueError):
        store.add("a", np.array([1.0, 2.0, 3.0]))
    assert len(store) == 3


def test_wrong_dimension_raises(store):
    with pytest.raises(ValueError):
        store.add("d", np.array([1.0, 2.0]))
    assert len(store) == 3


def test_add_bulk_is_all_or_nothing_on_bad_vector(store):
    with pytest.raises(ValueError):
        store.add_bulk(["x", "y"], [np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0])])
    assert len(store) == 3          # "x" bhi add nahi hona chahiye


def test_add_bulk_is_all_or_nothing_on_duplicate_id(store):
    with pytest.raises(ValueError):
        store.add_bulk(["z", "a"], np.ones((2, 3)))
    assert len(store) == 3          # "z" bhi add nahi hona chahiye


def test_cosine_search_order(store):
    results = store.search(np.array([1.0, 0.1, 0.0]), k=2, metric="cosine")
    assert [r[0] for r in results] == ["a", "c"]
    scores = [r[1] for r in results]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] == pytest.approx(0.9950, abs=1e-3)


def test_euclidean_search_smaller_is_better(store):
    results = store.search(np.array([1.0, 0.0, 0.0]), k=3, metric="euclidean")
    assert [r[0] for r in results] == ["a", "c", "b"]
    assert results[0][1] == pytest.approx(0.0)
    scores = [r[1] for r in results]
    assert scores == sorted(scores)


def test_dot_search_scores_not_increasing(store):
    results = store.search(np.array([1.0, 0.0, 0.0]), k=3, metric="dot")
    scores = [r[1] for r in results]
    assert scores == sorted(scores, reverse=True)
    assert results[-1][0] == "b"


def test_k_larger_than_store_returns_all(store):
    results = store.search(np.array([1.0, 0.0, 0.0]), k=10, metric="cosine")
    assert len(results) == 3


def test_query_wrong_dimension_raises(store):
    with pytest.raises(ValueError):
        store.search(np.array([1.0, 2.0]), k=2, metric="cosine")


def test_query_must_be_1d(store):
    with pytest.raises(ValueError):
        store.search(np.ones((2, 3)), k=2, metric="cosine")


@pytest.mark.parametrize("metric", ["cosine", "dot", "euclidean"])
def test_fast_search_matches_slow_search(metric):
    rng = np.random.default_rng(0)
    s = VectorStore(dim=8)
    s.add_bulk([f"v{i}" for i in range(200)], rng.random((200, 8)))
    q = rng.random(8)
    fast = s.search(q, k=10, metric=metric)
    slow = s.search_slow(q, k=10, metric=metric)
    assert [r[0] for r in fast] == [r[0] for r in slow]
    assert [r[1] for r in fast] == pytest.approx([r[1] for r in slow])