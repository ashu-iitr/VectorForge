import random
import numpy as np
import pytest
from store import VectorStore
from ivf import IVFIndex

N, D, GROUPS = 600, 16, 10


def make_data(seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.random((GROUPS, D)) * 10
    data = centers[rng.integers(0, GROUPS, N)] + rng.normal(0, 0.5, (N, D))
    picks = rng.choice(N, 30, replace=False)
    queries = data[picks] + rng.normal(0, 0.3, (30, D))
    ids = [f"v{i}" for i in range(N)]
    return ids, data, queries


@pytest.fixture
def setup():
    random.seed(0)                       # K-means ke random start ko fix karta hai
    ids, data, queries = make_data()
    brute = VectorStore(dim=D)
    brute.add_bulk(ids, data)
    index = IVFIndex(n_clusters=GROUPS)
    index.build(ids, data)
    return brute, index, queries


def test_searching_all_clusters_equals_brute_force(setup):
    brute, index, queries = setup
    for q in queries[:5]:
        exact = brute.search(q, k=10, metric="cosine")
        approx = index.search(q, k=10, clusters_to_search=GROUPS)
        assert [r[0] for r in approx] == [r[0] for r in exact]
        assert [r[1] for r in approx] == pytest.approx([r[1] for r in exact])


def test_recall_is_high_when_half_the_clusters_are_searched(setup):
    brute, index, queries = setup
    recalls = []
    for q in queries:
        truth = {r[0] for r in brute.search(q, k=10, metric="cosine")}
        found = {r[0] for r in index.search(q, k=10, clusters_to_search=GROUPS // 2)}
        recalls.append(len(truth & found) / 10)
    assert np.mean(recalls) >= 0.9


def test_results_are_sorted_best_first(setup):
    _, index, queries = setup
    results = index.search(queries[0], k=10, clusters_to_search=3)
    scores = [r[1] for r in results]
    assert scores == sorted(scores, reverse=True)


def test_returns_at_most_k_results(setup):
    _, index, queries = setup
    assert len(index.search(queries[0], k=5, clusters_to_search=2)) <= 5
    assert len(index.search(queries[0], k=5, clusters_to_search=GROUPS)) == 5


def test_every_vector_is_in_exactly_one_cluster(setup):
    _, index, _ = setup
    all_rows = np.concatenate(index.lists)
    assert len(all_rows) == N
    assert len(set(all_rows.tolist())) == N