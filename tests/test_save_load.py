import random
import numpy as np
import pytest
from store import VectorStore
from ivf import IVFIndex


def make_store(n=200, d=8, seed=0):
    rng = np.random.default_rng(seed)
    ids = [f"v{i}" for i in range(n)]
    data = rng.random((n, d))
    store = VectorStore(dim=d)
    store.add_bulk(ids, data)
    return store, ids, data, rng


def test_store_roundtrip(tmp_path):
    store, _, _, rng = make_store()
    path = str(tmp_path / "store")
    store.save(path)
    loaded = VectorStore.load(path + ".npz")
    assert len(loaded) == len(store)
    assert loaded.dim == store.dim
    for _ in range(5):
        q = rng.random(8)
        assert loaded.search(q, k=5, metric="cosine") == store.search(q, k=5, metric="cosine")


def test_empty_store_roundtrip(tmp_path):
    store = VectorStore(dim=4)
    path = str(tmp_path / "empty")
    store.save(path)
    loaded = VectorStore.load(path + ".npz")
    assert len(loaded) == 0
    assert loaded.dim == 4


def test_ivf_roundtrip(tmp_path):
    random.seed(0)
    _, ids, data, rng = make_store(n=300, d=8)
    index = IVFIndex(n_clusters=10)
    index.build(ids, data)
    path = str(tmp_path / "index")
    index.save(path)
    loaded = IVFIndex.load(path + ".npz")
    assert loaded.n_clusters == 10
    for _ in range(5):
        q = rng.random(8)
        before = index.search(q, k=5, clusters_to_search=3)
        after = loaded.search(q, k=5, clusters_to_search=3)
        assert before == after