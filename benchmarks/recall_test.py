import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import random
import time
import numpy as np
from store import VectorStore
from ivf import IVFIndex

D =128
N = 10000
K = 10
centers = np.random.rand(50, 128) * 10
data = centers[np.random.randint(0, 50, N)] + np.random.randn(N, D) * 0.5
queries = data[np.random.choice(N, 100)] + np.random.randn(100, D) * 0.3
ids = [f"v{i}" for i in range(N)]

brute = VectorStore(dim=128)
brute.add_bulk(ids, data)
brute.search(queries[0], k=10)                      # warm-up (matrix ek baar ban jaye)

truth = []
start = time.perf_counter()
for q in queries:
    truth.append([a for a, _ in brute.search(q, k=10)])
brute_time = (time.perf_counter() - start) / len(queries)


idx = IVFIndex(n_clusters=100)
start = time.perf_counter()
idx.build(ids, data)
build_time = time.perf_counter() - start
print(f"IVF build time: {build_time:.2f}s")
print(f"Brute force avg query time: {brute_time:.6f}s\n")



print(f"{'clusters_to_search':>18} {'recall@10':>10} {'avg_time(s)':>12} {'speedup':>9}")

for c in [1, 2, 4, 8, 16, 32, 64, 100]:
    found = []
    start = time.perf_counter()
    for q in queries:
        found.append([a for a, _ in idx.search(q, k=10, clusters_to_search=c)])
    avg_time = (time.perf_counter() - start) / len(queries)

    recalls = [len(set(t) & set(f)) / 10 for t, f in zip(truth, found)]
    recall = sum(recalls) / len(recalls)

    print(f"{c:>18} {recall:>10.3f} {avg_time:>12.6f} {brute_time / avg_time:>8.1f}x")
