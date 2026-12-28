import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from store import VectorStore

store = VectorStore(dim=128)
store.add_bulk([f"v{i}" for i in range(2000)], np.random.rand(2000, 128))
q = np.random.rand(128)

for m in ["cosine", "euclidean", "dot"]:
    slow = store.search_slow(q, k=10, metric=m)
    fast = store.search(q, k=10, metric=m)
    same_ids = [a for a, _ in slow] == [a for a, _ in fast]
    same_scores = np.allclose([s for _, s in slow], [s for _, s in fast])
    print(m, same_ids, same_scores)       # dono True aane chahiye