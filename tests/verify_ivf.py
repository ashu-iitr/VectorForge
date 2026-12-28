import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from store import VectorStore
from ivf import IVFIndex

data = np.random.rand(2000, 32)
ids = [f"v{i}" for i in range(2000)]
q = np.random.rand(32)

brute = VectorStore(dim=32)
brute.add_bulk(ids, data)

idx = IVFIndex(n_clusters=20)
idx.build(ids, data)

bf  = brute.search(q, k=10, metric="cosine")
ivf = idx.search(q, k=10, clusters_to_search=20)

print([a for a, _ in bf] == [a for a, _ in ivf])                      # True
print(np.allclose([s for _, s in bf], [s for _, s in ivf]))           # True

print("Brute force IDs:", [a for a, _ in bf])
print("IVF IDs:       ", [a for a, _ in ivf])   