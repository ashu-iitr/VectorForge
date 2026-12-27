import numpy as np
from store import VectorStore

np.random.seed(0)
ids = [f"v{i}" for i in range(1000)]
vectors = np.random.rand(1000, 16)

store = VectorStore(dim=16)
store.add_bulk(ids, vectors)

q = np.random.rand(16)
before = store.search(q, k=5, metric="cosine")

store.save("mystore")
loaded = VectorStore.load("mystore.npz")
after = loaded.search(q, k=5, metric="cosine")

print(len(store), len(loaded))        # 1000 1000
print(before == after)                # True
print(before)