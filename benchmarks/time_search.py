import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import time
from store import VectorStore

final_vec = np.random.rand(10000,128)
ids = [f"v{i}"for i in range (10000)]

data = VectorStore(dim=128)
data.add_bulk(ids,final_vec)
print("Stored: ",len(data))

query = np.random.rand(128)

def measure(func, query, k=10, metric="cosine", runs=5):
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        func(query, k=k, metric=metric)
        end = time.perf_counter()
        times.append(end - start)
    return sum(times) / len(times)


data.search(query, k=10, metric="cosine")

for m in ["cosine", "euclidean", "dot"]:
    slow_time = measure(data.search_slow, query, metric=m)
    fast_time = measure(data.search, query, metric=m)
    print(f"{m:10s} slow: {slow_time:.4f}s   fast: {fast_time:.6f}s   speedup: {slow_time / fast_time:.1f}x")



#Average search time(cosine similarity) (s): 0.04515483340000001
#Average search time(s) (dot_product): 0.0167445088
#Average search time(s) (euclidean): 0.018275991599999996

#Stored:  10000
#cosine     slow: 0.0508s   fast: 0.001613s   speedup: 31.5x
#euclidean  slow: 0.0204s   fast: 0.001454s   speedup: 14.1x
#dot        slow: 0.0141s   fast: 0.000846s   speedup: 16.7x