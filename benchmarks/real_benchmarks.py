import os, sys, time, csv, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from store import VectorStore
from ivf import IVFIndex

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)

K, N_QUERIES = 10, 100
NPROBES = [1, 2, 4, 8, 16, 32, 64]

random.seed(0)
np.random.seed(0)

emb = np.load(os.path.join(HERE, "newsgroups_embeddings.npy")).astype(float)
perm = np.random.permutation(len(emb))
queries = emb[perm[:N_QUERIES]]          # queries index me nahi hain
data = emb[perm[N_QUERIES:]]
n, d = data.shape
ids = [f"d{i}" for i in range(n)]
print(f"documents in index: {n}, dimension: {d}")


def time_queries(search_fn, queries):
    start = time.perf_counter()
    results = [[a for a, _ in search_fn(q)] for q in queries]
    return (time.perf_counter() - start) / len(queries), results


brute = VectorStore(dim=d)
brute.add_bulk(ids, data)
brute.search(queries[0], k=K)            # warm-up
brute_time, truth = time_queries(lambda q: brute.search(q, k=K), queries)
print(f"brute force: {brute_time * 1000:.3f} ms per query")

n_clusters = int(n ** 0.5)
idx = IVFIndex(n_clusters=n_clusters)
start = time.perf_counter()
idx.build(ids, data)
build_s = time.perf_counter() - start
print(f"IVF build: {build_s:.2f}s (n_clusters={n_clusters})")

rows = [dict(method="brute", nprobe=0, query_ms=brute_time * 1000,
             recall=1.0, speedup=1.0)]
for c in NPROBES:
    if c > n_clusters:
        continue
    q_time, found = time_queries(
        lambda q: idx.search(q, k=K, clusters_to_search=c), queries)
    recall = float(np.mean([len(set(t) & set(f)) / K
                            for t, f in zip(truth, found)]))
    rows.append(dict(method="ivf", nprobe=c, query_ms=q_time * 1000,
                     recall=recall, speedup=brute_time / q_time))

fields = ["method", "nprobe", "query_ms", "recall", "speedup"]
with open(os.path.join(OUT, "real_results.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)

lines = [f"Real data: 20 Newsgroups, N={n}, dim={d}, n_clusters={n_clusters}, "
         f"IVF build {build_s:.2f}s", "",
         "| method | clusters_to_search | query (ms) | recall@10 | speedup |",
         "|---|---|---|---|---|"]
for r in rows:
    lines.append(f"| {r['method']} | {r['nprobe'] or '-'} | {r['query_ms']:.3f} | "
                 f"{r['recall']:.3f} | {r['speedup']:.1f}x |")
table = "\n".join(lines)
with open(os.path.join(OUT, "real_results.md"), "w") as f:
    f.write(table + "\n")
print("\n" + table)

ivf_rows = [r for r in rows if r["method"] == "ivf"]
plt.figure()
plt.plot([r["nprobe"] for r in ivf_rows], [r["recall"] for r in ivf_rows],
         marker="o", label="real embeddings")
plt.xscale("log", base=2)
plt.xlabel("clusters_to_search")
plt.ylabel("recall@10")
plt.title("Recall vs clusters searched (20 Newsgroups, MiniLM)")
plt.grid(True)
plt.legend()
plt.savefig(os.path.join(OUT, "real_recall_vs_nprobe.png"), dpi=150)
plt.close()

plt.figure()
plt.plot([r["recall"] for r in ivf_rows], [r["speedup"] for r in ivf_rows], marker="o")
plt.xlabel("recall@10")
plt.ylabel("speedup over brute force (x)")
plt.title("Speed vs accuracy (real embeddings)")
plt.grid(True)
plt.savefig(os.path.join(OUT, "real_speedup_vs_recall.png"), dpi=150)
plt.close()
print("\nSaved results in", OUT)
