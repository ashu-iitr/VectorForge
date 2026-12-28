import os, sys, time, csv, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from store import VectorStore
from ivf import IVFIndex

SIZES = [1000, 10000 , 100000]
D, K, N_QUERIES = 128, 10, 100
NPROBES = [1, 2, 4, 8, 16, 32]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)


def make_data(n):
    centers = np.random.rand(50, D) * 10
    data = centers[np.random.randint(0, 50, n)] + np.random.randn(n, D) * 0.5
    picks = np.random.choice(n, N_QUERIES)
    queries = data[picks] + np.random.randn(N_QUERIES, D) * 0.3
    return data, queries


def time_queries(search_fn, queries):
    start = time.perf_counter()
    results = [[a for a, _ in search_fn(q)] for q in queries]
    return (time.perf_counter() - start) / len(queries), results


rows = []
for n in SIZES:
    print(f"--- N = {n} ---")
    random.seed(0)
    np.random.seed(0)
    data, queries = make_data(n)
    ids = [f"v{i}" for i in range(n)]

    # brute force (ground truth)
    brute = VectorStore(dim=D)
    brute.add_bulk(ids, data)
    brute.search(queries[0], k=K)  # warm-up
    brute_time, truth = time_queries(lambda q: brute.search(q, k=K), queries)
    rows.append(dict(n=n, method="brute", nprobe=0, build_s=0.0,
                     query_ms=brute_time * 1000, recall=1.0, speedup=1.0,
                     memory_mb=data.nbytes / 1e6))

    # IVF
    n_clusters = int(n ** 0.5)
    idx = IVFIndex(n_clusters=n_clusters)
    start = time.perf_counter()
    idx.build(ids, data)
    build_s = time.perf_counter() - start
    extra = idx.centroids.nbytes + sum(l.nbytes for l in idx.lists)
    ivf_mb = (data.nbytes + extra) / 1e6
    print(f"IVF build: {build_s:.2f}s  (n_clusters={n_clusters})")

    for c in NPROBES:
        if c > n_clusters:
            continue
        q_time, found = time_queries(
            lambda q: idx.search(q, k=K, clusters_to_search=c), queries)
        recall = float(np.mean([len(set(t) & set(f)) / K
                                for t, f in zip(truth, found)]))
        rows.append(dict(n=n, method="ivf", nprobe=c, build_s=build_s,
                         query_ms=q_time * 1000, recall=recall,
                         speedup=brute_time / q_time, memory_mb=ivf_mb))

# ---- CSV ----
fields = ["n", "method", "nprobe", "build_s", "query_ms", "recall", "speedup", "memory_mb"]
with open(os.path.join(OUT, "results.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)

# ---- Markdown table ----
lines = ["| N | method | clusters_to_search | build (s) | query (ms) | recall@10 | speedup | memory (MB) |",
         "|---|---|---|---|---|---|---|---|"]
for r in rows:
    lines.append(f"| {r['n']} | {r['method']} | {r['nprobe'] or '-'} | {r['build_s']:.3f} | "
                 f"{r['query_ms']:.3f} | {r['recall']:.3f} | {r['speedup']:.1f}x | {r['memory_mb']:.1f} |")
table = "\n".join(lines)
with open(os.path.join(OUT, "results.md"), "w") as f:
    f.write(table + "\n")
print("\n" + table)

# ---- Graphs ----
ivf_rows = [r for r in rows if r["method"] == "ivf"]

plt.figure()
for n in SIZES:
    pts = [r for r in ivf_rows if r["n"] == n]
    plt.plot([r["nprobe"] for r in pts], [r["recall"] for r in pts], marker="o", label=f"N={n}")
plt.xscale("log", base=2)
plt.xlabel("clusters_to_search")
plt.ylabel("recall@10")
plt.title("Recall vs clusters searched")
plt.grid(True)
plt.legend()
plt.savefig(os.path.join(OUT, "recall_vs_nprobe.png"), dpi=150)
plt.close()

plt.figure()
for n in SIZES:
    pts = [r for r in ivf_rows if r["n"] == n]
    plt.plot([r["recall"] for r in pts], [r["speedup"] for r in pts], marker="o", label=f"N={n}")
plt.yscale("log")
plt.xlabel("recall@10")
plt.ylabel("speedup over brute force (x)")
plt.title("Speed vs accuracy trade-off")
plt.grid(True)
plt.legend()
plt.savefig(os.path.join(OUT, "speedup_vs_recall.png"), dpi=150)
plt.close()

plt.figure()
builds = [next(r["build_s"] for r in ivf_rows if r["n"] == n) for n in SIZES]
plt.bar([str(n) for n in SIZES], builds)
plt.xlabel("number of vectors")
plt.ylabel("IVF build time (s)")
plt.title("Index build time")
plt.savefig(os.path.join(OUT, "build_time.png"), dpi=150)
plt.close()

print("\nSaved CSV, table and graphs in", OUT)