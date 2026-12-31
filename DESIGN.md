# VectorForge: Design

This document explains how VectorForge is built, why it is built that way, what it costs, and where it falls short.

## 1. What the system does

Given many vectors (lists of numbers, for example the numbers a text model produces for a sentence) and a query vector, find the K stored vectors that are most similar to the query.

Two search methods:

| | Brute force | IVF (Inverted File index) |
|---|---|---|
| Answer | exact | approximate |
| Idea | compare with every vector | compare only with vectors in the nearest few clusters |
| Setup cost | none | build an index (K-means) once |
| Query cost | grows with N | grows with N / n_clusters x clusters searched |

Only NumPy is used for the maths. No vector-search library is used.

## 2. Architecture

```
similarity.py  ->  store.py (VectorStore)  ->  cli.py, demo/, benchmarks/
                   kmeans.py  ->  ivf.py (IVFIndex)  ->  cli.py, benchmarks/
```

- `similarity.py`: dot product, Euclidean distance, cosine similarity. Each has a single-pair version and a batch version (one query against a whole matrix).
- `store.py`: `VectorStore(dim)` keeps vectors in a dictionary (id to vector). `add`, `add_bulk`, `search`, `save`, `load`.
- `kmeans.py`: `Kmeans(n_clusters, max_iters)`, written from scratch.
- `ivf.py`: `IVFIndex(n_clusters, metric)`. `build`, `search(query, k, clusters_to_search)`, `save`, `load`.

### Data flow

1. **Insert:** `add_bulk(ids, vectors)` checks everything first, then stores. A cached matrix of all vectors is thrown away and rebuilt lazily on the next search.
2. **Brute-force search:** the cached matrix is compared with the query in one batch NumPy operation, sorted, and the top K returned.
3. **Build index:** the vectors are grouped into `n_clusters` clusters by K-means. For each cluster we keep the list of row numbers that belong to it (the inverted list). Cluster centres are kept as `centroids`.
4. **IVF search:** score the query against the centroids, take the best `clusters_to_search` clusters, gather the row numbers of all their vectors, score only those vectors, return the top K.

Naming: our `n_clusters` is the standard IVF term `nlist`; our `clusters_to_search` is the standard `nprobe`.

## 3. Why IVF (and not LSH, HNSW or PQ)

| Method | Idea | Why not first |
|---|---|---|
| LSH | hash similar vectors to the same bucket | needs many hash tables for good recall, hard to tune |
| **IVF** | cluster the data, search only nearby clusters | **chosen: simple, reuses K-means, one clear knob, easy to save** |
| HNSW | layered graph of neighbours | best speed and recall, but much more complex and harder to save, load and test |
| PQ | compress vectors into short codes | mainly saves memory; adds a second training step |

IVF reuses K-means (which had to be written from scratch anyway), has one knob (`clusters_to_search`) that gives a clean speed versus accuracy curve for benchmarking, and its state (centroids plus a label per vector) is plain arrays that are easy to save.

## 4. Design decisions

- **All-or-nothing bulk insert.** `add_bulk` validates every vector and id first, and only then changes the store. A bad row never leaves the store half-filled.
- **Cached matrix.** Search needs all vectors as one matrix. It is built on first search and reset whenever vectors are added. This makes search a few NumPy operations instead of a Python loop. A slower loop version (`search_slow`) is kept and tested to give identical results.
- **Strict dimensions.** Every vector must have the store's dimension. There is no silent padding or truncating.
- **Score direction in one place.** Cosine and dot product: higher is better. Euclidean: lower is better. Sorting handles this once, so results always come back best first.
- **Euclidean in K-means without square roots.** Distances are computed as `|c|^2 - 2 x.c` (the `|x|^2` term is the same for every centroid and does not change which centroid is closest). This turns the assignment step into one matrix multiplication, taking K-means on 10,000 x 128 vectors with 100 clusters from about 13 s to about 0.5 s.
- **Empty clusters** keep their old centre instead of producing NaN.
- **Save format.** NumPy `.npz`, no pickle: portable and safe to open. The IVF index saves one cluster label per vector; the inverted lists are rebuilt from the labels on load, because lists of different lengths do not fit in a single array.
- **Zero vectors.** Single-pair cosine raises `ValueError` (the angle is undefined). Batch cosine returns score 0 for a zero row, so one bad row does not break a whole search. (Found by the tests: the single-pair version originally returned NaN.)

## 5. Complexity

N vectors, D dimensions, K = `n_clusters`, p = `clusters_to_search`, I = K-means iterations.

| Operation | Time | Extra memory |
|---|---|---|
| Brute-force query | O(N x D) | none |
| IVF build | O(I x N x K x D) | centroids K x D, one label per vector |
| IVF query | O(K x D + (p x N / K) x D) | none |

With K about the square root of N, an IVF query looks at about p x sqrt(N) vectors instead of N. Raising p raises recall and cost together.

## 6. Benchmarks

Setup: top 10, 100 queries, cosine, `n_clusters` = sqrt(N), fixed random seeds. Brute force is the ground truth. **recall@10** = how many of the true top 10 the index also returned, divided by 10, averaged over queries. Speedup = brute-force query time / IVF query time. Machine: a MacBook Air (Apple silicon), Python 3.9, NumPy.

### 6.1 Synthetic data

128 dimensions, vectors drawn around 50 Gaussian centres. Full table with every setting: `benchmarks/results/results.md` and `.csv`.

| N | clusters_to_search | recall@10 | speedup |
|---|---|---|---|
| 1,000 | 4 | 1.000 | 2.3x |
| 10,000 | 4 | 1.000 | 10.4x |
| 100,000 | 1 | 0.408 | 83.3x |
| 100,000 | 4 | 0.870 | 31.9x |
| 100,000 | 8 | 0.993 | 17.8x |
| 100,000 | 16 | 1.000 | 9.5x |

Brute-force query time: 0.15 ms (1k), 1.4 ms (10k), 14.7 ms (100k). IVF build: 0.002 s (1k), 0.06 s (10k), 5.4 s (100k). Memory: IVF adds about 1 percent over the raw vectors (approximate: vectors plus centroids plus lists).

### 6.2 Real text embeddings

20 Newsgroups posts (first 500 characters), embedded with `all-MiniLM-L6-v2` (384 dimensions). N = 17,786 indexed, 100 held-out queries, 133 clusters, IVF build 0.57 s.

| clusters_to_search | recall@10 | query (ms) | speedup |
|---|---|---|---|
| brute force | 1.000 | 5.879 | 1.0x |
| 1 | 0.507 | 0.137 | 42.8x |
| 2 | 0.672 | 0.196 | 29.9x |
| 4 | 0.823 | 0.354 | 16.6x |
| 8 | 0.903 | 0.663 | 8.9x |
| 16 | 0.940 | 1.256 | 4.7x |
| 32 | 0.975 | 2.557 | 2.3x |
| 64 | 0.996 | 5.246 | 1.1x |

### 6.3 What the results show

- **Speedup grows with N.** Brute force cost grows in a straight line with N; IVF touches only a slice. At 1,000 vectors IVF barely helps (brute force already takes 0.15 ms); at 100,000 it is 17.8x faster at 99.3 percent recall.
- **Speed versus accuracy is a dial.** More clusters searched gives higher recall and a slower query. On real data a good setting is 8 to 16 clusters (90 to 94 percent recall, 5 to 9 times faster). Reaching 99.6 percent recall needs half of all clusters and gives almost no speedup.
- **IVF works best when the data has real groups.** On evenly spread random vectors (an earlier test with uniform random data) recall was only 0.18 at 4 of 100 clusters, because no cluster is "near" the query in any useful sense. Synthetic Gaussian groups reach recall 1.0 quickly; real text embeddings sit in between.
- **More clusters than natural groups hurts low settings.** At 100k with 316 clusters but only 50 real groups, each group is split across several clusters, so searching just 1 cluster gives recall 0.408.
- **The price is the build.** Brute force needs no build. IVF needs 5.4 s at 100k vectors, paid once and then saved to disk.

## 7. Testing

30 pytest tests (about 1.4 s): known similarity values, length mismatch, zero vectors, add / duplicate id / wrong dimension, all-or-nothing `add_bulk`, result order for each metric, `k` larger than the store, fast search equals loop search, IVF with all clusters equals brute force, IVF recall at least 0.9 on clustered data with half the clusters searched, every vector in exactly one cluster, and save / load round trips for the store (including an empty one) and the index. Run with `python -m pytest -v`.

## 8. Limitations and what could come next

- IVF is approximate: a true neighbour in a cluster that is not searched is missed.
- K-means starts from random centres, so the clusters (and recall) change slightly from run to run unless the seed is fixed.
- Adding vectors after building an index does not update the index; rebuild it.
- No vector deletion, no metadata filtering.
- Everything is held in memory.
- The synthetic benchmark is easy data; real-world recall depends on the data.
- Ideas for later: HNSW for better recall at low latency, product quantisation to cut memory, incremental index updates, deletion.
