# VectorForge

A vector search engine built from scratch in Python and NumPy, for the ACM IIT Roorkee Winter Open Projects 2026-27.

It stores vectors, finds the most similar ones with three similarity measures, and has two ways to search:

- **Brute force**: exact, compares the query with every vector.
- **IVF (Inverted File index)**: approximate, groups vectors into clusters with a K-means written from scratch and searches only the nearest clusters. Much faster, with a small, tunable loss in accuracy.

No FAISS, hnswlib, Annoy, ChromaDB or any other vector-search library is used. Only NumPy for the maths (plus matplotlib for graphs). The demo uses a pretrained text embedding model (`all-MiniLM-L6-v2`) only to turn sentences into vectors; all storing and searching is our own code.

## Features

- `VectorStore`: add one vector or many (`add_bulk`, all-or-nothing), exact top-K search, save and load to a `.npz` file
- Similarity measures: cosine similarity, dot product, Euclidean distance (single-pair and fast batch versions)
- `Kmeans`: written from scratch, vectorised with NumPy
- `IVFIndex`: build, search with a tunable `clusters_to_search`, save and load
- Command line tool (`cli.py`): `add`, `search`, `build-index`, `info`
- Semantic search demo over 157 facts with real text embeddings
- Benchmarks on synthetic data (1k, 10k, 100k vectors) and on real text embeddings (about 17,800 newsgroup posts), with CSV tables and graphs
- 30 automated tests (pytest)

Not implemented: HNSW, product quantisation, deleting vectors, metadata filtering.

## Install

Python 3.9 or newer.

```bash
git clone https://github.com/ashu-iitr/VectorForge.git
cd VectorForge
python -m venv .venv
source .venv/bin/activate
pip install numpy matplotlib pytest
# only needed for the demo and the real-embedding benchmark:
pip install sentence-transformers scikit-learn
```

Run every command below from the repository root (the `VectorForge` folder).

## Quick start (Python)

```python
import numpy as np
from store import VectorStore
from ivf import IVFIndex

store = VectorStore(dim=3)
store.add_bulk(["a", "b", "c"],
               np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=float))

query = np.array([1.0, 0.1, 0.0])
print(store.search(query, k=2, metric="cosine"))     # exact search
# [('a', 0.995...), ('c', 0.774...)]

index = IVFIndex(n_clusters=2)
index.build(["a", "b", "c"], np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=float))
print(index.search(query, k=2, clusters_to_search=2))  # approximate search

store.save("my_store")                      # writes my_store.npz
store = VectorStore.load("my_store.npz")
```

Metrics: `"cosine"` and `"dot"` (higher is better), `"euclidean"` (lower is better). Search returns a list of `(id, score)` pairs, best first.

## Command line

```bash
python cli.py add --store demo --id a --vector "1,0,0"
python cli.py add --store demo --id b --vector "0,1,0"
python cli.py add --store demo --id c --vector "1,1,0"
python cli.py info --store demo
python cli.py search --store demo --vector "1,0.1,0" --k 2
python cli.py build-index --store demo --out idx --n-clusters 2
python cli.py search --index idx --vector "1,0.1,0" --k 2 --nprobe 2
python cli.py --help
```

## Demo: semantic search

Search 157 short facts by meaning, not by keywords.

```bash
python demo/build_demo.py     # embeds demo/facts.txt and saves demo/facts_store.npz (downloads the model the first time)
python demo/search_demo.py    # type a question, press Enter on an empty line to quit
```

Try: `animal with blue blood`, `why ice floats`, `Indian festival of lights`.

## Tests

```bash
python -m pytest -v
```

30 tests covering similarity functions, the store, IVF correctness and recall, and save/load.

## Benchmarks

```bash
python benchmarks/run_benchmarks.py        # synthetic data: 1k, 10k, 100k vectors (a few minutes)
python benchmarks/embed_newsgroups.py      # once: embeds 20 Newsgroups with MiniLM (5 to 10 minutes)
python benchmarks/real_benchmarks.py       # real text embeddings
```

Results (CSV, Markdown table, PNG graphs) are saved in `benchmarks/results/`.

### Synthetic data (128 dimensions, 100 queries, top 10, cosine)

| N | Brute force (ms/query) | clusters_to_search | recall@10 | IVF (ms/query) | speedup |
|---|---|---|---|---|---|
| 10,000 | 1.406 | 4 | 1.000 | 0.136 | 10.4x |
| 100,000 | 14.650 | 8 | 0.993 | 0.821 | 17.8x |
| 100,000 | 14.650 | 16 | 1.000 | 1.545 | 9.5x |

IVF build time: 0.06 s (10k), 5.4 s (100k). Full table: `benchmarks/results/results.md`.

![Recall vs clusters searched](benchmarks/results/recall_vs_nprobe.png)
![Speed vs accuracy](benchmarks/results/speedup_vs_recall.png)

### Real text embeddings (20 Newsgroups, MiniLM, 384 dimensions, N = 17,786)

| clusters_to_search | recall@10 | query (ms) | speedup |
|---|---|---|---|
| brute force | 1.000 | 5.879 | 1.0x |
| 4 | 0.823 | 0.354 | 16.6x |
| 8 | 0.903 | 0.663 | 8.9x |
| 16 | 0.940 | 1.256 | 4.7x |
| 32 | 0.975 | 2.557 | 2.3x |
| 64 | 0.996 | 5.246 | 1.1x |

Real embeddings are less cleanly grouped than the synthetic data, so recall rises more gradually. See `DESIGN.md` for what this means.

![Recall on real data](benchmarks/results/real_recall_vs_nprobe.png)

## Project layout

```
store.py        VectorStore (exact search, save/load)
similarity.py   cosine, dot product, euclidean (single and batch)
kmeans.py       K-means from scratch
ivf.py          IVFIndex (approximate search, save/load)
cli.py          command line tool
demo/           semantic search demo (facts.txt, build_demo.py, search_demo.py)
benchmarks/     benchmark scripts and results/
tests/          pytest tests (verify_*.py are older print-style checks)
DESIGN.md       design decisions, complexity, trade-offs
```

## Design

See [DESIGN.md](DESIGN.md).

## Author

Ashutosh, B.Tech CSE, IIT Roorkee.
