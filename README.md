# VectorForge
VectorForge: a vector search engine built from scratch in Python. Exact and approximate nearest-neighbour search, with benchmarks. ACM IIT Roorkee Winter Open Project.


# VectorForge

A vector search engine built from scratch in Python, using only NumPy for numerical work.
Built for the ACM IIT Roorkee Winter Open Projects 2026-27.

## Status
Work in progress.

- [x] Vector storage with unique IDs and configurable dimension
- [x] Cosine similarity, Euclidean distance and dot product (from scratch)
- [x] Brute-force top-K search
- [ ] Bulk insertion
- [ ] ANN index (IVF)
- [ ] Save / load index
- [ ] CLI
- [ ] Benchmarks
- [ ] Demo application

## Installation
```bash
git clone <https://github.com/ashu-iitr/VectorForge.git>
cd VectorForge
python3 -m venv .venv
source .venv/bin/activate
pip install numpy
```

## Example usage
```python
from store import VectorStore

store = VectorStore(dim=2)
store.add("a", [1, 0])
store.add("b", [0, 1])
store.add("c", [1, 1])

print(store.search([1, 0], k=2, metric="cosine"))
# [('a', 1.0), ('c', 0.707...)]
```

## Metrics
- `cosine`: higher is more similar
- `dot`: higher is more similar
- `euclidean`: lower is more similar

## Project structure
- `similarity.py`: the three similarity / distance functions
- `store.py`: `VectorStore` (storage and brute-force search)
