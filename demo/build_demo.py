import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from sentence_transformers import SentenceTransformer
from store import VectorStore

with open(os.path.join(HERE, "facts.txt")) as f:
    facts = [line.strip() for line in f if line.strip()]

model = SentenceTransformer("all-MiniLM-L6-v2")
vectors = model.encode(facts, show_progress_bar= False)   # shape (157, 384)
ids = [str(i) for i in range(len(facts))]               # id = fact ki line number

store = VectorStore(dim=vectors.shape[1])
store.add_bulk(ids, vectors)
store.save(os.path.join(HERE, "facts_store"))
print(f"Saved {len(store)} facts with dimension {store.dim}")