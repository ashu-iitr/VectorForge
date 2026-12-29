import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from sentence_transformers import SentenceTransformer
from store import VectorStore

with open(os.path.join(HERE, "facts.txt")) as f:
    facts = [line.strip() for line in f if line.strip()]

model = SentenceTransformer("all-MiniLM-L6-v2")
store = VectorStore.load(os.path.join(HERE, "facts_store.npz"))

print("Semantic search over 157 facts. Type a question (empty line to quit).")
while True:
    query = input("\nSearch: ").strip()
    if not query:
        break
    q_vec = model.encode(query)            
    results = store.search(q_vec, k=5, metric="cosine")                         
    for rank, (id_, score) in enumerate(results, start=1):
        print(f"{rank}. [{score:.3f}] {facts[int(id_)]}")   # id se fact ka text nikalo