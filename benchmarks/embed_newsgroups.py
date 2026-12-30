import os
import numpy as np
from sklearn.datasets import fetch_20newsgroups
from sentence_transformers import SentenceTransformer

HERE = os.path.dirname(os.path.abspath(__file__))

data = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"))
docs = [d.strip()[:500] for d in data.data if len(d.strip()) > 50]
print("documents:", len(docs))

model = SentenceTransformer("all-MiniLM-L6-v2" , device="cpu")
model.max_seq_length = 128
embeddings = model.encode(docs, batch_size=32, show_progress_bar=False)

np.save(os.path.join(HERE, "newsgroups_embeddings.npy"), embeddings)
print("saved", embeddings.shape)
