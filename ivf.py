import numpy as np
from kmeans import Kmeans
from similarity import (dot_product_batch, euclidean_distance_batch, cosine_similarity_batch)

class IVFIndex :
    def __init__(self,n_clusters , max_iters = 100 , metric = "cosine"):
        self.n_clusters = n_clusters
        self.max_iters = max_iters
        self.metric = metric
        if self.n_clusters < 1:
            raise ValueError ("Number of cluster should be positive and integer")
        elif metric not in ("cosine" , "dot" , "euclidean"):
            raise ValueError("metric should belong to (cosine,dot,euclidean)")

        self.centroids = None
        self.lists = None
        self.ids = None
        self.vectors = None

    def build(self , ids,vectors):

        vectors = np.asarray(vectors , dtype=float)
        if vectors.ndim != 2:
            raise ValueError("vectors must be a 2-D array (N vectors, D values each)")
        elif len(ids)!=len(vectors):
            raise ValueError("Number of ids is not equal to number of vectors")
        elif len(set(ids)) != len(ids) :
            raise ValueError("This Id already exists")
        elif self.n_clusters > len(vectors):
            raise ValueError("n_clusters cannot be more than the number of vectors")


        km = Kmeans(n_clusters = self.n_clusters , max_iters=self.max_iters)
        cluster_group = km.fit_predict(vectors)

        lists=[]
        for i in range(self.n_clusters):
            rows = np.where(cluster_group == i)[0]
            lists.append(rows)

        self.centroids = km.centroids
        self.lists = lists
        self.ids = list(ids)
        self.vectors = vectors
    
    def search(self, query, k=5, clusters_to_search =1):

        if self.centroids is None:
            raise ValueError ("Index is not built yet. Call build() first.")

        query = np.asarray(query , dtype=float)

        if query.ndim != 1:
            raise ValueError("query should be of dimension 1")
        elif len(query) != self.vectors.shape[1]:
            raise ValueError(f"query must have {self.vectors.shape[1]} values, got {len(query)}")
        elif k<1:
            raise ValueError("k less than 1 is meaningless")
        elif clusters_to_search <1 :
            raise ValueError ("clusters_to_search less than 1 is meaningless")

        clusters_to_search = min(clusters_to_search, self.n_clusters)

        if self.metric == "cosine":
            score_fn = cosine_similarity_batch
            higher_is_better = True
        
        elif self.metric == "euclidean":
            score_fn = euclidean_distance_batch
            higher_is_better = False
        
        elif self.metric == "dot":
            score_fn = dot_product_batch
            higher_is_better = True

        final_score = []
        centroid_scores = score_fn(self.centroids, query)      
        order = np.argsort(centroid_scores)
        if higher_is_better:
            order = order[::-1]

        chosen = order[:clusters_to_search]

        candidate_rows = np.concatenate([self.lists[j] for j in chosen])
        
        if len(candidate_rows) == 0:
            return []
        
        candidate_score = score_fn(self.vectors[candidate_rows],query)

        order = np.argsort(candidate_score)
        if higher_is_better:
            order = order[::-1]
        order = order[:k]                                 # top K ke positions

        top_rows = candidate_rows[order]                  # asli row numbers
        top_scores = candidate_score[order]

        return [(self.ids[row], float(score)) for row, score in zip(top_rows, top_scores)]


    def save(self, path):
        labels = np.empty(len(self.ids), dtype=int)
        for j, rows in enumerate(self.lists):
            labels[rows] = j
        np.savez(path,
                centroids=self.centroids,
                labels=labels,
                ids=np.array(self.ids),
                vectors=self.vectors,
                n_clusters=self.n_clusters,
                metric=self.metric)

    @classmethod
    def load(cls, path):
        data = np.load(path)
        index = cls(n_clusters=int(data["n_clusters"]), metric=str(data["metric"]))
        index.centroids = data["centroids"]
        index.vectors = data["vectors"]
        index.ids = data["ids"].tolist()
        labels = data["labels"]
        index.lists = [np.where(labels == j)[0] for j in range(index.n_clusters)]
        return index
        
if __name__ == "__main__":
    from store import VectorStore
    import numpy as np

    data = np.random.rand(2000, 32)
    ids = [f"v{i}" for i in range(2000)]
    q = np.random.rand(32)

    brute = VectorStore(dim=32)
    brute.add_bulk(ids, data)

    idx = IVFIndex(n_clusters=20)
    idx.build(ids, data)

    bf  = brute.search(q, k=10, metric="cosine")
    ivf = idx.search(q, k=10, clusters_to_search=20)

    print([a for a, _ in bf] == [a for a, _ in ivf])                      # True
    print(np.allclose([s for _, s in bf], [s for _, s in ivf]))           # True

    print("Brute force IDs:", [a for a, _ in bf])
    print("IVF IDs:       ", [a for a, _ in ivf])   