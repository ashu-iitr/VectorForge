import numpy as np
from similarity import (dot_product, euclidean_distance, cosine_similarity,
                        dot_product_batch, euclidean_distance_batch, cosine_similarity_batch)

class VectorStore :

    def __init__(self,dim ):
        if not isinstance(dim, int) or dim < 1:
            raise ValueError("dim must be a positive integer")

        self._matrix = None
        self._ids = None
        self.dim = dim
        self.vector = {}

    def add(self,id,vector):

        vector = np.asarray(vector , dtype= float)

        if vector.ndim != 1:
            raise ValueError("This is not a vector")
        elif len(vector) != self.dim:
            raise ValueError (f"Vector must have {self.dim} values, got {len(vector)}")
        elif id in self.vector:
            raise ValueError (f"ID '{id}' already exists")
        else:
            self.vector[id] = vector

        self._matrix = None      # cache purana ho gaya
        self._ids = None

    def add_bulk(self,ids , vectors):
            if len(ids) != len(vectors):
                raise ValueError("ids and vectors must have the same length")
    
            new = {}
            for id,vector in zip(ids,vectors):
                vector = np.asarray(vector , dtype=float)
    
                if vector.ndim != 1 :
                    raise ValueError(f"ID '{id}': this is not a vector")
                elif len(vector) != self.dim:
                    raise ValueError(f"ID '{id}': vector must have {self.dim} values, got {len(vector)}")
                elif id in self.vector or id in new:
                    raise ValueError(f"ID '{id}' already exists")
                
                
                new[id]= vector
            self.vector.update(new)
            self._matrix = None      # cache purana ho gaya
            self._ids = None

    def __len__(self):
        return len(self.vector)

    def _build_matrix(self):     # <-- yahan paste karo
        if self._matrix is None:
            self._ids = list(self.vector.keys())
            self._matrix = np.array(list(self.vector.values()))


    def search_slow (self,query,k=5, metric = "cosine"):

        query = np.asarray(query , dtype= float)

        #query check
        if query.ndim != 1:
            raise ValueError("Given query is not a vector")
        
        elif len(query) != self.dim:
            raise ValueError(f"Vector must have {self.dim} values, got {len(query)}")

        # k check

        elif not isinstance(k, int) or k< 1:
            raise ValueError("K should be >= 1")
        
        elif metric not in ("cosine", "euclidean", "dot"):
            raise ValueError("No such metric found")

        #  metric chuno
        if metric == "cosine":
            score_fn = cosine_similarity
            higher_is_better = True

        elif metric == "euclidean":
            score_fn = euclidean_distance
            higher_is_better = False

        elif metric == "dot":
            score_fn = dot_product
            higher_is_better = True

        else:
            raise ValueError(f"Unknown metric '{metric}'. Use 'cosine', 'euclidean' or 'dot'")

        results = []
        for id,vec in self.vector.items():
            score = score_fn(query,vec)
            results.append((id,float(score)))
        
        sorted_results = sorted(results , key=lambda x: x[1], reverse=higher_is_better)

        
        return sorted_results[:k]


    def search(self, query, k=5, metric="cosine"):
        query = np.asarray(query, dtype=float)
        if query.ndim != 1:
            raise ValueError("Query must be a 1-dimensional vector")
        if len(query) != self.dim:
            raise ValueError(f"Query must have {self.dim} values, got {len(query)}")
        if not isinstance(k, int) or k < 1:
            raise ValueError("k must be an integer >= 1")

        if metric == "cosine":
            batch_fn = cosine_similarity_batch
            higher_is_better = True
        elif metric == "euclidean":
            batch_fn = euclidean_distance_batch
            higher_is_better = False
        elif metric == "dot":
            batch_fn = dot_product_batch
            higher_is_better = True
        else:
            raise ValueError(f"Unknown metric '{metric}'. Use 'cosine', 'euclidean' or 'dot'")

        if len(self.vector) == 0:
            return []

        self._build_matrix()
        scores = batch_fn(self._matrix, query)      # N scores, ek saath

        order = np.argsort(scores)                  # chhote se bade ke indexes
        if higher_is_better:
            order = order[::-1]                     # ulta: bade pehle
        top = order[:k]

        return [(self._ids[i], float(scores[i])) for i in top]



    def save(self, path):
        ids = list(self.vector.keys())
        if ids:
            matrix = np.array(list(self.vector.values()))
        else:
            matrix = np.empty((0, self.dim))
        np.savez(path, dim=self.dim, ids=np.array(ids), vectors=matrix)

    
    @classmethod
    def load(cls, path):
        data = np.load(path)
        store = cls(dim=int(data["dim"]))
        ids = data["ids"].tolist()
        if ids:
            store.add_bulk(ids, data["vectors"])
        return store