import numpy as np
from similarity import dot_product , euclidean_distance , cosine_similarity


class VectorStore :

    def __init__(self,dim ):
        if not isinstance(dim, int) or dim < 1:
            raise ValueError("dim must be a positive integer")
        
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
    def __len__(self):
        return len(self.vector)

    def search (self,query,k=5, metric = "cosine"):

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

