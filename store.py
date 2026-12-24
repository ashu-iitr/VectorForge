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



store = VectorStore(dim=2)
store.add_bulk(["a", "b", "c"], [[1, 0], [0, 1], [1, 1]])
print(len(store))                  # 3

try:
    store.add_bulk(["d", "e"], [[5, 5], [1, 2, 3]])   # dusra vector galat
except ValueError as e:
    print("Error:", e)
print(len(store))                  # abhi bhi 3 ("d" add nahi hona chahiye)

try:
    store.add_bulk(["x", "x"], [[1, 1], [2, 2]])      # ID repeat
except ValueError as e:
    print("Error:", e)
print(len(store))                  # abhi bhi 3