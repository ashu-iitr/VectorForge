
import numpy as np

def prepare(a,b):
    a = np.asarray(a , dtype = float)
    b = np.asarray(b , dtype = float)
    if a.ndim != 1 or b.ndim != 1:
        raise ValueError("Both inputs must be 1D arrays.")
    else:
        return a,b

def dot_product(a, b):
    a, b = prepare(a, b)
    if len(a) != len(b):
        raise ValueError("Both inputs must have the same length.")
    else:
        return np.sum(a * b)
    
def cosine_similarity(a,b):
    a, b = prepare(a, b)
    mod_a = np.sqrt(np.sum( a*a))
    mod_b = np.sqrt(np.sum(b*b))

    x = len(a)
    y = len(b)
                    
    if x==0 or y== 0:
        raise ValueError("Cosine similarity is not defined for zero-length vectors.")
    else:
        return (dot_product(a,b) / (mod_a * mod_b))

def euclidean_distance(a, b):
    a,b = prepare(a,b)
    if len(a) != len(b):
            raise ValueError("Both inputs must have the same length.")
    else:
        diff = a-b
        return np.sqrt(np.sum(diff*diff))
    


if __name__ == "__main__":
    a = [1, 2, 3]
    b = [4, 5, 6,]
    print("dot_product(a, b):", dot_product(a, b))
    print("euclidean_distance(a, b):", euclidean_distance(a, b))
    print("cosine_similarity(a, b):", cosine_similarity(a, b))
