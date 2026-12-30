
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
                    
    if  mod_a ==0 or mod_b == 0:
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
    


# Speed-up

def _prepare_batch(matrix, q):
    matrix = np.asarray(matrix, dtype=float)
    q = np.asarray(q, dtype=float)
    if matrix.ndim != 2 or q.ndim != 1:
        raise ValueError("matrix must be 2-D and query must be 1-D")
    if matrix.shape[1] != q.shape[0]:
        raise ValueError(f"Vectors have {matrix.shape[1]} values but query has {q.shape[0]}")
    return matrix, q


def dot_product_batch(matrix, q):
    matrix, q = _prepare_batch(matrix, q)
    return np.sum(matrix * q, axis=1)


def euclidean_distance_batch(matrix, q):
    matrix, q = _prepare_batch(matrix, q)
    diff = matrix - q
    return np.sqrt(np.sum(diff * diff, axis=1))


def cosine_similarity_batch(matrix, q):
    matrix, q = _prepare_batch(matrix, q)
    dots = np.sum(matrix * q, axis=1)
    row_lengths = np.sqrt(np.sum(matrix * matrix, axis=1))
    q_length = np.sqrt(np.sum(q * q))

    denominator = row_lengths * q_length
    scores = np.zeros(len(matrix))               # zero vectors ka score 0
    nonzero = denominator != 0
    scores[nonzero] = dots[nonzero] / denominator[nonzero]
    return scores

if __name__ == "__main__":
    a = [1, 2, 3]
    b = [4, 5, 6,]
    print("dot_product(a, b):", dot_product(a, b))
    print("euclidean_distance(a, b):", euclidean_distance(a, b))
    print("cosine_similarity(a, b):", cosine_similarity(a, b))



