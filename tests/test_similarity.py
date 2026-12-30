import numpy as np
import pytest
from similarity import (dot_product, euclidean_distance, cosine_similarity,
                        cosine_similarity_batch)

A = [1, 2, 3]
B = [4, 5, 6]


def test_dot_product():
    assert dot_product(A, B) == pytest.approx(32)


def test_euclidean_distance():
    assert euclidean_distance(A, B) == pytest.approx(5.196, abs=1e-3)


def test_cosine_known_value():
    assert cosine_similarity(A, B) == pytest.approx(0.9746, abs=1e-4)


def test_cosine_identical_vectors_is_one():
    assert cosine_similarity(A, A) == pytest.approx(1.0)


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        dot_product([1, 2, 3], [1, 2])


def test_cosine_zero_vector_raises():
    with pytest.raises(ValueError):
        cosine_similarity([0, 0, 0], A)


def test_batch_matches_single():
    matrix = np.array([[1, 2, 3], [4, 5, 6], [0, 1, 0]], dtype=float)
    q = np.array([1, 0, 1], dtype=float)
    expected = [cosine_similarity(row, q) for row in matrix]
    assert cosine_similarity_batch(matrix, q) == pytest.approx(expected)