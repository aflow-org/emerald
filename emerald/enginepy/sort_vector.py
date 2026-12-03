"""Port of sort_vector.m: forward Bloch solutions of the band code."""
import numpy as np


def sort_vector(A):
    """(result, index): A sorted by real part (stable, as MATLAB sort), upper half kept.

    result = the len(A)/2 values with the largest real part (ascending); index = position in A
    of the first of them (0-based; MATLAB: 1-based).
    """
    A = np.asarray(A).ravel()
    N = A.shape[0]
    sorted_indices = np.argsort(np.real(A), kind='stable')
    sorted_column = A[sorted_indices]
    index = int(sorted_indices[N // 2])
    result = sorted_column[N // 2:]
    return result, index
