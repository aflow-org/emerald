"""Port of splitMatrix4.m: split a 2-D matrix into its four blocks."""
import numpy as np


def splitMatrix4(M):
    """M (2-D) -> dict S11, S12, S21, S22 (split at floor(size/2), as in MATLAB)."""
    M = np.asarray(M)
    if M.ndim != 2:
        raise ValueError('splitMatrix4:InvalidInput: Input must be a 2D matrix.')
    rsplit = M.shape[0] // 2
    csplit = M.shape[1] // 2
    return {
        'S11': M[:rsplit, :csplit],
        'S12': M[:rsplit, csplit:],
        'S21': M[rsplit:, :csplit],
        'S22': M[rsplit:, csplit:],
    }
