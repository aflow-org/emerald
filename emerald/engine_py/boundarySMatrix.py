"""Port of boundarySMatrix.m: half-space S-matrix against the gap reference."""
import numpy as np

from .layerMatrix import layerMatrix


def _ldiv(A, B):
    """MATLAB A\\B."""
    return np.linalg.solve(A, B)


def _rdiv(B, A):
    """MATLAB B/A = (A.'\\B.').'"""
    return np.linalg.solve(A.T, B.T).T


def boundarySMatrix(epsilon, Kxn, mode):
    """dict S11, S12, S21, S22, W for a half space of permittivity `epsilon`.

    mode 'R' (reflection side) or 'T' (transmission side). The vacuum reference uses
    the same Kxn as precompute_indices (gap W0, V0).
    """
    mu = 1
    Kxn = np.asarray(Kxn)
    I = np.eye(Kxn.shape[0])
    epsconv = I * epsilon
    W0, V0, _ = layerMatrix(I, Kxn, 1)
    W, V, _ = layerMatrix(epsconv, Kxn, mu)
    A = _ldiv(W0, W) + _ldiv(V0, V)
    B = _ldiv(W0, W) - _ldiv(V0, V)
    S = {'W': W}
    I = np.eye(A.shape[0])
    if mode == 'R':
        S['S11'] = -_ldiv(A, B)
        S['S12'] = _rdiv(2 * I, A)
        S['S21'] = (A - _rdiv(B, A) @ B) / 2
        S['S22'] = _rdiv(B, A)
    if mode == 'T':
        S['S22'] = -_ldiv(A, B)
        S['S21'] = _rdiv(2 * I, A)
        S['S12'] = (A - _rdiv(B, A) @ B) / 2
        S['S11'] = _rdiv(B, A)
    return S
