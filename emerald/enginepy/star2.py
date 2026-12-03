"""Port of star2.m: vectorized Redheffer star product."""
import numpy as np


def star2(SA, SB):
    """Redheffer star product of two (N, N[, nSteps]) S-matrices.

    MATLAB stores pages on the 3rd axis; this port keeps that layout
    ((N, N, nSteps) arrays, or 2-D (N, N) for a single page) and returns
    the same shape as the inputs.
    """
    SA = np.asarray(SA)
    SB = np.asarray(SB)
    two_d = SA.ndim == 2
    if two_d:
        SA = SA[:, :, None]
        SB = SB[:, :, None]
    N, M, nSteps = SA.shape
    if N != M:
        raise ValueError('SA must be square')
    if SA.shape != SB.shape:
        raise ValueError('SA and SB must be the same size')
    n = N // 2

    # pages first for numpy batched linear algebra: (nSteps, n, n)
    def blocks(S):
        S = np.moveaxis(S, 2, 0)
        return S[:, :n, :n], S[:, :n, n:], S[:, n:, :n], S[:, n:, n:]

    S11A, S12A, S21A, S22A = blocks(SA)
    S11B, S12B, S21B, S22B = blocks(SB)

    I = np.broadcast_to(np.eye(n), (nSteps, n, n))

    # pageinv as in MATLAB (explicit inverse, LU based)
    F = np.linalg.inv(I - S11B @ S22A)
    G = np.linalg.inv(I - S22A @ S11B)

    S11 = S11A + (S12A @ F) @ (S11B @ S21A)
    S12 = (S12A @ F) @ S12B
    S21 = (S21B @ G) @ S21A
    S22 = S22B + (S21B @ G) @ (S22A @ S12B)

    result = np.concatenate([np.concatenate([S11, S12], axis=2),
                             np.concatenate([S21, S22], axis=2)], axis=1)
    result = np.moveaxis(result, 0, 2)
    if two_d:
        result = result[:, :, 0]
    return result
