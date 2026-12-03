"""Port of matD.m: matrix of the complex-k_z eigenproblem of a z-periodic medium (band code)."""
import numpy as np


def matD(k0, Gx, Gz, betaX, epsconv):
    """M (4N x 4N): eigenvalues = k_z / k0 of the Bloch modes at fixed betaX (in-plane k, 1/m).

    Gx, Gz: (N,) reciprocal vectors of the harmonics; epsconv: (N, N) convolution matrix.
    Literal port (isotropic medium: the same epsconv in every block, Laurent rule).
    """
    betaXn = betaX / k0
    Gxn = np.diag(np.asarray(Gx, dtype=float).ravel() / k0)
    Gzn = np.diag(np.asarray(Gz, dtype=float).ravel() / k0)
    I = np.eye(Gzn.shape[0])
    Z = np.zeros_like(Gzn)
    Kxn = betaXn * I - Gxn
    C12 = I - np.linalg.solve(epsconv.T, Kxn.T).T @ Kxn      # (Kxn/epsconv)*Kxn
    A = np.block([[Gzn, Z], [Z, Gzn]])
    B = np.block([[Z, 1j * epsconv - Kxn @ Kxn], [-1j * epsconv, Z]])
    C = np.block([[Z, 1j * C12], [-1j * I, Z]])
    return np.block([[A, C], [B, A]])
