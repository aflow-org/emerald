"""Port of bands1D.m: real photonic bands of a 1D (z) binary stack along a path in the (kx, kz) plane."""
import numpy as np
import scipy.linalg

from .fourier1D import fourier1D
from .getG import getG
from .bands2D_main import _harmonics, _epsconv_z, CONV_BANDS


def _is_hermitian(A):
    return np.array_equal(A, A.conj().T)


def bands1D(eps1, eps2, unit_cell, P, Q, relativePath):
    """res = {'energy': (steps, 3N) sorted band energies [eV] (Re, 0 below 1e-3), 'pbn'}.

    unit_cell: {'Lx', 'Lz'} [m]; relativePath: (steps, 2) points in units of (2pi/Lx, 2pi/Lz).
    Profile eps1 / eps2 with fraction 0.5 along z (fourier1D, 4000 samples). Generalized
    problem Kb^2 v = lambda eps v (3 field components): Cholesky path (eigh) when both matrices
    are Hermitian, as MATLAB eig(A, B), else QZ. pbn: index (0-based; MATLAB 1-based) of the
    first nonzero band at the path point round(steps/3).
    """
    Lx, Lz = float(unit_cell['Lx']), float(unit_cell['Lz'])
    P, Q = int(P), int(Q)
    conv = CONV_BANDS
    halfnpw = max(P, Q) * 2 + 1
    Tx = 2 * np.array([1.0, 0.0]) * np.pi / Lx
    Tz = 2 * np.array([0.0, 1.0]) * np.pi / Lz
    relativePath = np.atleast_2d(np.asarray(relativePath, dtype=float))
    path = np.column_stack([Tx, Tz]) @ relativePath.T
    steps = path.shape[1]
    coeffs = fourier1D(eps1, eps2, 0.5, 1, Lz, halfnpw, 4000)
    Cp, Cq, Vp, Vq = _harmonics(P, Q)
    N = len(Vp)
    epsconv = _epsconv_z(coeffs, Cp, Cq, halfnpw).astype(complex)
    epsconv2 = scipy.linalg.block_diag(epsconv, epsconv, epsconv)
    G = getG(Vp, Vq, Tx, Tz)
    Zn = np.zeros((N, N))
    energy = np.zeros((steps, 3 * N))
    for j in range(steps):
        K = G + path[:, j][None, :]
        Kx, Kz = np.diag(K[:, 0]), np.diag(K[:, 1])
        Kb = np.block([[Zn, -Kz, Zn], [Kz, Zn, -Kx], [Zn, Kx, Zn]])
        Kq = Kb @ Kb
        if _is_hermitian(Kq) and _is_hermitian(epsconv2):
            D = scipy.linalg.eigh(Kq, epsconv2, eigvals_only=True)
        else:
            D = scipy.linalg.eig(Kq, epsconv2, right=False)
        val = np.sqrt(-np.asarray(D, dtype=complex)) / conv
        val[np.real(val) < 1e-3] = 0
        energy[j, :] = np.real(val)
    en = np.sort(energy, axis=1)
    Z = np.sort(en[int(np.floor(steps / 3 + 0.5)) - 1, :])
    nz = np.flatnonzero(Z > 0)
    pbn = int(nz[0]) if nz.size else None
    return {'energy': en, 'pbn': pbn}
