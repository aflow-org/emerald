"""Port of bands2D_main.m: complex band structure k_z(E, kx) of a z-periodic bilayer (plane waves)."""
import numpy as np

from .fourier1D_multi import fourier1D_multi
from .getG import getG
from .get_epsilon import get_epsilon
from .matD import matD
from .sort_vector import sort_vector

CONV_BANDS = 5067730     # eV -> 1/m as hard-coded in the MATLAB band code (not EV_TO_K0)


def _harmonics(P, Q):
    """Cp, Cq (N x N index differences), Vp, Vq: meshgrid(-P:P, -Q:Q) flattened column-major."""
    Mp, Mq = np.meshgrid(np.arange(-P, P + 1), np.arange(-Q, Q + 1))
    Vp, Vq = Mp.ravel(order='F'), Mq.ravel(order='F')
    Cp = Vp[:, None] - Vp[None, :]
    Cq = Vq[:, None] - Vq[None, :]
    return Cp, Cq, Vp, Vq


def _epsconv_z(coeffs, Cp, Cq, halfnpw):
    """Convolution matrix of a profile varying along z only: c_{Cq} where Cp == 0, else 0
    (epsTrasf(Pn+Cp, Qn+Cq) with only the row Pn filled)."""
    return np.where(Cp == 0, coeffs[halfnpw + Cq], 0)


def bands2D_main(energy, kx, epsilon_data, layers, fillingFactor, Lx, Lz, P, Q):
    """[atl, field, G] as bands2D_main.m (serial loop instead of parfor).

    atl (Nw, Nk): k_z / (2 pi / Lz) of the selected forward Bloch mode (sort_vector);
    field (Nw, Nk, N): its Hy harmonics (eigenvector, defined up to a phase); G (N, 2).
    Literal port: the profile is epsB.z of the first two layers (fraction fillingFactor of
    the second, as fourier1D_multi), isotropic, Laurent rule, k0 = E * 5067730.
    """
    energy = np.atleast_1d(np.asarray(energy, dtype=float)).ravel()
    kx = np.atleast_1d(np.asarray(kx, dtype=float)).ravel()
    P, Q = int(P), int(Q)
    xsteps, steps = len(kx), len(energy)
    halfnpw = 2 * max(P, Q) + 1
    epsA_keys = [l['epsA'] for l in layers]
    epsB_keys = [l['epsB'] for l in layers]
    _, epsB = get_epsilon(epsilon_data, energy, epsA_keys, epsB_keys)
    coeffs = fourier1D_multi(epsB['z'][:, 0], epsB['z'][:, 1], fillingFactor, 1, Lz, halfnpw, 4000)
    Tx = 2 * np.array([1.0, 0.0]) * np.pi / Lx
    Tz = 2 * np.array([0.0, 1.0]) * np.pi / Lz
    Cp, Cq, Vp, Vq = _harmonics(P, Q)
    N = len(Vp)
    G = getG(Vp, Vq, Tx, Tz)
    Gx, Gz = G[:, 0], G[:, 1]
    atl = np.zeros((steps, xsteps), dtype=complex)
    field = np.zeros((steps, xsteps, N), dtype=complex)
    for j in range(xsteps):
        for i in range(steps):
            epsconv = _epsconv_z(coeffs[i], Cp, Cq, halfnpw)
            k0 = energy[i] * CONV_BANDS
            matrix = matD(k0, Gx, Gz, kx[j], epsconv)
            D, V = np.linalg.eig(matrix)
            Ds = D * k0 / Tz[1]
            Ds2, index = sort_vector(Ds)
            atl[i, j] = Ds2[0]
            field[i, j, :] = V[3 * N:, index]
    return atl, field, G
