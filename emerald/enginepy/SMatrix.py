"""Port of SMatrix.m: total S-matrix of a layer stack (gap-reference formulation)."""
import numpy as np

from .precompute_indices import precompute_indices
from .getf import getf
from .fourier1D_multi import fourier1D_multi
from .get_epsconv import get_epsconv
from .layerMatrix import layerMatrix
from .star2 import star2


def _ldiv(A, B):
    """MATLAB A\\B."""
    return np.linalg.solve(A, B)


def _rdiv(B, A):
    """MATLAB B/A."""
    return np.linalg.solve(A.T, B.T).T


def SMatrix(data, Lx, Lz, halfnpw, k0, kx):
    """[Stot, comp] for a list of layer dicts {'D' [m], 'fg', 'epsA', 'epsB'[, 'epszA', 'epszB']}.

    epszA/epszB (eps_z, optional: default epsA/epsB = isotropic) enter the TM block.

    k0 is a scalar or an (M,) array of free-space wavenumbers; Stot has shape
    (4Nh, 4Nh, M) (pages on the last axis, as in MATLAB; squeezed to 2-D when M == 1,
    as MATLAB drops the trailing singleton). comp = {'Kx': diag(kx - Gx)}.
    Note: the Fourier transform of grating layers uses only the epsilon of the first
    energy step (get_epsconv takes page 1), as in MATLAB.
    """
    k0 = np.atleast_1d(np.asarray(k0, dtype=float))
    layers = len(data)
    fourier_steps = 400
    steps = len(k0)
    mu = 1
    Cp, Cq, _, _, G, Wg, Vg = precompute_indices(halfnpw, 0, Lx, Lz, kx, k0[0])
    Gx = G[:, 0]
    Kxv = kx - Gx
    Kx = np.diag(Kxv)
    comp = {'Kx': Kx}
    N = Cp.shape[0]
    I = np.eye(N)
    nb = 2 * N
    S0 = np.block([[np.zeros((nb, nb)), np.eye(nb)], [np.eye(nb), np.zeros((nb, nb))]])
    S0 = np.repeat(S0[:, :, None], steps, axis=2).astype(complex)
    Stot = S0
    for i in range(layers):
        el = data[i]
        fg = getf(el, 'fg', 1)
        if fg < 1:
            epsTrasf_1D = fourier1D_multi(el['epsA'], el['epsB'], el['fg'], 1, Lx,
                                          2 * halfnpw, fourier_steps)
            L = max(epsTrasf_1D.shape)          # MATLAB length()
            Lc = (L - 1) // 2 + 1               # 1-based
            epsTrasf = np.zeros((L, L, steps), dtype=complex)
            # epsTrasf(:, Lc, :) = epsTrasf_1D.'  (rows of epsTrasf_1D are energy steps)
            epsTrasf[:, Lc - 1, :] = epsTrasf_1D.T
            epsconv = get_epsconv(epsTrasf, Cp, Cq)
            if 'epszA' in el:
                # Same (Laurent) construction for eps_z
                epsTrasf_1Dz = fourier1D_multi(el['epszA'], el['epszB'], el['fg'], 1, Lx,
                                               2 * halfnpw, fourier_steps)
                epsTrasf = np.zeros((L, L, steps), dtype=complex)
                epsTrasf[:, Lc - 1, :] = epsTrasf_1Dz.T
                epszconv = get_epsconv(epsTrasf, Cp, Cq)
            else:
                epszconv = epsconv
        else:
            # reshape(el.epsA, 1, 1, []) .* I: with a scalar epsA this is epsA * I
            epsconv = np.asarray(el['epsA']).reshape(-1)[0] * I
            if 'epszA' in el:
                epszconv = np.asarray(el['epszA']).reshape(-1)[0] * I
            else:
                epszconv = epsconv
        SLayer = np.zeros(S0.shape, dtype=complex)
        for j in range(steps):
            Kxn = Kx / k0[j]
            W, V, Lamb = layerMatrix(epsconv, Kxn, mu, epszconv)
            # expm of a diagonal matrix = diag(exp(diag)) (MATLAB expm special-cases diagonals)
            X = np.diag(np.exp(np.diag(-Lamb * k0[j] * el['D'])))
            A = _ldiv(W, Wg) + _ldiv(V, Vg)
            B = _ldiv(W, Wg) - _ldiv(V, Vg)
            D = X @ B @ _ldiv(A, X)
            S11 = _ldiv(A - D @ B, D @ A - B)
            S12 = _ldiv(A - D @ B, X) @ (A - _rdiv(B, A) @ B)
            S21 = S12
            S22 = S11
            SLayer[:, :, j] = np.block([[S11, S12], [S21, S22]])
        Stot = star2(Stot, SLayer)
    if steps == 1:
        Stot = Stot[:, :, 0]
    return Stot, comp
