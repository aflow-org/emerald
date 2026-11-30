"""Complex band structure k_z(E, kx) of a z-periodic stack of uniaxial layers by plane waves
(Python-only: the corrected counterpart of bands2D_main.m, see EMERALD_MAP.md 5.4).

Differences from bands2D_main / matD (literal port in bands2D_main.py):
* TM and TE are solved separately (they are decoupled for a z-only profile). matD.m couples them in
  one 4N matrix whose TE block reads 1j*eps - Kx^2 instead of 1j*(eps - Kx^2): its TE eigenvalues
  are sqrt(eps + 1j kx^2) (unphysical) and sort_vector often picks one of them.
* Any number of homogeneous uniaxial layers (eps_x in plane, eps_z along the stacking axis), with the
  exact Fourier coefficients of the piecewise-constant profile (no 4000-sample integral) and Li's
  factorization rules for a z-stratified medium: [[eps_x]] (Laurent) for D_x = eps_x E_x and
  D_y = eps_x E_y, [[1/eps_z]] (inverse rule) for E_z = D_z / eps_z.
* The Bloch mode is the forward solution (Im k_z > 0) in the first Brillouin zone (|Re k_z| <= pi/Lz)
  with the smallest Im k_z (the other forward eigenvalues are its copies k_z + m 2pi/Lz and truncation
  modes), instead of sort_vector's "smallest of the upper half by real part".
* k0 = E * EV_TO_K0 (5067730 in the MATLAB band code); kx = 0 is allowed.
Converges to bloch.bloch_kz (transfer matrix, exact) as Q grows (tests/python/test_bands.py).
"""
import numpy as np

from ..constants import EV_TO_K0, NM
from . import parallel

_BATCH = 64      # matrices per batched eig call (memory: _BATCH * (2N)^2 complex)


def fourier_coefficients(eps, thicknesses, M):
    """c_m (m = -M..M) of the piecewise-constant profile eps(z) over one period, with
    eps(z) = sum_m c_m exp(+i m 2pi z / Lz). eps: list of N arrays (Nw,) or scalars,
    thicknesses: N layer thicknesses (any length unit). Returns (Nw, 2M+1) complex."""
    t = np.asarray(thicknesses, dtype=float)
    L = t.sum()
    z = np.concatenate([[0.0], np.cumsum(t)]) / L                  # interfaces, in periods
    m = np.arange(-M, M + 1)
    # (1/L) int_{z_l}^{z_l+1} exp(-i m g z) dz, g = 2pi/L
    with np.errstate(divide='ignore', invalid='ignore'):
        w = (np.exp(-2j * np.pi * m[None, :] * z[1:, None]) - np.exp(-2j * np.pi * m[None, :] * z[:-1, None])) \
            / (-2j * np.pi * m[None, :])
    w[:, M] = t / L                                                 # m = 0: filling fractions
    E = np.array([np.broadcast_to(np.asarray(e, dtype=complex), np.shape(eps[0])) for e in eps])
    return np.einsum('l...,lm->...m', E, w)


def _toeplitz(c, Q):
    """[[f]]_{qq'} = c_{q'-q} for q, q' = -Q..Q from c (..., 4Q+1): harmonic q of a field is
    exp(i (k_z - G_q) z) (the +G_z diagonal of the eigenproblem), as in matD/bands2D_main."""
    q = np.arange(-Q, Q + 1)
    return c[..., (q[None, :] - q[:, None]) + 2 * Q]


def _matrices(ex, iez, k0, kx, Gz, pol):
    """(B, 2N, 2N) eigenproblem matrices (eigenvalues k_z / k0) for B points.
    ex, iez: (B, 4Q+1) coefficients of eps_x and 1/eps_z; k0, kx: (B,); Gz: (N,)."""
    N = Gz.size
    Q = (N - 1) // 2
    I = np.eye(N)
    gz = Gz[None, :] / k0[:, None]                                  # (B, N)
    kxn = (kx / k0)[:, None, None]
    Ex = _toeplitz(ex, Q)                                           # (B, N, N)
    A = np.zeros((k0.size, 2 * N, 2 * N), dtype=complex)
    idx = np.arange(N)
    A[:, idx, idx] = gz
    A[:, N + idx, N + idx] = gz
    if pol == 'p':          # [E_x; H_y]
        A[:, :N, N:] = 1j * (I - kxn ** 2 * _toeplitz(iez, Q))
        A[:, N:, :N] = -1j * Ex
    else:                   # [E_y; H_x]
        A[:, :N, N:] = -1j * I
        A[:, N:, :N] = 1j * (Ex - kxn ** 2 * I)
    return A


def _select(lam, k0, Lz):
    """Bloch k_z [1/m] from the eigenvalues lam (B, 2N) (units of k0): forward (Im >= 0), in the
    first Brillouin zone, least decaying. Returns (kz (B,), column index (B,))."""
    kz = lam * k0[:, None]
    g = 2 * np.pi / Lz
    tol = 1e-9 * np.abs(kz).max(axis=1, keepdims=True)
    fwd = (kz.imag > tol) | ((np.abs(kz.imag) <= tol) & (kz.real >= 0))
    zone = np.abs(kz.real) <= g / 2 * (1 + 1e-12)
    score = np.where(fwd & zone, kz.imag, np.inf)
    j = np.argmin(score, axis=1)
    out = kz[np.arange(kz.shape[0]), j]
    out[~np.isfinite(score[np.arange(kz.shape[0]), j])] = np.nan
    return out, j


def _solve(ex_c, iez_c, k0, kx, Gz, Lz, pol, field, idx):
    """Points idx of the flattened grid -> (kz (n,), Hy or Ey harmonics (n, N) or None)."""
    N = Gz.size
    kz = np.empty(idx.size, dtype=complex)
    fld = np.empty((idx.size, N), dtype=complex) if field else None
    for s in range(0, idx.size, _BATCH):
        b = idx[s:s + _BATCH]
        A = _matrices(ex_c[b], iez_c[b], k0[b], kx[b], Gz, pol)
        if field:
            lam, V = np.linalg.eig(A)
            kz[s:s + b.size], j = _select(lam, k0[b], Lz)
            fld[s:s + b.size] = V[np.arange(b.size), N:, j] if pol == 'p' else V[np.arange(b.size), :N, j]
        else:
            kz[s:s + b.size], _ = _select(np.linalg.eigvals(A), k0[b], Lz)
    return kz, fld


def _merge(parts):
    kz = np.concatenate([p[0] for p in parts])
    fld = None if parts[0][1] is None else np.concatenate([p[1] for p in parts])
    return kz, fld


def bloch_bands(energy, kx, eps_x, eps_z, thicknesses, Q, pol='p', field=False, n_jobs=1):
    """Complex Bloch wavevector of the infinite stack on the (kx, energy) grid.

    energy (Nw,) [eV]; kx (Nk,) [1/m]; eps_x, eps_z: per layer, (Nw,) arrays or scalars;
    thicknesses [nm]; Q: harmonics -Q..Q along z (N = 2Q+1); pol 'p' (TM) or 's' (TE).
    Returns dict: kz (Nk, Nw) complex [1/m] (Im >= 0, |Re| <= pi/Lz; NaN if no mode passes the
    selection), kz_norm = kz / (2 pi / Lz) (the `atl` of bands2D_main), Lz [nm], Gz (N,) [1/m],
    and with field=True 'field' (Nk, Nw, N): H_y (p) or E_y (s) harmonics h_q of the mode,
    H_y(z) = sum_q h_q exp(i (k_z - Gz_q) z) (eigenvector: unit norm of the full [E; H] vector,
    arbitrary phase).
    n_jobs: worker processes over the grid points (engine_py.parallel).
    """
    if pol in ('TM', 'p'):
        pol = 'p'
    elif pol in ('TE', 's'):
        pol = 's'
    else:
        raise ValueError("pol must be 'p'/'TM' or 's'/'TE'")
    energy = np.atleast_1d(np.asarray(energy, dtype=float)).ravel()
    kx = np.atleast_1d(np.asarray(kx, dtype=float)).ravel()
    Nw, Nk, Q = energy.size, kx.size, int(Q)
    Lz = float(np.sum(thicknesses)) * NM
    ex = np.broadcast_to(fourier_coefficients(eps_x, thicknesses, 2 * Q), (Nw, 4 * Q + 1))
    iez = np.broadcast_to(fourier_coefficients([1 / np.asarray(e, dtype=complex) for e in eps_z],
                                               thicknesses, 2 * Q), (Nw, 4 * Q + 1))
    Gz = np.arange(-Q, Q + 1) * 2 * np.pi / Lz
    # flattened (Nk, Nw) grid
    ex_f = np.tile(ex, (Nk, 1))
    iez_f = np.tile(iez, (Nk, 1))
    k0_f = np.tile(energy * EV_TO_K0, Nk)
    kx_f = np.repeat(kx, Nw)
    pts = Nk * Nw
    args = (ex_f, iez_f, k0_f, kx_f, Gz, Lz, pol, field)
    workers = parallel.resolve_n_jobs(n_jobs, pts)
    if workers == 1:
        kz, fld = _solve(*args, np.arange(pts))
    else:
        kz, fld = parallel.run_chunked(_solve, workers, pts, args, _merge)
    out = {'kz': kz.reshape(Nk, Nw), 'kz_norm': kz.reshape(Nk, Nw) * Lz / (2 * np.pi), 'Lz': Lz / NM, 'Gz': Gz}
    if field:
        out['field'] = fld.reshape(Nk, Nw, -1)
    return out
