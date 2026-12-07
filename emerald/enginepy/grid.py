"""(kx, energy) grid driver for the Python RTA (Python-only helper, no MATLAB counterpart).

RTA takes one kpar per energy point, so a (Nk, Nw) grid is flattened into a single RTA
call (energy tiled Nk times, kx repeated Nw times, materials tiled accordingly) and the
outputs are reshaped back to (Nk, Nw, ...). This is the workload of near-field
reflection coefficients (one RTA per kx) as one call, and lets n_jobs parallelize
over kx and energy together.
"""
import numpy as np

from .RTA import RTA


def _tile_materials(materials, Nk):
    out = {}
    for key, m in materials.items():
        m2 = dict(m)
        for field in ('energy', 'epsx', 'epsz'):
            if field in m:
                m2[field] = np.tile(np.atleast_1d(m[field]), Nk)
        out[key] = m2
    return out


def rta_grid(Lambda, periods, materials, top_layers, interior_layers, bottom_layers,
             energy, kx, eps_inc, eps_exit, halfnpw, pol='TM', n_jobs=1, method='fast'):
    """RTA on every (kx[i], energy[j]) pair.

    materials must be resolved on `energy` (prepare_epsilon). Returns a dict with
    R, T (Nk, Nw); rx, ry, rz (Nk, Nw, Nh, Npol); kx_orders (Nk, Nw, Nh); signs (Nw,).
    For 'unpolarized', rx[..., halfnpw, 0] is r_TM and ry[..., halfnpw, 1] is r_TE.
    """
    energy = np.atleast_1d(np.asarray(energy, dtype=float)).ravel()
    kx = np.atleast_1d(np.asarray(kx, dtype=float)).ravel()
    Nw, Nk = len(energy), len(kx)
    e_flat = np.tile(energy, Nk)
    k_flat = np.repeat(kx, Nw)
    mats = _tile_materials(materials, Nk)
    R, T, A, signs, _, rAll = RTA(Lambda, periods, mats, top_layers, interior_layers,
                                  bottom_layers, e_flat, k_flat, eps_inc, eps_exit, halfnpw,
                                  pol, n_jobs=n_jobs, method=method)
    Nh = 2 * int(halfnpw) + 1

    def grid(v):
        v = np.asarray(v)
        if v.ndim == 2:
            v = v[:, :, None]
        return v.reshape(Nk, Nw, Nh, -1)

    return {'R': R.reshape(Nk, Nw), 'T': T.reshape(Nk, Nw), 'A': A[:, -1].reshape(Nk, Nw),
            'rx': grid(rAll['rx']), 'ry': grid(rAll['ry']), 'rz': grid(rAll['rz']),
            'kx_orders': rAll['kx'].reshape(Nk, Nw, Nh), 'signs': signs.reshape(Nk, Nw)[0]}
