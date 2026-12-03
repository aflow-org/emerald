"""Port of get_epsilon.m: material permittivities of the band code, interpolated on an energy grid."""
import numpy as np


def _interp1_extrap(x, v, xq):
    """MATLAB interp1(x, v, xq, 'linear', 'extrap') for complex v (end segments extrapolated)."""
    x = np.asarray(x, dtype=float).ravel()
    v = np.asarray(v).ravel()
    xq = np.asarray(xq, dtype=float).ravel()
    k = np.clip(np.searchsorted(x, xq, side='right') - 1, 0, len(x) - 2)
    t = (xq - x[k]) / (x[k + 1] - x[k])
    return v[k] + t * (v[k + 1] - v[k])


def _interpolate_epsilon(energy, keys, data):
    N, M = len(keys), len(energy)
    eps = {'x': np.ones((M, N), dtype=complex), 'z': np.ones((M, N), dtype=complex)}
    for i, key in enumerate(keys):
        if key == '0':
            continue
        s = data[key]
        if int(s['type']) == 1 and M > 1:
            eps['x'][:, i] = _interp1_extrap(s['energy'], s['epsx'], energy)
            eps['z'][:, i] = _interp1_extrap(s['energy'], s['epsz'], energy)
        elif int(s['type']) == 1:
            m = int(np.argmin(np.abs(energy - np.asarray(s['energy'], dtype=float))))
            eps['x'][:, i] = np.atleast_1d(s['epsx'])[m]
            eps['z'][:, i] = np.atleast_1d(s['epsz'])[m]
        else:
            eps['x'][:, i] = np.atleast_1d(s['epsx'])[0]
            eps['z'][:, i] = np.atleast_1d(s['epsz'])[0]
    return eps


def get_epsilon(data, energy, epsA_keys, epsB_keys):
    """(epsA, epsB): dicts {'x', 'z'} of (M, N) complex arrays, M energies, N layers.

    data: materials dict (key -> {'energy', 'epsx', 'epsz', 'type'}); key '0' = vacuum (eps 1).
    Tabulated materials are interpolated linearly with extrapolation (MATLAB interp1 'extrap').
    """
    energy = np.atleast_1d(np.asarray(energy, dtype=float)).ravel()
    return (_interpolate_epsilon(energy, list(epsA_keys), data),
            _interpolate_epsilon(energy, list(epsB_keys), data))
