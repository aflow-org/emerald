"""Port of SpecularAmplitudes.m: raw complex specular rp0, rs0 and Kxn0."""
import numpy as np

from .lookup_epsilon import lookup_epsilon
from .SMatrix import SMatrix
from .boundarySMatrix import boundarySMatrix
from .joinMatrix4 import joinMatrix4
from .splitMatrix4 import splitMatrix4
from .star2 import star2
from .RTA import _layer_stack, _key, _ldiv
from . import parallel
from ..constants import EV_TO_K0


def SpecularAmplitudes(Lambda, periods, materials, top_layers, interior_layers, bottom_layers,
                       energy, kpar, eps_inc, eps_exit, halfnpw, n_jobs=1, method='fast'):
    """[rp0, rs0, Kxn0] (each (Nw, 1)) as returned by SpecularAmplitudes.m.

    eps_inc: incidence half space (next to the top layers, "R" port); eps_exit: exit half space
    ("T" port). SpecularAmplitudes.m takes them as (eps_in, eps_out) = (exit, incidence).
    Kxn0 is real (MATLAB returns a real double here); n_jobs and method as in RTA.
    """
    energy = np.atleast_1d(np.asarray(energy, dtype=float)).ravel()
    kpar = np.atleast_1d(np.asarray(kpar, dtype=float)).ravel()
    points = len(energy)
    args = (Lambda, periods, materials, top_layers, interior_layers, bottom_layers,
            energy, kpar, eps_inc, eps_exit, halfnpw)
    if method == 'fast':
        from .fast import spec_points as func
    elif method == 'literal':
        func = _spec_points
    else:
        raise ValueError(f"method must be 'fast' or 'literal', not {method!r}")
    n_workers = parallel.resolve_n_jobs(n_jobs, points)
    if n_workers > 1:
        return parallel.run_chunked(func, n_workers, points, args, _merge_spec)
    return _merge_spec([func(*args, np.arange(points))])


def _spec_points(Lambda, periods, materials, top_layers, interior_layers, bottom_layers,
                 energy, kpar, eps_inc, eps_exit, halfnpw, idx):
    nm = 1e-9
    conversion_factor = EV_TO_K0
    halfnpw = int(halfnpw)
    layers = _layer_stack(top_layers, interior_layers, bottom_layers, periods)
    thicknesses = np.array([float(l['thickness']) for l in layers], dtype=float)
    epsA_keys = [_key(s['epsA']) for s in layers]
    epsB_keys = [_key(s.get('epsB', '')) for s in layers]
    f = np.array([float(s['fg']) for s in layers], dtype=float)

    N = len(thicknesses)
    points = len(idx)
    k0 = energy * conversion_factor
    Lz = Lambda

    rp0 = np.zeros(points, dtype=complex)
    rs0 = np.zeros(points, dtype=complex)
    Kxn0 = np.zeros(points, dtype=complex)

    eps_reg = 1e-3

    for jj, j in enumerate(idx):
        epsxA, epszA, epsxB, epszB = lookup_epsilon(materials, epsA_keys, epsB_keys, j)
        epsxA = np.conj(epsxA) - 1j * eps_reg
        epsxB = np.conj(epsxB) - 1j * eps_reg
        epszA = np.conj(epszA) - 1j * eps_reg
        epszB = np.conj(epszB) - 1j * eps_reg

        # uniaxial layers: eps_z enters the TM block (layerMatrix)
        data = [{'D': thicknesses[i] * nm, 'fg': f[i], 'epsA': epsxA[i], 'epsB': epsxB[i],
                 'epszA': epszA[i], 'epszB': epszB[i]}
                for i in range(N)]

        k0j = k0[j]
        kxj = kpar[j]
        if kxj == 0:
            kxj = 1e-9 * k0j

        Stot, comp = SMatrix(data, Lambda, Lz, halfnpw, k0j, kxj)
        Kx0 = comp['Kx'] / k0j
        # half spaces without eps_reg (2026-11-06, as RTA.m)
        STrB = boundarySMatrix(eps_exit, Kx0, 'T')
        SRfB = boundarySMatrix(eps_inc, Kx0, 'R')
        STr = joinMatrix4(STrB)
        SRf = joinMatrix4(SRfB)
        Wr = SRfB['W']

        SGlobal = star2(star2(SRf, Stot), STr)
        SG = splitMatrix4(SGlobal)

        Nh = 2 * halfnpw + 1
        delta = np.zeros(Nh)
        delta[halfnpw] = 1
        nt = SG['S11'].shape[0]

        # Two coherent solves (p-source, s-source) reusing the same SGlobal
        r0 = np.zeros(2, dtype=complex)
        for s_idx in (1, 2):
            px = float(s_idx == 1)
            py = float(s_idx == 2)
            source = np.concatenate([px * delta, py * delta])
            Cin = _ldiv(Wr, source)
            rt = Wr @ SG['S11'] @ Cin
            rx = rt[:nt // 2]
            ry = rt[nt // 2:]
            if s_idx == 1:
                r0[s_idx - 1] = rx[halfnpw]
            else:
                r0[s_idx - 1] = ry[halfnpw]
        rp0[jj] = r0[0]
        rs0[jj] = r0[1]
        Kxn0[jj] = Kx0[halfnpw, halfnpw]
    return {'rp0': rp0, 'rs0': rs0, 'Kxn0': Kxn0}


def _merge_spec(parts):
    out = [np.concatenate([p[k] for p in parts]).reshape(-1, 1) for k in ('rp0', 'rs0', 'Kxn0')]
    out[2] = out[2].real   # Kxn0 is real in MATLAB (complex(zeros) assigned real values)
    return tuple(out)
