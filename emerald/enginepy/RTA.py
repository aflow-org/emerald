"""Port of RTA.m: reflectance, transmittance, absorptance and complex r per order."""
import numpy as np

from .lookup_epsilon import lookup_epsilon
from .SMatrix import SMatrix
from .boundarySMatrix import boundarySMatrix
from .joinMatrix4 import joinMatrix4
from .splitMatrix4 import splitMatrix4
from .star2 import star2
from . import parallel
from ..constants import EV_TO_K0


def _ldiv(A, B):
    """MATLAB A\\B."""
    return np.linalg.solve(A, B)


def _layer_stack(top_layers, interior_layers, bottom_layers, periods):
    """layers = [top_layers repmat(interior_layers, 1, periods) bottom_layers]."""
    return list(top_layers) + list(interior_layers) * int(periods) + list(bottom_layers)


def _key(value):
    """epsA/epsB key as a string ('' for empty, as MATLAB string(''))."""
    if value is None:
        return ''
    if isinstance(value, np.ndarray) and value.size == 0:
        return ''
    return str(value)


def RTA(Lambda, periods, materials, top_layers, interior_layers, bottom_layers,
        energy, kpar, eps_inc, eps_exit, halfnpw, pol='TM', n_jobs=1, eps_reg=1e-3,
        method='fast'):
    """[R, T, A, signs, SGlobal, rAll] as returned by RTA.m.

    Inputs as for the MATLAB engine (see EMERALD_MAP.md 2.2): materials resolved on the
    energy grid (prepare_epsilon), layer lists of dicts {'epsA', 'epsB', 'thickness' [nm],
    'type', 'fg'}, energy [eV] and kpar [1/m] arrays of the same length.
    eps_inc: incidence half space (next to the top layers, "R" port); eps_exit: exit half space
    ("T" port). RTA.m takes them as (eps_in, eps_out) = (exit, incidence).

    Output shapes follow MATLAB: R, T (Nw, 1); A (Nw, max(N, 1)); signs (1, Nw);
    SGlobal: global S-matrix of the LAST energy point (4Nh x 4Nh); rAll: dict with
    rx, ry, rz (Nw, Nh, Npol), the trailing singleton dropped when Npol == 1, and
    kx (Nw, Nh).

    R and T are normalized by the incident power flux (see _incident_flux); for an
    evanescent incident wave (kpar > k0*sqrt(eps_inc)) they are NaN.

    n_jobs (Python only): number of worker processes over energy points (1 = serial,
    -1 = all cores). Results are identical and in the same order.
    eps_reg (Python only): artificial loss added to the layer permittivities, not to the half
    spaces eps_inc / eps_exit (MATLAB: fixed 1e-3);
    0 is meant for lossless test cases.
    method (Python only): 'fast' (vectorized over points, closed form for homogeneous layers,
    period doubling: enginepy/fast.py) or 'literal' (line-by-line port of RTA.m, kept as the
    reference implementation). They agree to round-off. SGlobal differs between the two by a
    change of eigenvector basis (the fast path uses W = I).
    """
    if pol is None or (isinstance(pol, str) and pol == ''):
        pol = 'TM'
    energy = np.atleast_1d(np.asarray(energy, dtype=float)).ravel()
    kpar = np.atleast_1d(np.asarray(kpar, dtype=float)).ravel()
    points = len(energy)

    if method == 'fast':
        from .fast import rta_points as func
    elif method == 'literal':
        func = _rta_points
    else:
        raise ValueError(f"method must be 'fast' or 'literal', not {method!r}")
    n_workers = parallel.resolve_n_jobs(n_jobs, points)
    if n_workers > 1:
        return parallel.run_chunked(func, n_workers, points,
                                    (Lambda, periods, materials, top_layers, interior_layers,
                                     bottom_layers, energy, kpar, eps_inc, eps_exit, halfnpw, pol,
                                     eps_reg),
                                    _merge_rta)
    out = func(Lambda, periods, materials, top_layers, interior_layers, bottom_layers,
               energy, kpar, eps_inc, eps_exit, halfnpw, pol, eps_reg, np.arange(points))
    return _finalize_rta(out)


def _rta_points(Lambda, periods, materials, top_layers, interior_layers, bottom_layers,
                energy, kpar, eps_inc, eps_exit, halfnpw, pol, eps_reg, idx):
    """Body of RTA.m for the energy points `idx` (0-based). Returns raw arrays."""
    nm = 1e-9
    conversion_factor = EV_TO_K0
    halfnpw = int(halfnpw)
    layers = _layer_stack(top_layers, interior_layers, bottom_layers, periods)
    thicknesses = np.array([float(l['thickness']) for l in layers], dtype=float)
    epsA_keys = [_key(s['epsA']) for s in layers]
    epsB_keys = [_key(s.get('epsB', '')) for s in layers]
    epsAint_keys = [_key(s['epsA']) for s in interior_layers]
    epsBint_keys = [_key(s.get('epsB', '')) for s in interior_layers]
    f = np.array([float(s['fg']) for s in layers], dtype=float)

    N = len(thicknesses)
    points = len(idx)
    k0 = energy * conversion_factor
    Lz = Lambda

    R = np.zeros(points)
    T = np.zeros(points)
    A = np.zeros((points, max(N, 1)))
    signs = np.zeros(points)

    pol_list, weights = resolve_polarization(pol)

    Nh = 2 * halfnpw + 1
    npol = len(pol_list)
    rx_all = np.full((points, Nh, npol), np.nan + 0j)
    ry_all = np.full((points, Nh, npol), np.nan + 0j)
    rz_all = np.full((points, Nh, npol), np.nan + 0j)
    kx_all = np.full((points, Nh), np.nan)

    SGlobal = None

    for jj, j in enumerate(idx):
        epsxA, epszA, epsxB, epszB = lookup_epsilon(materials, epsA_keys, epsB_keys, j)
        # The mode solver assumes the opposite sign convention for absorption
        epsxA = np.conj(epsxA) - 1j * eps_reg
        epsxB = np.conj(epsxB) - 1j * eps_reg
        epszA = np.conj(epszA) - 1j * eps_reg
        epszB = np.conj(epszB) - 1j * eps_reg
        _, _, _, epszB_int = lookup_epsilon(materials, epsAint_keys, epsBint_keys, j)
        signs[jj] = (np.prod(np.real(epszB_int)) > 0) * 2 - 1

        # uniaxial layers: eps_z enters the TM block (layerMatrix)
        data = [{'D': thicknesses[i] * nm, 'fg': f[i], 'epsA': epsxA[i], 'epsB': epsxB[i],
                 'epszA': epszA[i], 'epszB': epszB[i]}
                for i in range(N)]

        k0j = k0[j]
        kxj = kpar[j]
        if kxj == 0:
            # A negligible offset lifts the degeneracy without affecting physics.
            kxj = 1e-9 * k0j

        Stot, comp = SMatrix(data, Lambda, Lz, halfnpw, k0j, kxj)
        Kxn0 = comp['Kx'] / k0j
        # half spaces without eps_reg (2026-11-06, as RTA.m)
        STrB = boundarySMatrix(eps_exit, Kxn0, 'T')
        SRfB = boundarySMatrix(eps_inc, Kxn0, 'R')
        STr = joinMatrix4(STrB)
        SRf = joinMatrix4(SRfB)
        Wr = SRfB['W']
        Wt = STrB['W']

        SGlobal = star2(star2(SRf, Stot), STr)
        SG = splitMatrix4(SGlobal)

        delta = np.zeros(Nh)
        delta[halfnpw] = 1

        nt = SG['S11'].shape[0]
        I = np.eye(nt // 2)

        kx_all[jj, :] = np.diag(comp['Kx'])
        Kxn = Kxn0
        # MATLAB sqrt of a real matrix with negative entries returns complex (+i branch):
        # evaluate on complex values (imag = +0) to get the same branch.
        Kzr = -np.sqrt((eps_inc * I - Kxn ** 2).astype(complex)).T
        Kzt = np.sqrt((eps_exit * I - Kxn ** 2).astype(complex))
        # specular order of the incident wave (normalized kx, kz in the incidence medium)
        kx_inc = Kxn[halfnpw, halfnpw]
        kz_inc = -Kzr[halfnpw, halfnpw]

        Rj = 0.0
        Tj = 0.0
        for s in range(npol):
            px = pol_list[s][0]
            py = pol_list[s][1]
            source = np.concatenate([px * delta, py * delta])
            Cin = _ldiv(Wr, source)

            rt = Wr @ SG['S11'] @ Cin
            tt = Wt @ SG['S21'] @ Cin

            rx = rt[:nt // 2]
            ry = rt[nt // 2:]
            tx = tt[:nt // 2]
            ty = tt[nt // 2:]

            rz = _ldiv(-Kzr, Kxn @ rx)
            tz = _ldiv(-Kzt, Kxn @ tx)

            rq = np.abs(rx) ** 2 + np.abs(ry) ** 2 + np.abs(rz) ** 2
            tq = np.abs(tx) ** 2 + np.abs(ty) ** 2 + np.abs(tz) ** 2

            Pinc = _incident_flux(px, py, kx_inc, kz_inc)
            if Pinc > 0:
                Rj = Rj + weights[s] * np.sum(np.real(-Kzr) @ rq) / Pinc
                Tj = Tj + weights[s] * np.sum(np.real(Kzt) @ tq) / Pinc
            else:
                Rj = Tj = np.nan

            rx_all[jj, :, s] = rx
            ry_all[jj, :, s] = ry
            rz_all[jj, :, s] = rz

        R[jj] = Rj
        T[jj] = Tj
        if N > 0:
            A[jj, -1] = 1 - R[jj] - T[jj]

    return {'R': R, 'T': T, 'A': A, 'signs': signs, 'SGlobal': SGlobal,
            'rx': rx_all, 'ry': ry_all, 'rz': rz_all, 'kx': kx_all}


def _merge_rta(parts):
    """Concatenate the per-chunk outputs of _rta_points (chunks in order)."""
    out = {k: np.concatenate([p[k] for p in parts], axis=0)
           for k in ('R', 'T', 'A', 'signs', 'rx', 'ry', 'rz', 'kx')}
    out['SGlobal'] = parts[-1]['SGlobal']
    return _finalize_rta(out)


def _finalize_rta(out):
    """Give the outputs the MATLAB shapes."""
    R = out['R'].reshape(-1, 1)
    T = out['T'].reshape(-1, 1)
    A = out['A']
    signs = out['signs'].reshape(1, -1)
    rAll = {}
    for k in ('rx', 'ry', 'rz'):
        v = out[k]
        rAll[k] = v[:, :, 0] if v.shape[2] == 1 else v   # MATLAB drops a trailing singleton
    rAll['kx'] = out['kx']
    return R, T, A, signs, out['SGlobal'], rAll


def _incident_flux(px, py, kx_inc, kz_inc):
    """z power flux of the incident wave, in the units of the reflected/transmitted sums.

    The source fixes the tangential field (Ex, Ey) = (px, py) of the incident wave in the
    incidence medium; its full field has Ez = -kx*Ex/kz (TM part), so with the same
    Re(kz)*|E|^2 measure used for the scattered orders
        Pinc = Re(kz) * (|px|^2 * (1 + |kx|^2/|kz|^2) + |py|^2)
    (= eps/kz for TM, kz for TE, 1 at normal incidence; TM and TE carry no cross flux).
    It is 0 for an evanescent incident wave.
    """
    if np.real(kz_inc) <= 0:
        return 0.0
    return float(np.real(kz_inc) * (abs(px) ** 2 * (1 + abs(kx_inc) ** 2 / abs(kz_inc) ** 2)
                                    + abs(py) ** 2))


def resolve_polarization(pol):
    """Port of the local function resolve_polarization in RTA.m -> (pol_list, weights)."""
    if isinstance(pol, (str, np.str_)):
        key = str(pol).lower()
        if key in ('tm', 'p'):
            return [np.array([1.0, 0.0])], np.array([1.0])
        if key in ('te', 's'):
            return [np.array([0.0, 1.0])], np.array([1.0])
        if key in ('unpolarized', 'unpol', 'avg', 'average'):
            # Incoherent 50/50 mix: plain power average of two independent solves.
            return [np.array([1.0, 0.0]), np.array([0.0, 1.0])], np.array([0.5, 0.5])
        raise ValueError(
            f'RTA:UnknownPolarization: Unrecognized polarization "{pol}". Use \'TM\', \'TE\', '
            "'unpolarized', a numeric angle in degrees, or a 2-element [px py] vector.")
    arr = np.asarray(pol)
    if np.issubdtype(arr.dtype, np.number) and arr.size == 1:
        # MATLAB requires double/single here (cosd errors on int64); the Python port
        # accepts any real number. See tests/README.md issue 5.
        theta = float(arr.reshape(-1)[0].real)
        return [np.array([_cosd(theta), _sind(theta)])], np.array([1.0])
    if np.issubdtype(arr.dtype, np.number) and arr.size == 2:
        v = arr.reshape(2)
        nrm = np.sqrt(np.sum(np.abs(v) ** 2))
        if nrm == 0:
            raise ValueError('RTA:UnknownPolarization: Polarization vector [px py] cannot be zero.')
        return [v / nrm], np.array([1.0])
    raise ValueError('RTA:UnknownPolarization: Unsupported polarization specification.')


def _cosd(x):
    """MATLAB cosd: exact zeros at odd multiples of 90 degrees."""
    r = np.remainder(x, 360.0)
    if r % 90 == 0:
        return {0.0: 1.0, 90.0: 0.0, 180.0: -1.0, 270.0: 0.0}[float(r)]
    return float(np.cos(np.deg2rad(x)))


def _sind(x):
    """MATLAB sind: exact zeros at multiples of 180 degrees."""
    r = np.remainder(x, 360.0)
    if r % 90 == 0:
        return {0.0: 0.0, 90.0: 1.0, 180.0: 0.0, 270.0: -1.0}[float(r)]
    return float(np.sin(np.deg2rad(x)))
