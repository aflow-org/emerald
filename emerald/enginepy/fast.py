"""Fast (vectorized) RTA / SpecularAmplitudes core: same physics as the literal port.

Differences from the literal translation (results agree to round-off, see tests/python):
1. All energy points are solved together: arrays carry a leading point axis P.
2. Closed form for laterally homogeneous layers and for the half spaces. With the eigenvector
   basis W = I (any eigenbasis gives the same observables), P*Q of a homogeneous layer is
   diagonal, V = Q / Lambda is block anti-diagonal with diagonal blocks, and every block of the
   layer S-matrix (gap-reference formulation of SMatrix.m) is diagonal: the S-matrix reduces to
   independent 2x2 problems per harmonic and polarization, i.e. elementwise array operations.
   The gap modes use the same closed form (Wg = I) instead of MATLAB's permuted eigh basis.
3. Star products of diagonal S-matrices stay elementwise; consecutive homogeneous layers are
   combined in that form before meeting a grating layer (batched eig / solve).
4. Repeated periods by binary doubling (periodMultiplyer.m): log2(periods) star products.
An S-matrix is a tuple (S11, S12, S21, S22): either "diagonal" blocks (P, m) or full
blocks (P, m, m), with m = 2*Nh.
"""
import numpy as np

from .fourier1D_multi import _matlab_linspace, _square
from .RTA import _layer_stack, _key, resolve_polarization

NM = 1e-9
from ..constants import EV_TO_K0 as CONVERSION_FACTOR
FOURIER_STEPS = 400


# ------------------------------------------------------------------ S-matrix algebra

def _is_diag(S):
    return S[0].ndim == 2


def _to_full(S):
    if not _is_diag(S):
        return S
    m = S[0].shape[1]
    I = np.eye(m)
    return tuple(b[:, :, None] * I for b in S)


def _identity(P, m, diag=True):
    one, zero = np.ones((P, m), dtype=complex), np.zeros((P, m), dtype=complex)
    S = (zero, one, one, zero)
    return S if diag else _to_full(S)


def star(SA, SB):
    """Redheffer star product (star2.m) of two S-matrices, batched over points."""
    if _is_diag(SA) and _is_diag(SB):
        A11, A12, A21, A22 = SA
        B11, B12, B21, B22 = SB
        F = 1.0 / (1.0 - B11 * A22)                    # = G for diagonal blocks
        return (A11 + A12 * F * B11 * A21,
                A12 * F * B12,
                B21 * F * A21,
                B22 + B21 * F * A22 * B12)
    A11, A12, A21, A22 = _to_full(SA)
    B11, B12, B21, B22 = _to_full(SB)
    I = np.eye(A11.shape[1])
    F = np.linalg.inv(I - B11 @ A22)
    G = np.linalg.inv(I - A22 @ B11)
    return (A11 + (A12 @ F) @ (B11 @ A21),
            (A12 @ F) @ B12,
            (B21 @ G) @ A21,
            B22 + (B21 @ G) @ (A22 @ B12))


def star_chain(Ss, P, m):
    """S_1 * S_2 * ... (left to right); identity for an empty list."""
    out = _identity(P, m)
    for S in Ss:
        out = star(out, S)
    return out


def period_power(S, periods, P, m):
    """S * S * ... (periods times) by binary doubling, as periodMultiplyer.m."""
    out = _identity(P, m, diag=_is_diag(S))
    SB = S
    bits = bin(int(periods))[2:]
    for i in range(len(bits) - 1, -1, -1):
        if bits[i] == '1':
            out = star(out, SB)
        if i > 0:
            SB = star(SB, SB)
    return out


# ------------------------------------------------------------------ layers

def _gap_modes(Kxn):
    """Closed-form gap (vacuum) modes, W = I: lambda and the two diagonal blocks of V."""
    lam = np.sqrt((Kxn ** 2 - 1).astype(complex))
    Va = (1 - Kxn ** 2) / lam                           # top-right block of V
    Vb = -1 / lam                                       # bottom-left block of V
    return lam, Va, Vb


def _homog_modes(epsx, epsz, Kxn):
    """Homogeneous uniaxial medium (epsx, epsz: (P, 1)) with W = I.

    P*Q = diag(epsx*(Kx^2/epsz - 1), Kx^2 - epsx): first block TM (Ex), second TE (Ey).
    V = Q / Lambda: top-right block Va = (epsx - Kx^2)/lam_TE (TE columns), bottom-left
    block Vb = -epsx/lam_TM (TM columns). Returns (lam_TM, lam_TE, Va, Vb).
    """
    lam_tm = np.sqrt(epsx * (Kxn ** 2 / epsz - 1))
    lam_te = np.sqrt(Kxn ** 2 - epsx)
    return lam_tm, lam_te, (epsx - Kxn ** 2) / lam_te, -epsx / lam_tm


def homogeneous_layer(epsx, epsz, D, k0, Kxn, gap):
    """Diagonal S-matrix of a homogeneous layer (SMatrix.m formulas with W = Wg = I)."""
    lam_tm, lam_te, Va, Vb = _homog_modes(epsx, epsz, Kxn)
    _, Vga, Vgb = gap
    d = np.concatenate([Vgb / Vb, Vga / Va], axis=1)  # diag(V \ Vg)
    lam2 = np.concatenate([lam_tm, lam_te], axis=1)
    A = 1 + d
    B = 1 - d
    X = np.exp(-lam2 * k0[:, None] * D)
    Dm = X * X * B / A
    den = A - Dm * B
    S11 = (Dm * A - B) / den
    S12 = X * (A - B * B / A) / den
    return (S11, S12, S12, S11)


def boundary(eps, Kxn, gap, mode):
    """Diagonal half-space S-matrix (boundarySMatrix.m with W = W0 = I)."""
    _, _, Va, Vb = _homog_modes(eps, eps, Kxn)
    _, Vga, Vgb = gap
    e = np.concatenate([Vb / Vgb, Va / Vga], axis=1)  # diag(V0 \ V)
    A = 1 + e
    B = 1 - e
    if mode == 'R':
        return (-B / A, 2 / A, (A - B * B / A) / 2, B / A)
    return (B / A, (A - B * B / A) / 2, 2 / A, -B / A)


def _fourier_weights(f, Lambda, halfnpw2):
    """Integrals of fourier1D_multi.m split as c_p = eps1*I0_p + (eps2 - eps1)*I1_p."""
    x = _matlab_linspace(0.0, Lambda, FOURIER_STEPS)
    s = (_square(2 * np.pi * x / Lambda, f * 100) + 1) / 2
    w = np.zeros_like(x)
    dx = np.diff(x)
    w[:-1] += dx / 2
    w[1:] += dx / 2                                     # trapz weights
    p = np.arange(-halfnpw2, halfnpw2 + 1)
    Ep = np.exp(1j * (2 * np.pi / Lambda) * p[:, None] * x[None, :])
    return (Ep @ w) / Lambda, (Ep @ (w * s)) / Lambda


def grating_layer(epsA, epsB, epszA, epszB, fg, D, k0, Kxn, gap, Lambda, halfnpw, fw_cache):
    """Full S-matrix of a binary grating layer (Laurent rule for eps_x and eps_z),
    batched eig/solve."""
    Pn, Nh = Kxn.shape
    m = 2 * Nh
    key = (float(fg), float(Lambda), int(halfnpw))
    if key not in fw_cache:
        fw_cache[key] = _fourier_weights(fg, Lambda, 2 * halfnpw)
    I0, I1 = fw_cache[key]
    c = epsA * I0[None, :] + (epsB - epsA) * I1[None, :]       # (P, 4h+1)
    cz = epszA * I0[None, :] + (epszB - epszA) * I1[None, :]
    v = np.arange(-halfnpw, halfnpw + 1)
    toeplitz = (v[:, None] - v[None, :]) + 2 * halfnpw
    epsconv = c[:, toeplitz]                                    # (P, Nh, Nh)
    epszconv = cz[:, toeplitz]
    Kx = Kxn[:, :, None] * np.eye(Nh)                           # diag(Kxn) per point
    I = np.broadcast_to(np.eye(Nh), (Pn, Nh, Nh))
    Z = np.zeros((Pn, Nh, Nh))
    # P = [0, I - Kx epsz^-1 Kx; -I, 0], Q = [0, eps - Kx^2; -eps, 0]
    KeK = np.linalg.solve(np.swapaxes(epszconv, 1, 2), np.swapaxes(Kx, 1, 2)).swapaxes(1, 2) @ Kx
    Pm = np.block([[Z, I - KeK], [-I, Z]])
    Qm = np.block([[Z, epsconv - Kx @ Kx], [-epsconv, Z]])
    lam2, W = np.linalg.eig(Pm @ Qm)
    lam = np.sqrt(lam2.astype(complex))
    V = (Qm @ W) / lam[:, None, :]
    _, Vga, Vgb = gap
    Vg = np.zeros((Pn, m, m), dtype=complex)
    Vg[:, :Nh, Nh:] = Vga[:, :, None] * np.eye(Nh)
    Vg[:, Nh:, :Nh] = Vgb[:, :, None] * np.eye(Nh)
    Wi = np.linalg.inv(W)
    ViVg = np.linalg.solve(V, Vg)
    A = Wi + ViVg
    B = Wi - ViVg
    X = np.exp(-lam * k0[:, None] * D)                          # diagonal of X
    Dm = X[:, :, None] * (B @ np.linalg.solve(A, X[:, :, None] * np.eye(m)))
    den = A - Dm @ B
    S11 = np.linalg.solve(den, Dm @ A - B)
    BAi = np.linalg.solve(np.swapaxes(A, 1, 2), np.swapaxes(B, 1, 2)).swapaxes(1, 2)
    S12 = np.linalg.solve(den, X[:, :, None] * np.eye(m)) @ (A - BAi @ B)
    return (S11, S12, S12, S11)


# ------------------------------------------------------------------ stack

def _eps_matrix(materials, keys_A, keys_B, idx):
    """epsx, epsz of A and B per point and layer -> four (P, N) arrays (lookup_epsilon,
    vectorized): epsxA, epsxB, epszA, epszB."""
    P = len(idx)
    out = [np.zeros((P, len(keys_A)), dtype=complex) for _ in range(4)]
    for i, (ka, kb) in enumerate(zip(keys_A, keys_B)):
        ma = materials[ka]
        mb = ma if kb == '' else materials[kb]
        out[0][:, i] = np.atleast_1d(ma['epsx'])[idx]
        out[1][:, i] = np.atleast_1d(mb['epsx'])[idx]
        out[2][:, i] = np.atleast_1d(ma['epsz'])[idx]
        out[3][:, i] = np.atleast_1d(mb['epsz'])[idx]
    return out


def global_smatrix(Lambda, periods, materials, top_layers, interior_layers, bottom_layers,
                   energy, kpar, eps_in, eps_out, halfnpw, eps_reg, idx):
    """SGlobal = SRf * Stot * STr for the points idx -> (SG, Kxn, k0, signs)."""
    halfnpw = int(halfnpw)
    idx = np.asarray(idx)
    P = len(idx)
    Nh = 2 * halfnpw + 1
    m = 2 * Nh
    k0 = energy[idx] * CONVERSION_FACTOR
    kx = kpar[idx].astype(float).copy()
    kx[kx == 0] = 1e-9 * k0[kx == 0]                   # kpar = 0 offset (RTA.m)
    Gx = 2 * np.pi / Lambda * np.arange(-halfnpw, halfnpw + 1)
    Kx = kx[:, None] - Gx[None, :]
    Kxn = Kx / k0[:, None]
    gap = _gap_modes(Kxn)
    fw_cache = {}

    def block_S(layers):
        """Star product of a layer sequence (diagonal while the layers are homogeneous)."""
        if not layers:
            return _identity(P, m)
        kA = [_key(s['epsA']) for s in layers]
        kB = [_key(s.get('epsB', '')) for s in layers]
        epsA, epsB, epszA, epszB = (np.conj(e) - 1j * eps_reg
                                    for e in _eps_matrix(materials, kA, kB, idx))
        S = _identity(P, m)
        for i, l in enumerate(layers):
            D = float(l['thickness']) * NM
            fg = float(l['fg'])
            if fg < 1:
                SL = grating_layer(epsA[:, i:i + 1], epsB[:, i:i + 1], epszA[:, i:i + 1],
                                   epszB[:, i:i + 1], fg, D, k0, Kxn, gap, Lambda, halfnpw,
                                   fw_cache)
            else:
                SL = homogeneous_layer(epsA[:, i:i + 1], epszA[:, i:i + 1], D, k0, Kxn, gap)
            S = star(S, SL)
        return S

    S_top = block_S(list(top_layers))
    S_cell = block_S(list(interior_layers))
    S_bot = block_S(list(bottom_layers))
    Stot = star(star(S_top, period_power(S_cell, periods, P, m)), S_bot)

    # half spaces without eps_reg (2026-11-06, as RTA.m)
    eps_t = np.full((P, 1), eps_in, dtype=complex)
    eps_r = np.full((P, 1), eps_out, dtype=complex)
    STr = boundary(eps_t, Kxn, gap, 'T')
    SRf = boundary(eps_r, Kxn, gap, 'R')
    SG = star(star(SRf, Stot), STr)

    kA = [_key(s['epsA']) for s in interior_layers]
    kB = [_key(s.get('epsB', '')) for s in interior_layers]
    epszB = _eps_matrix(materials, kA, kB, idx)[3]
    signs = (np.prod(np.real(epszB), axis=1) > 0) * 2.0 - 1
    return SG, Kx, Kxn, signs


def _incident_flux_v(px, py, kx_inc, kz_inc):
    """Vectorized RTA._incident_flux (0 for evanescent incidence)."""
    kzr = np.real(kz_inc)
    with np.errstate(divide='ignore', invalid='ignore'):
        P = kzr * (abs(px) ** 2 * (1 + np.abs(kx_inc) ** 2 / np.abs(kz_inc) ** 2) + abs(py) ** 2)
    return np.where(kzr > 0, P, 0.0)


def _apply(block, src):
    """block @ src for a diagonal (P, m) or full (P, m, m) block; src (m,)."""
    if block.ndim == 2:
        return block * src[None, :]
    return block @ src


def _sglobal_matrix(SG):
    """Full 4Nh x 4Nh SGlobal of the last point (basis W = I)."""
    S = _to_full(tuple(b[-1:] for b in SG))
    return np.block([[S[0][0], S[1][0]], [S[2][0], S[3][0]]])


def rta_points(Lambda, periods, materials, top_layers, interior_layers, bottom_layers,
               energy, kpar, eps_in, eps_out, halfnpw, pol, eps_reg, idx):
    """Fast equivalent of RTA._rta_points (same raw outputs)."""
    halfnpw = int(halfnpw)
    Nh = 2 * halfnpw + 1
    layers = _layer_stack(top_layers, interior_layers, bottom_layers, periods)
    N = len(layers)
    P = len(idx)
    SG, Kx, Kxn, signs = global_smatrix(Lambda, periods, materials, top_layers, interior_layers,
                                        bottom_layers, energy, kpar, eps_in, eps_out, halfnpw,
                                        eps_reg, idx)
    pol_list, weights = resolve_polarization(pol)
    npol = len(pol_list)
    kzr = np.sqrt((eps_out - Kxn ** 2).astype(complex))     # = -Kzr (diagonal)
    kzt = np.sqrt((eps_in - Kxn ** 2).astype(complex))      # = Kzt
    kx_inc = Kxn[:, halfnpw]
    kz_inc = kzr[:, halfnpw]

    delta = np.zeros(Nh)
    delta[halfnpw] = 1
    R = np.zeros(P)
    T = np.zeros(P)
    rx_all = np.empty((P, Nh, npol), dtype=complex)
    ry_all = np.empty_like(rx_all)
    rz_all = np.empty_like(rx_all)
    for s in range(npol):
        px, py = pol_list[s]
        src = np.concatenate([px * delta, py * delta])
        rt = _apply(SG[0], src)
        tt = _apply(SG[2], src)
        rx, ry = rt[:, :Nh], rt[:, Nh:]
        tx, ty = tt[:, :Nh], tt[:, Nh:]
        rz = Kxn * rx / kzr
        tz = -Kxn * tx / kzt
        rq = np.abs(rx) ** 2 + np.abs(ry) ** 2 + np.abs(rz) ** 2
        tq = np.abs(tx) ** 2 + np.abs(ty) ** 2 + np.abs(tz) ** 2
        Pinc = _incident_flux_v(px, py, kx_inc, kz_inc)
        with np.errstate(divide='ignore', invalid='ignore'):
            R += np.where(Pinc > 0, weights[s] * np.sum(kzr.real * rq, axis=1) / Pinc, np.nan)
            T += np.where(Pinc > 0, weights[s] * np.sum(kzt.real * tq, axis=1) / Pinc, np.nan)
        rx_all[:, :, s] = rx
        ry_all[:, :, s] = ry
        rz_all[:, :, s] = rz
    A = np.zeros((P, max(N, 1)))
    if N > 0:
        A[:, -1] = 1 - R - T
    return {'R': R, 'T': T, 'A': A, 'signs': signs, 'SGlobal': _sglobal_matrix(SG),
            'rx': rx_all, 'ry': ry_all, 'rz': rz_all, 'kx': Kx}


def spec_points(Lambda, periods, materials, top_layers, interior_layers, bottom_layers,
                energy, kpar, eps_in, eps_out, halfnpw, idx, eps_reg=1e-3):
    """Fast equivalent of SpecularAmplitudes._spec_points."""
    halfnpw = int(halfnpw)
    Nh = 2 * halfnpw + 1
    SG, Kx, Kxn, _ = global_smatrix(Lambda, periods, materials, top_layers, interior_layers,
                                    bottom_layers, energy, kpar, eps_in, eps_out, halfnpw,
                                    eps_reg, idx)
    delta = np.zeros(Nh)
    delta[halfnpw] = 1
    rp = _apply(SG[0], np.concatenate([delta, 0 * delta]))[:, halfnpw]
    rs = _apply(SG[0], np.concatenate([0 * delta, delta]))[:, Nh + halfnpw]
    return {'rp0': rp, 'rs0': rs, 'Kxn0': Kxn[:, halfnpw].astype(complex)}
