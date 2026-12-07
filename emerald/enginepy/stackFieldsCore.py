"""Port of stackFieldsCore.m: field maps in a 1D-periodic multilayer (one energy, one kpar).

Literal port, including the local functions regionModes, stepConvolution, forwardRoot,
slabS, interfaceS, portWaves. Conventions as in MATLAB (see stackFieldsCore.m, where the
half spaces are called eps_in / eps_out):
  * materials used as stored (Im eps > 0 = loss, exp(-i w t)), no eps_reg;
  * incidence half space eps_inc (next to the top layers), exit half space eps_exit;
  * TM: U = Hy (Z0*H), V = Ex, W = Ez; eps_x by the inverse (Li) rule, eps_z by Laurent;
  * TE: U = Ey, V = Hx, W = Hz; only eps_x is used;
  * Sz normalized by the incident flux: Inf/NaN for evanescent incidence (incident flux 0),
    exactly as MATLAB (tests/README.md, fields_TM_evanescent).
Outputs have the MATLAB shapes: x (1, nx), z (1, nz), fields (nx, nz), Sz (1, nz),
er (2, N+2).
"""
import numpy as np

from .fourier1D_multi import _matlab_linspace
from .get_epsconv import get_epsconv
from .lookup_epsilon import lookup_epsilon
from .precompute_indices import precompute_indices
from .splitMatrix4 import splitMatrix4
from .star2 import star2
from ..constants import EV_TO_K0

CONV = EV_TO_K0             # eV -> 1/m, same digits hard-coded in the MATLAB engine


def _linspace(d1, d2, n):
    """MATLAB linspace including n = 0 (empty) and n = 1 (returns d2)."""
    n = int(np.floor(n))
    if n < 1:
        return np.zeros(0)
    if n == 1:
        return np.array([float(d2)])
    return _matlab_linspace(d1, d2, n)


def _mround(x):
    """MATLAB round: halves away from zero (numpy rounds them to even)."""
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def _msqrt(x):
    """MATLAB sqrt: complex result for negative reals."""
    return np.sqrt(np.asarray(x, dtype=complex))


def _isdiag(A):
    return not np.any(A - np.diag(np.diag(A)))


def stackFieldsCore(pol, Lambda, periods, materials, top_layers, interior_layers,
                    bottom_layers, energy, kpar, eps_inc, eps_exit, halfnpw, nx, nzTot, extL):
    """[x, z, U, V, W, Sz, er] as stackFieldsCore.m (see the module docstring)."""
    pol = str(pol).upper()
    if pol not in ('TM', 'TE'):
        raise ValueError("stackFieldsCore:pol: pol must be 'TM' or 'TE'.")
    isTM = pol == 'TM'
    energy = float(np.asarray(energy).reshape(-1)[0])
    kpar = float(np.asarray(kpar).reshape(-1)[0])
    halfnpw = int(halfnpw)

    # ------------------------------------------------------------------ geometry
    stack = list(top_layers) + list(interior_layers) * int(periods) + list(bottom_layers)
    nLay = len(stack)
    tnm = np.array([float(s['thickness']) for s in stack])
    fillB = np.array([float(s['fg']) for s in stack])
    keyA = [str(s['epsA']) for s in stack]
    keyB = [str(s.get('epsB', '')) for s in stack]
    exA, ezA, exB, ezB = lookup_epsilon(materials, keyA, keyB, 0)

    thick = np.concatenate([[extL], tnm, [extL]]) * 1e-9      # region thicknesses [m]
    nReg = nLay + 2
    k0 = energy * CONV

    # ------------------------------------------------------- Floquet harmonics
    Cp, _, _, _, G, _, _ = precompute_indices(halfnpw, 0, Lambda, Lambda, kpar, k0)
    Kx = kpar - G[:, 0]
    Kn = np.diag(Kx / k0)
    nh = len(Kx)
    Id = np.eye(nh)
    p0 = halfnpw                                               # 0-based specular order

    # ------------------------------------------------- eigenmodes of each region
    modes = [None] * nReg
    modes[0] = regionModes(isTM, eps_inc, eps_inc, eps_inc, eps_inc, 0, Cp, halfnpw, Kn, Id)
    modes[-1] = regionModes(isTM, eps_exit, eps_exit, eps_exit, eps_exit, 0, Cp, halfnpw, Kn, Id)
    for i in range(nLay):
        modes[i + 1] = regionModes(isTM, exA[i], ezA[i], exB[i], ezB[i], fillB[i], Cp,
                                   halfnpw, Kn, Id)

    # ------------------------------- elementary S-matrices: slab, interface, ...
    nEl = 2 * nReg - 1
    el = [None] * nEl
    for r in range(nReg):
        el[2 * r] = slabS(modes[r]['beta'], k0 * thick[r], nh)
        if r < nReg - 1:
            el[2 * r + 1] = interfaceS(modes[r], modes[r + 1], Id)

    Z = np.zeros((nh, nh))
    Sid = np.block([[Z, Id], [Id, Z]])
    left = [None] * (nEl + 1)
    right = [None] * (nEl + 1)
    left[0] = Sid
    right[nEl] = Sid
    for k in range(nEl):
        left[k + 1] = star2(left[k], el[k])
    for k in range(nEl - 1, -1, -1):
        right[k] = star2(el[k], right[k + 1])

    # ------------------------------------------------------------- excitation
    amp = _msqrt(eps_inc) if isTM else 1.0
    src = np.zeros(nh, dtype=complex)
    src[p0] = amp * np.exp(-1j * modes[0]['beta'][p0] * k0 * thick[0])
    incFlux = np.real(modes[0]['Psi'][p0, p0]) * abs(amp) ** 2

    # ------------------------------------------- mode amplitudes in every region
    fwd = np.zeros((nh, nReg), dtype=complex)
    bwd = np.zeros((nh, nReg), dtype=complex)
    for r in range(nReg):
        fwd[:, r], _ = portWaves(left[2 * r], right[2 * r], src, Id)
        _, bwd[:, r] = portWaves(left[2 * r + 1], right[2 * r + 1], src, Id)

    # ---------------------------------------------------------- field sampling
    nzReg = _mround(nzTot * thick / np.sum(thick)).astype(int)
    nzAll = int(np.sum(nzReg))
    nx = int(nx)
    x = _linspace(-Lambda / 2, Lambda / 2, nx)
    toX = np.exp(1j * x[:, None] * Kx[None, :])               # nx x nh

    U = np.zeros((nx, nzAll), dtype=complex)
    V = np.zeros((nx, nzAll), dtype=complex)
    W = np.zeros((nx, nzAll), dtype=complex)
    Sz = np.zeros(nzAll)
    z = np.zeros(nzAll)
    vSign = 1 if isTM else -1                                  # TE: Hx = -Psi*(...)

    col = 0
    zTop = 0.0
    for r in range(nReg):
        m = modes[r]
        zl = _linspace(0, thick[r], nzReg[r])
        cols = slice(col, col + nzReg[r])
        if nzReg[r] > 0:
            kb = 1j * k0 * m['beta']
            down = np.exp(kb[:, None] * zl[None, :])            # nh x nz
            up = np.exp(kb[:, None] * (thick[r] - zl)[None, :])
            uh = m['Phi'] @ (down * fwd[:, r:r + 1] + up * bwd[:, r:r + 1])
            vh = m['Psi'] @ (down * fwd[:, r:r + 1] - up * bwd[:, r:r + 1])
            wh = m['Wop'] @ uh
            U[:, cols] = toX @ uh
            V[:, cols] = vSign * (toX @ vh)
            W[:, cols] = toX @ wh
            with np.errstate(divide='ignore', invalid='ignore'):
                Sz[cols] = np.real(np.sum(np.conj(uh) * vh, axis=0)) / incFlux
            z[cols] = zTop + zl
        col += nzReg[r]
        zTop += thick[r]

    eB = np.real(ezB) if isTM else np.real(exB)
    er = np.vstack([np.concatenate([[0.0], eB, [0.0]]), thick])
    return x[None, :], z[None, :], U, V, W, Sz[None, :], er


# =========================================================================
def regionModes(isTM, exA, ezA, exB, ezB, f, Cp, h, Kn, Id):
    """Eigenmodes of one region: dict Phi, Psi, beta, Wop.
    U = Phi*(e+ a + e- b), V-like = Psi*(e+ a - e- b)."""
    if isTM:
        Tinv = stepConvolution(1 / exA, 1 / exB, f, Cp, h)   # inverse rule for epsx
        Tz = stepConvolution(ezA, ezB, f, Cp, h)             # Laurent rule for epsz
        Wop = -np.linalg.solve(Tz, Kn)                       # Ez = Wop*Hy
        Op = np.linalg.solve(Tinv, Id + Kn @ Wop)
    else:
        Ty = stepConvolution(exA, exB, f, Cp, h)
        Wop = Kn
        Op = Ty - Kn @ Kn

    if _isdiag(Op):
        Phi = Id
        b2 = np.diag(Op)
    elif np.array_equal(Op, Op.conj().T):
        # MATLAB eig uses the Hermitian solver for exactly Hermitian input
        b2, Phi = np.linalg.eigh(Op)
    else:
        b2, Phi = np.linalg.eig(Op)
    beta = forwardRoot(b2)

    if isTM:
        Psi = Tinv @ Phi @ np.diag(beta)                      # Ex
    else:
        Psi = Phi @ np.diag(beta)                             # -Hx
    return {'Phi': Phi, 'Psi': Psi, 'beta': beta, 'Wop': Wop}


def stepConvolution(valA, valB, f, Cp, h):
    """Toeplitz convolution matrix of a binary profile (B of filling f centred at x = 0),
    exact Fourier coefficients of the step, assembled with get_epsconv."""
    m = np.arange(-2 * h, 2 * h + 1, dtype=float)
    if f <= 0 or valA == valB:
        c = valA * (m == 0)
    elif f >= 1:
        c = valB * (m == 0)
    else:
        c = np.zeros(m.shape, dtype=complex)
        nz = m != 0
        c[nz] = (valB - valA) * np.sin(np.pi * f * m[nz]) / (np.pi * m[nz])
        c[~nz] = f * valB + (1 - f) * valA
    L = len(m)
    coeffs = np.zeros((L, L), dtype=np.result_type(c, float))
    coeffs[:, 2 * h] = c
    return get_epsconv(coeffs, Cp, np.zeros(np.shape(Cp)))


def forwardRoot(b2):
    """sqrt with the physical branch for exp(-i w t): Im > 0, or Re > 0 if lossless."""
    beta = _msqrt(np.ravel(b2))
    tol = 1e-10 * np.maximum(np.abs(beta), np.finfo(float).tiny)
    flip = (beta.imag < -tol) | ((np.abs(beta.imag) <= tol) & (beta.real < 0))
    beta[flip] = -beta[flip]
    beta[beta == 0] = 1e-12        # grazing-order guard (Psi must stay invertible)
    return beta


def slabS(beta, thickN, nh):
    """Homogeneous propagation over a region of normalized thickness k0*d."""
    P = np.diag(np.exp(1j * beta * thickN))
    O = np.zeros((nh, nh))
    return np.block([[O, P], [P, O]])


def interfaceS(m1, m2, Id):
    """Zero-thickness interface between region 1 (above) and region 2 (below)."""
    M = np.linalg.solve(m1['Phi'], m2['Phi'])
    N = np.linalg.solve(m1['Psi'], m2['Psi'])
    Q = np.linalg.solve(M + N, Id)
    t12 = 2 * Q
    r21 = -Q @ (M - N)
    r12 = M @ t12 - Id
    t21 = M @ (r21 + Id)
    return np.block([[r12, t21], [t12, r21]])


def portWaves(SL, SR, src, Id):
    """Waves at the cut between SL (everything above) and SR (everything below)."""
    L = splitMatrix4(SL)
    R = splitMatrix4(SR)
    down = np.linalg.solve(Id - L['S22'] @ R['S11'], L['S21'] @ src)
    up = R['S11'] @ down
    return down, up
