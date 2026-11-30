"""Unit tests of emerald.engine_py functions vs tests/reference/unit_*.mat (MATLAB)."""
import numpy as np
import pytest

import emerald.engine_py as E
import refs
from emerald.engine_py.fourier1D_multi import _matlab_linspace, _square

TOL = 1e-8


def case(name):
    c = refs.load_case(name)
    return c, c['ref']


def scaled(a, b):
    return refs.rel_scaled(np.asarray(a), np.asarray(b))


def P_Q(epsconv, Kx, mu):
    N = epsconv.shape[0]
    Z, I = np.zeros((N, N)), np.eye(N)
    P = np.block([[Z, mu * I - Kx @ np.linalg.inv(epsconv) @ Kx], [-mu * I, Z]])
    Q = np.block([[Z, epsconv - Kx @ Kx / mu], [-epsconv, Z]])
    return P, Q


def invariants(W, V, Lam):
    """Basis-independent quantities: sqrt(PQ) = W Lam W^-1 and V W^-1."""
    Wi = np.linalg.inv(W)
    return W @ Lam @ Wi, V @ Wi


# --- small helpers ------------------------------------------------------------------

def test_getG():
    G = E.getG([-1, 0, 1], [0, 0, 0], [2.0, 0.0], [0.0, 3.0])
    np.testing.assert_array_equal(G, [[-2, 0], [0, 0], [2, 0]])


def test_getf():
    assert E.getf({'fg': 0.3}, 'fg', 1) == 0.3
    assert E.getf({'D': 1}, 'fg', 1) == 1


def test_join_split_roundtrip():
    M = np.arange(36.0).reshape(6, 6)
    S = E.splitMatrix4(M)
    assert S['S12'].shape == (3, 3)
    np.testing.assert_array_equal(E.joinMatrix4(S), M)


def test_lookup_epsilon():
    mats = {'a': {'epsx': np.array([1, 2j]), 'epsz': np.array([3, 4])},
            'b': {'epsx': np.array([5, 6]), 'epsz': np.array([7, 8j])}}
    xA, zA, xB, zB = E.lookup_epsilon(mats, ['a', 'b'], ['', 'a'], 1)
    np.testing.assert_array_equal(xA, [2j, 6])
    np.testing.assert_array_equal(zA, [4, 8j])
    np.testing.assert_array_equal(xB, [2j, 2j])     # '' -> same as A
    np.testing.assert_array_equal(zB, [4, 4])


@pytest.mark.parametrize('pol, expected', [
    ('TM', [[1, 0]]), ('p', [[1, 0]]), ('te', [[0, 1]]),
    ('unpolarized', [[1, 0], [0, 1]]),
    (30.0, [[np.cos(np.pi / 6), 0.5]]), (30, [[np.cos(np.pi / 6), 0.5]]),
    (90.0, [[0, 1]]),
    (np.array([1, 1j]), [[1 / np.sqrt(2), 1j / np.sqrt(2)]]),
])
def test_resolve_polarization(pol, expected):
    lst, w = E.resolve_polarization(pol)
    np.testing.assert_allclose(np.array(lst), np.array(expected), atol=1e-15)
    assert np.isclose(np.sum(w), 1)


def test_resolve_polarization_errors():
    for bad in ('xx', [0, 0], [1, 2, 3]):
        with pytest.raises(ValueError):
            E.resolve_polarization(bad)


# --- reference-based ----------------------------------------------------------------

def test_star2():
    c, r = case('unit_star2')
    out = E.star2(*c['args'])
    assert scaled(out, r['result']) <= TOL
    # 2-D input (single page) gives a 2-D result equal to page 0
    out0 = E.star2(c['args'][0][:, :, 0], c['args'][1][:, :, 0])
    np.testing.assert_array_equal(out0, out[:, :, 0])


def test_fourier1D_multi():
    c, r = case('unit_fourier1D_multi')
    out = E.fourier1D_multi(*c['args'])
    assert refs.rel_elem(out[:, 10], r['result'][:, 10]) <= TOL       # c_0
    assert scaled(out, r['result']) <= TOL


def test_square_wave_sampling():
    """MATLAB linspace/square details: 400 points, last sample (x = Lambda) is material A."""
    x = _matlab_linspace(0.0, 2e-6, 400)
    assert x[-1] == 2e-6 and x[0] == 0.0
    sq = _square(2 * np.pi * x / 2e-6, 30.0)
    assert sq[-1] == 1 and sq[0] == 1
    assert np.sum(sq > 0) == 121         # value from MATLAB R2024a for duty 30 %


def test_get_epsconv():
    c, r = case('unit_get_epsconv')
    out = E.get_epsconv(*c['args'])
    np.testing.assert_array_equal(out, r['epsconv'])
    # only the first page is used (current MATLAB behaviour)
    epsT, Cp, Cq = c['args']
    np.testing.assert_array_equal(out, E.get_epsconv(epsT[:, :, :1], Cp, Cq))


def test_layerMatrix():
    c, r = case('unit_layerMatrix')
    epsconv, Kx, mu = c['args']
    W, V, Lam = E.layerMatrix(epsconv, Kx, mu)
    # eigenvalues (as a set), principal sqrt branch
    lam_py = np.sort_complex(np.diag(Lam))
    lam_ref = np.sort_complex(np.diag(r['Lambda']))
    assert refs.rel_elem(lam_py, lam_ref) <= TOL
    # W Lam^2 W^-1 == P Q
    P, Q = P_Q(epsconv, Kx, mu)
    assert scaled(W @ Lam @ Lam @ np.linalg.inv(W), P @ Q) <= TOL
    # basis-independent invariants vs MATLAB
    for a, b in zip(invariants(W, V, Lam), invariants(r['W'], r['V'], r['Lambda'])):
        assert scaled(a, b) <= TOL


def test_layerMatrix_hermitian_branch():
    """Real diagonal P*Q (gap): MATLAB's eig takes the Hermitian path (ascending order)."""
    Kx = np.diag([2.0, 0.5, -0.1])
    W, V, Lam = E.layerMatrix(np.eye(3), Kx, 1)
    lam2 = np.diag(Lam) ** 2
    assert np.all(np.diff(lam2.real) >= 0)
    # sqrt of negative real eigenvalues -> +i branch, like MATLAB
    assert np.all(np.diag(Lam)[lam2.real < 0].imag > 0)


def test_precompute_indices():
    c, r = case('unit_precompute_indices')
    Cp, Cq, Pn, Qn, G, Wg, Vg = E.precompute_indices(*c['args'])
    np.testing.assert_array_equal(Cp, r['Cp'])
    np.testing.assert_array_equal(Cq, r['Cq'])
    assert (Pn, Qn) == (r['Pn'], r['Qn'])
    np.testing.assert_array_equal(G, r['G'])
    # invariants of the gap modes (the basis itself also matches: Hermitian path)
    P, Q, Lx, Lz, kx, k0 = c['args']
    Kxn = np.diag(kx - G[:, 0]) / k0
    PP, QQ = P_Q(np.eye(len(Kxn)), Kxn, 1)
    Lam = np.linalg.solve(Wg, PP @ QQ @ Wg)            # = Lambda^2 (diagonal)
    assert scaled(Wg @ Lam @ np.linalg.inv(Wg), PP @ QQ) <= TOL
    assert scaled(Vg @ np.linalg.inv(Wg), r['Vg'] @ np.linalg.inv(r['Wg'])) <= TOL
    assert scaled(Wg, r['Wg']) <= TOL and scaled(Vg, r['Vg']) <= TOL


@pytest.mark.parametrize('name', ['unit_boundarySMatrix_R', 'unit_boundarySMatrix_T'])
def test_boundarySMatrix(name):
    c, r = case(name)
    S = E.boundarySMatrix(*c['args'])
    for k in ('S11', 'S12', 'S21', 'S22', 'W'):
        assert scaled(S[k], r['S'][k]) <= TOL, k


def test_SMatrix():
    c, r = case('unit_SMatrix')
    Stot, comp = E.SMatrix(*c['args'])
    np.testing.assert_array_equal(comp['Kx'], r['comp']['Kx'])
    assert scaled(Stot, r['Stot']) <= TOL
    # blockwise too (each block of the S-matrix on its own scale)
    n = Stot.shape[0] // 2
    for i in (slice(0, n), slice(n, None)):
        for j in (slice(0, n), slice(n, None)):
            assert scaled(Stot[i, j], r['Stot'][i, j]) <= TOL


def test_SMatrix_multi_k0():
    """k0 given as an array: page 1 equals a single-k0 call (MATLAB builds Wg at k0(1))."""
    c, _ = case('unit_SMatrix')
    data, Lx, Lz, h, k0, kx = c['args']
    S2, _ = E.SMatrix(data, Lx, Lz, h, np.array([k0, 1.1 * k0]), kx)
    S0, _ = E.SMatrix(data, Lx, Lz, h, k0, kx)
    assert S2.shape[2] == 2
    np.testing.assert_array_equal(S2[:, :, 0], S0)


@pytest.mark.parametrize("pol", [30, np.int64(30), np.array(30), 30.0])
def test_to_matlab_polarization(pol):
    # a numeric angle must reach RTA.m as a double (tests/README.md issue 5)
    pytest.importorskip("matlab")
    from emerald.functions import to_matlab_polarization
    out = to_matlab_polarization(pol)
    assert type(out) is float and out == 30.0
    assert to_matlab_polarization("TM") == "TM"
