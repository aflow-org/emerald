"""Field solver port (stackFieldsCore / stackFieldsTM / stackFieldsTE), Phase 3.

* system tests vs tests/reference (MATLAB R2024a): x, z, all field components, Sz, er;
  norm-based relative error <= 1e-8, max pointwise error (scaled by max |ref|) <= 1e-8;
* fields_TM_evanescent: Sz is Inf/NaN by construction (incident flux 0) as in MATLAB;
* physics, independent of MATLAB: Sz = 1 - R in the incidence region and T in the exit
  region vs the Python RTA (eps_reg = 0), also with eps_in != eps_out; continuity of the
  tangential fields at every interface; flux conservation in a lossless grating;
* local functions and the engine.py adapter.
"""
import numpy as np
import pytest

import emerald.engine_py as E
from emerald import engine
import importlib
import refs

core = importlib.import_module('emerald.engine_py.stackFieldsCore')   # module, not function
CASES = refs.list_cases('fields')
from emerald.constants import EV_TO_K0 as CF


def names(fn):
    f = ['Hy', 'Ex', 'Ez'] if fn == 'stackFieldsTM' else ['Ey', 'Hx', 'Hz']
    return ['x', 'z'] + f + ['Sz', 'er']


def run_case(case):
    return dict(zip(names(case['fn']), getattr(E, case['fn'])(*case['args'])))


@pytest.fixture(scope='module', params=CASES)
def case_out(request):
    case = refs.load_case(request.param)
    return case, run_case(case)


def test_shapes(case_out):
    case, out = case_out
    kw = case['kwargs']
    nx, nz = int(kw['nx']), case['ref']['z'].size
    assert out['x'].shape == (1, nx) and out['z'].shape == (1, nz)
    assert out['Sz'].shape == (1, nz)
    for k in names(case['fn'])[2:5]:
        assert out[k].shape == (nx, nz)
    assert out['er'].shape == case['ref']['er'].shape


def test_vs_matlab(case_out):
    case, out = case_out
    for k in names(case['fn']):
        a, r = np.squeeze(out[k]), case['ref'][k]
        if k == 'Sz' and not np.all(np.isfinite(r)):
            continue                                   # test_evanescent_Sz
        assert np.linalg.norm(a - r) <= 1e-8 * np.linalg.norm(r), k
        assert refs.rel_scaled(a, r) <= 1e-8, k


def test_evanescent_Sz():
    """kpar = 20 k0: incident flux exactly 0, Sz = numerator / 0 as in MATLAB.
    In the incidence half space and in the stack the numerator is a genuine flux and
    the +/-Inf pattern equals MATLAB's; in the exit half space the evanescent wave
    carries no flux, the numerator is round-off (1e-17 relative) and only the fact
    that Sz is non-finite is reproducible (its sign / NaN depends on BLAS round-off)."""
    case = refs.load_case('fields_TM_evanescent')
    out = run_case(case)
    a, r = out['Sz'].ravel(), case['ref']['Sz']
    z = out['z'].ravel()
    exit_start = np.cumsum(out['er'][1])[-2]
    inside = z < exit_start * (1 - 1e-12)
    assert np.all(~np.isfinite(a)) and np.all(~np.isfinite(r))
    np.testing.assert_array_equal(a[inside], r[inside])     # inf == inf, -inf == -inf
    # and the fields themselves are finite and match
    for k in ('Hy', 'Ex', 'Ez'):
        assert refs.rel_scaled(out[k], case['ref'][k]) <= 1e-8


def interface_pairs(z):
    """Column pairs (i, i+1) sampled at the same z (end of a region / start of the next)."""
    z = np.ravel(z)
    i = np.nonzero(np.abs(np.diff(z)) <= 1e-12 * np.max(np.abs(z)))[0]
    return i


@pytest.mark.parametrize('name', ['fields_TM_hmm', 'fields_TE_hmm', 'fields_TM_grating',
                                  'fields_TM_aniso_slab', 'fields_TM_evanescent'])
def test_tangential_continuity(name):
    """Hy, Ex (TM) / Ey, Hx (TE) continuous at every interface, also for gratings;
    for homogeneous TM layers also D_z = eps_z Ez (here checked as Ez jump = eps ratio
    through Hy: eps_z Ez = -kx Hy, so it follows) and TE Hz continuous (mu = 1)."""
    case = refs.load_case(name)
    out = run_case(case)
    pairs = interface_pairs(out['z'])
    # interfaces where both regions are sampled at their ends (regions with < 2 z points,
    # e.g. the 20 nm layers of the grating case, are sampled at one point only)
    assert len(pairs) >= 2
    tang = names(case['fn'])[2:4] + (['Hz'] if case['fn'] == 'stackFieldsTE' else [])
    for k in tang:
        f = out[k]
        jump = np.max(np.abs(f[:, pairs + 1] - f[:, pairs]))
        assert jump <= 1e-9 * np.max(np.abs(f)), k


def _rta(kw, pol, eps_in_rta, eps_out_rta):
    return E.RTA(kw['Lambda'], kw['periods'], kw['materials'], kw['top_layers'],
                 kw['interior_layers'], kw['bottom_layers'], kw['energy'], kw['kpar'],
                 eps_in_rta, eps_out_rta, kw['halfnpw'], pol, eps_reg=0.0)


@pytest.mark.parametrize('name', ['fields_TM_hmm', 'fields_TE_hmm', 'fields_TM_aniso_slab',
                                  'fields_TM_aniso_agsic'])
def test_Sz_vs_rta(name):
    """Sz(incidence) = 1 - R = 1 - |r|^2, Sz(exit) = T from the flux-normalized RTA.
    stackFieldsCore calls the incidence medium eps_in, RTA calls it eps_out."""
    case = refs.load_case(name)
    kw = case['kwargs']
    pol = 'TM' if case['fn'] == 'stackFieldsTM' else 'TE'
    out = run_case(case)
    Sz = out['Sz'].ravel()
    R, T, _, _, _, rAll = _rta(kw, pol, kw['eps_out'], kw['eps_in'])
    r = rAll['rx' if pol == 'TM' else 'ry'][0, 0]
    assert abs(Sz[0] - (1 - R[0, 0])) <= 1e-6
    assert abs(Sz[-1] - T[0, 0]) <= 1e-6
    assert abs(R[0, 0] - abs(r) ** 2) <= 1e-10


def mat(eps):
    return {'energy': np.zeros(1), 'epsx': np.array([eps], dtype=complex),
            'epsz': np.array([eps], dtype=complex), 'type': 1}


def lay(a, d, b='', fg=1.0):
    return {'epsA': a, 'epsB': b, 'thickness': d, 'type': 1, 'fg': fg}


@pytest.mark.parametrize('pol', ['TM', 'TE'])
def test_different_half_spaces_vs_rta(pol):
    """Incidence from n = 1.5 onto a lossy slab, exit into air, 30 deg: the incident
    flux normalization uses eps_in of the field solver = eps_out of RTA."""
    eps_inc, eps_exit = 2.25, 1.0
    m = {'s': mat(4 + 0.3j)}
    energy = np.array([0.4])
    kpar = energy * CF * 1.5 * np.sin(np.deg2rad(30))
    fn = E.stackFieldsTM if pol == 'TM' else E.stackFieldsTE
    out = fn(1e-6, 1, m, [], [lay('s', 300)], [], energy, kpar, eps_inc, eps_exit, 0,
             8, 200, 200)
    Sz = out[5].ravel()
    R, T, A, *_ = E.RTA(1e-6, 1, m, [], [lay('s', 300)], [], energy, kpar, eps_exit,
                        eps_inc, 0, pol, eps_reg=0.0)
    assert abs(Sz[0] - (1 - R[0, 0])) < 1e-10
    assert abs(Sz[-1] - T[0, 0]) < 1e-10
    assert 0.05 < A[0, 0] < 0.95                         # a non-trivial case


@pytest.mark.parametrize('pol', ['TM', 'TE'])
def test_lossless_grating_flux_conservation(pol):
    """Real eps everywhere: the x-averaged Sz is the same in every region (to round-off),
    with 11 harmonics and propagating diffraction orders."""
    m = {'g': mat(4.0), 'a': mat(1.0), 's': mat(2.25)}
    energy = np.array([0.6])
    kpar = energy * CF * np.sin(np.deg2rad(20))
    fn = E.stackFieldsTM if pol == 'TM' else E.stackFieldsTE
    out = fn(3e-6, 2, m, [lay('g', 400, 'a', 0.4)], [lay('s', 150), lay('a', 100)], [],
             energy, kpar, 1.0, 1.0, 5, 32, 300, 500)
    Sz = out[5].ravel()
    assert np.all(np.isfinite(Sz)) and 0.05 < Sz[0] < 0.999
    np.testing.assert_allclose(Sz, Sz[0], rtol=1e-9)


# ----------------------------------------------------------------- local functions
def test_linspace_and_round_match_matlab():
    assert core._linspace(0, 3, 0).size == 0
    np.testing.assert_array_equal(core._linspace(0, 3, 1), [3.0])   # MATLAB returns d2
    np.testing.assert_array_equal(core._linspace(0, 3, 4), [0, 1, 2, 3])
    np.testing.assert_array_equal(core._mround([0.5, 1.5, 2.5, 2.4999]), [1, 2, 3, 2])


def test_forwardRoot_branch():
    b = core.forwardRoot(np.array([4.0, -4.0, 3 - 4j, -1e-30 + 0j, 0.0]))
    # principal sqrt(3 - 4j) = 2 - 1j has Im < 0: flipped to the decaying branch -2 + 1j
    np.testing.assert_allclose(b[:3], [2, 2j, -2 + 1j], rtol=1e-15)
    assert np.all(b.imag >= 0)
    assert b[4] == 1e-12                                   # grazing-order guard


def test_stepConvolution_exact_coefficients():
    h = 3
    Cp = E.precompute_indices(h, 0, 1, 1)[0]
    f, A, B = 0.3, 2.0 + 0.1j, -5.0 + 1j
    T = core.stepConvolution(A, B, f, Cp, h)
    m = np.arange(-2 * h, 2 * h + 1)
    c = np.where(m == 0, f * B + (1 - f) * A,
                 (B - A) * np.sin(np.pi * f * m) / (np.pi * np.where(m == 0, 1, m)))
    # T[i, j] = c(p_i - p_j) (Toeplitz), harmonics -h..h
    p = np.arange(-h, h + 1)
    np.testing.assert_allclose(T, c[(p[:, None] - p[None, :]) + 2 * h], rtol=1e-15)
    np.testing.assert_array_equal(core.stepConvolution(A, A, f, Cp, h), A * np.eye(2 * h + 1))
    np.testing.assert_array_equal(core.stepConvolution(A, B, 1.0, Cp, h), B * np.eye(2 * h + 1))


def test_pol_validation():
    with pytest.raises(ValueError):
        E.stackFieldsCore('XX', 1e-6, 1, {}, [], [], [], 0.1, 0, 1, 1, 0, 4, 10, 10)


def test_engine_adapter_python_backend():
    case = refs.load_case('fields_TM_hmm')
    a = engine.stackFieldsTM(*case['args'], backend='python')
    b = E.stackFieldsTM(*case['args'])
    assert len(a) == 7
    for u, v in zip(a, b):
        np.testing.assert_array_equal(u, v)
