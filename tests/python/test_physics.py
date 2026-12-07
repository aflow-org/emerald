"""Physics checks of the RTA power normalization, independent of the MATLAB references.

RTA takes the incidence medium eps_inc ("R" port) and the exit medium eps_exit. eps_reg=0
(Python-only keyword) removes the artificial loss so that lossless identities hold exactly.
"""
import numpy as np
import pytest

import emerald.enginepy as E
import refs

from emerald.constants import EV_TO_K0 as CF
NM = 1e-9


def material(eps, n):
    return {'energy': np.zeros(n), 'epsx': np.full(n, eps, dtype=complex),
            'epsz': np.full(n, eps, dtype=complex), 'type': 2}


def layer(key, d):
    return {'epsA': key, 'epsB': '', 'thickness': d, 'type': 1, 'fg': 1}


def airy(eps1, eps2, eps3, d, k0, kx, pol):
    """Single slab eps2 (thickness d [m]) between incidence eps1 and exit eps3 -> (R, T)."""
    kz = [np.sqrt(complex(e) - kx ** 2) for e in (eps1, eps2, eps3)]
    q = kz if pol == 'TE' else [k / e for k, e in zip(kz, (eps1, eps2, eps3))]
    r = lambda i, j: (q[i] - q[j]) / (q[i] + q[j])
    t = lambda i, j: 2 * q[i] / (q[i] + q[j])
    ph = np.exp(2j * kz[1] * k0 * d)
    den = 1 + r(0, 1) * r(1, 2) * ph
    rr = (r(0, 1) + r(1, 2) * ph) / den
    tt = t(0, 1) * t(1, 2) * np.sqrt(ph) / den
    return abs(rr) ** 2, (q[2].real / q[0].real) * abs(tt) ** 2


def run(mats, layers, energy, kpar, eps_inc, eps_exit, pol, eps_reg=0.0, periods=1, **kw):
    return E.RTA(1e-6, periods, mats, [], layers, [], energy, kpar, eps_inc, eps_exit, 0, pol,
                 eps_reg=eps_reg, **kw)


@pytest.mark.parametrize('pol', ['TM', 'TE'])
@pytest.mark.parametrize('theta', [0.0, 30.0, 55.0])
def test_slab_vs_airy_oblique(pol, theta):
    energy = np.linspace(0.2, 0.6, 21)
    k0 = energy * CF
    eps_inc, eps_slab, eps_exit = 2.25, 4.0, 1.0        # incidence n = 1.5, exit air
    kxn = np.sqrt(eps_inc) * np.sin(np.deg2rad(theta))
    mats = {'s': material(eps_slab, len(energy))}
    R, T, A, *_ = run(mats, [layer('s', 500)], energy, k0 * kxn, eps_inc, eps_exit, pol)
    if theta == 0.0:
        kxn = 1e-9                                       # the engine's kpar = 0 offset
    Ra, Ta = np.array([airy(eps_inc, eps_slab, eps_exit, 500 * NM, k, kxn, pol) for k in k0]).T
    np.testing.assert_allclose(R[:, 0], Ra, rtol=1e-10, atol=1e-13)
    np.testing.assert_allclose(T[:, 0], Ta, rtol=1e-10, atol=1e-13)


@pytest.mark.parametrize('pol', ['TM', 'TE', 'unpolarized', 30.0, np.array([1, 1j])])
def test_lossless_energy_conservation(pol):
    """R + T = 1 for a lossless multilayer, eps_inc != eps_exit, oblique incidence."""
    energy = np.linspace(0.1, 0.5, 15)
    k0 = energy * CF
    mats = {'a': material(6.0, len(energy)), 'b': material(2.0, len(energy))}
    kpar = k0 * 1.2 * np.sin(np.deg2rad(40))             # eps_inc = 1.44
    R, T, A, *_ = run(mats, [layer('a', 120), layer('b', 300)], energy, kpar, 1.44, 1.0, pol,
                      periods=4)
    np.testing.assert_allclose(R[:, 0] + T[:, 0], 1, atol=1e-12)
    assert np.all(R > 0) and np.all(T > 0)


@pytest.mark.parametrize('pol, comp', [('TM', 'rx'), ('TE', 'ry')])
def test_specular_r_squared_equals_R(pol, comp):
    """Homogeneous stack (only the specular order): R = |r|^2 at any angle, lossy layers too."""
    case = refs.load_case('rta_hmm_sictac_RT_TE_30')
    a = case['args'][:]
    a[11] = pol
    R, T, A, s, SG, rAll = E.RTA(*a)
    np.testing.assert_allclose(R[:, 0], np.abs(rAll[comp][:, 0]) ** 2, rtol=1e-12)


@pytest.mark.parametrize('name, pol', [('fields_TM_hmm', 'TM'), ('fields_TE_hmm', 'TE')])
def test_agrees_with_stackFieldsCore_flux(name, pol):
    """Independent solver (stackFieldsCore, MATLAB reference): Sz = 1 - R in the incidence
    region and Sz = T in the exit region."""
    case = refs.load_case(name)
    kw = case['kwargs']
    Sz = case['ref']['Sz']
    R, T, *_ = E.RTA(kw['Lambda'], kw['periods'], kw['materials'], kw['top_layers'],
                     kw['interior_layers'], kw['bottom_layers'], kw['energy'], kw['kpar'],
                     kw['eps_inc'], kw['eps_exit'], kw['halfnpw'], pol, eps_reg=0.0)
    assert abs(1 - R[0, 0] - Sz[0]) / Sz[0] < 1e-10
    assert abs(T[0, 0] - Sz[-1]) / Sz[-1] < 1e-10


def test_evanescent_incidence_is_nan():
    case = refs.load_case('rta_evanescent_kx_sweep')
    R, T, A, s, SG, rAll = E.RTA(*case['args'])
    kxn = case['kwargs']['kpar'] / (case['kwargs']['energy'] * CF)
    ev = kxn > 1
    assert np.all(np.isnan(R[ev])) and np.all(np.isnan(T[ev])) and np.all(np.isnan(A[ev, -1]))
    assert np.all(np.isfinite(R[~ev]))
    assert np.all(np.isfinite(rAll['rx']))             # complex r is still defined


@pytest.mark.parametrize('method', ['fast', 'literal'])
@pytest.mark.parametrize('pol', ['TM', 'TE'])
def test_default_eps_reg_large_angles(pol, method):
    """Default eps_reg = 1e-3 acts on the layers only, not on the half spaces (2026-11-06).
    Before, the lossy incidence medium gave R errors of 1e-2 at 80 deg and R > 1 near
    grazing (1.38 TM); now the error is ~2e-4 at every angle and R <= 1."""
    energy = np.array([0.3])
    k0 = energy * CF
    mats = {'s': material(4 + 0.3j, 1)}
    layers = [{'epsA': 's', 'epsB': '', 'thickness': 200, 'type': 1, 'fg': 1.0}]
    for theta in (0.0, 60.0, 80.0, 85.0, 89.0, 89.99):
        kxn = np.sin(np.deg2rad(theta))
        R, T, *_ = E.RTA(1e-6, 1, mats, [], layers, [], energy, kxn * k0, 1.0, 1.0, 0, pol,
                         method=method)
        Ra, Ta = airy(1.0, 4 + 0.3j, 1.0, 200e-9, k0[0], kxn, pol)
        assert abs(R[0, 0] - Ra) / Ra < 1e-3, theta
        assert R[0, 0] <= 1
