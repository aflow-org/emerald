"""Uniaxial layers (eps_x != eps_z): eps_z must enter the TM block of RTA / SpecularAmplitudes.

Before 2026-10-19 only eps_x was used (uniaxial layers, EMT layers included, were treated as
isotropic with eps = eps_x). Checks independent of the RTA references:
* single uniaxial slab vs the analytic Airy formula (TM: kz^2 = eps_x (1 - kx^2/eps_z)),
  dielectric and both hyperbolic types, propagating and evanescent kx, both methods;
* TE does not depend on eps_z;
* stackFieldsCore (independent MATLAB solver that already used eps_z): Sz = 1 - R and T;
* EMT limit: a multilayer of very thin layers -> the uniaxial EMT layer.
"""
import numpy as np
import pytest

import emerald.enginepy as E
import refs

from emerald.constants import EV_TO_K0 as CF


def slab_r(ex, ez, kxn, k0, d, pol):
    """Analytic r of a uniaxial slab in vacuum, stored convention (Im eps > 0, Im kz > 0).
    TM: H-field coefficient (q = kz/eps_x); TE: E-field coefficient."""
    root = lambda z: np.where(np.sqrt(z).imag < 0, -np.sqrt(z), np.sqrt(z))
    kz0 = root(1 - kxn ** 2 + 0j)
    kz = root(ex * (1 - kxn ** 2 / ez) + 0j) if pol == 'TM' else root(ex - kxn ** 2 + 0j)
    q = kz / ex if pol == 'TM' else kz
    r12 = (kz0 - q) / (kz0 + q)
    ph = np.exp(2j * kz * k0 * d)
    return r12 * (1 - ph) / (1 - r12 ** 2 * ph)


def mat(epsx, epsz, n):
    return {'energy': np.zeros(n), 'epsx': np.full(n, epsx, dtype=complex),
            'epsz': np.full(n, epsz, dtype=complex), 'type': 1}


def lay(key, d):
    return {'epsA': key, 'epsB': '', 'thickness': d, 'type': 1, 'fg': 1}


KXN = np.array([0.1, 0.5, 0.9, 3.0, 10.0, 30.0])     # propagating and evanescent
MEDIA = {'uniaxial dielectric': (4 + 0.2j, 9 + 0.1j),
         'hyperbolic type II': (-5 + 0.5j, 8 + 0.3j),
         'hyperbolic type I': (6 + 0.3j, -3 + 0.2j)}


@pytest.mark.parametrize('method', ['fast', 'literal'])
@pytest.mark.parametrize('pol', ['TM', 'TE'])
@pytest.mark.parametrize('medium', list(MEDIA))
def test_uniaxial_slab_vs_analytic(medium, pol, method):
    ex, ez = MEDIA[medium]
    energy = np.full(len(KXN), 0.12)
    k0 = energy * CF
    out = E.RTA(1e-6, 1, {'u': mat(ex, ez, len(KXN))}, [], [lay('u', 150)], [], energy,
                KXN * k0, 1.0, 1.0, 0, pol, eps_reg=0.0, method=method)
    ra = slab_r(ex, ez, KXN, k0, 150e-9, pol)
    # engine conventions: conj (time convention), and rx is an E-field coefficient (TM: -r_H)
    r = out[5]['rx'][:, 0] if pol == 'TM' else out[5]['ry'][:, 0]
    expected = -np.conj(ra) if pol == 'TM' else np.conj(ra)
    assert np.max(np.abs(r - expected) / np.abs(ra)) < 1e-10
    # SpecularAmplitudes uses the same chain
    rp0, rs0, _ = E.SpecularAmplitudes(1e-6, 1, {'u': mat(ex, ez, len(KXN))}, [],
                                       [lay('u', 150)], [], energy, KXN * k0, 1.0, 1.0, 0,
                                       method=method)
    if pol == 'TM':
        r_spec = rp0[:, 0]
    else:
        r_spec = rs0[:, 0]
    # SpecularAmplitudes has the fixed eps_reg = 1e-3 of MATLAB: only approximate here
    assert np.max(np.abs(r_spec - expected) / np.abs(ra)) < 5e-2


@pytest.mark.parametrize('method', ['fast', 'literal'])
def test_te_independent_of_epsz(method):
    energy = np.full(len(KXN), 0.12)
    kpar = KXN * energy * CF
    rs = []
    for ez in (9 + 0.1j, -3 + 0.2j):
        out = E.RTA(1e-6, 3, {'u': mat(4 + 0.2j, ez, len(KXN)), 'v': mat(2.0, 2.0, len(KXN))},
                    [], [lay('u', 50), lay('v', 80)], [], energy, kpar, 1.0, 1.0, 0, 'TE',
                    method=method)
        rs.append(out[5]['ry'][:, 0])
    np.testing.assert_allclose(rs[0], rs[1], rtol=1e-12)


@pytest.mark.parametrize('name', ['fields_TM_aniso_slab', 'fields_TM_aniso_agsic'])
@pytest.mark.parametrize('method', ['fast', 'literal'])
def test_agrees_with_stackFieldsCore_anisotropic(name, method):
    """stackFieldsCore.m (MATLAB reference) treats eps_z independently: its Sz must equal
    1 - R (incidence region) and T (exit region) of RTA with eps_reg = 0."""
    case = refs.load_case(name)
    kw = case['kwargs']
    Sz = case['ref']['Sz']
    R, T, *_ = E.RTA(kw['Lambda'], kw['periods'], kw['materials'], kw['top_layers'],
                     kw['interior_layers'], kw['bottom_layers'], kw['energy'], kw['kpar'],
                     kw['eps_inc'], kw['eps_exit'], kw['halfnpw'], 'TM', eps_reg=0.0,
                     method=method)
    assert abs(1 - R[0, 0] - Sz[0]) / Sz[0] < 1e-10
    assert abs(T[0, 0] - Sz[-1]) / Sz[-1] < 1e-10


def test_emt_limit_of_thin_multilayer():
    """200 x (1 nm metal-like / 1 nm dielectric) -> uniaxial EMT layer (eps_x arithmetic,
    eps_z harmonic mean): r_TM agrees to < 1e-2 up to kx = 30 k0, while an isotropic
    eps_x layer (the old behaviour) is off by up to 40 %."""
    n = 4
    energy = np.full(n, 0.2)
    kxn = np.array([0.5, 5, 15, 30])
    A, B = -20 + 2j, 5 + 0.2j
    ex, ez = (A + B) / 2, 1 / ((1 / A + 1 / B) / 2)
    m = {'a': mat(A, A, n), 'b': mat(B, B, n), 'emt': mat(ex, ez, n), 'iso': mat(ex, ex, n)}

    def r(inter, periods):
        return E.RTA(1e-6, periods, m, [], inter, [], energy, kxn * energy * CF, 1.0, 1.0, 0,
                     'TM')[5]['rx'][:, 0]

    r_ml = r([lay('a', 1), lay('b', 1)], 200)
    err_emt = np.abs(r([lay('emt', 400)], 1) - r_ml) / np.abs(r_ml)
    err_iso = np.abs(r([lay('iso', 400)], 1) - r_ml) / np.abs(r_ml)
    assert np.all(err_emt < 1e-2)
    assert np.max(err_iso) > 0.2
