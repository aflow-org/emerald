"""The fast engine (engine_py/fast.py, method='fast') against the literal port (method='literal').

The literal port is validated against MATLAB (test_system.py); here the fast path is checked
on configurations the MATLAB cases do not cover (grating inside the repeated cell, gratings
at the bottom, empty stacks, many periods, eps_in != eps_out), plus its building blocks.
"""
import numpy as np
import pytest

import emerald.engine_py as E
from emerald.engine_py import fast
import refs
from system_metrics import TOL, deviations, run_case

from emerald.constants import EV_TO_K0 as CF


def material(epsx, epsz=None, n=9, slope=0.0):
    e = np.linspace(0, 1, n)
    return {'energy': e, 'epsx': (epsx + slope * e).astype(complex),
            'epsz': ((epsx if epsz is None else epsz) + slope * e).astype(complex), 'type': 1}


def lay(a, d, b='', fg=1):
    return {'epsA': a, 'epsB': b, 'thickness': d, 'type': 1, 'fg': fg}


MATS = {'metal': material(-120 + 15j, slope=30), 'diel': material(8.5 + 0.3j, 4 + 0.1j),
        'air': material(1.0 + 0j), 'glass': material(2.25 + 0j)}

CONFIGS = {
    'grating_in_cell': ([], [lay('diel', 300, 'air', 0.4), lay('metal', 20)], [], 5, 3),
    'grating_bottom': ([lay('diel', 50)], [lay('metal', 20), lay('diel', 30)],
                       [lay('glass', 800, 'air', 0.6)], 7, 2),
    'no_layers': ([], [], [], 1, 0),
    'only_top': ([lay('diel', 100), lay('metal', 10)], [], [], 0, 0),
    'many_periods': ([lay('glass', 200)], [lay('metal', 8), lay('diel', 12)],
                     [lay('diel', 500)], 37, 0),
    'many_periods_grating': ([], [lay('metal', 10), lay('diel', 100, 'air', 0.5)], [], 6, 2),
}


@pytest.mark.parametrize('name', list(CONFIGS))
@pytest.mark.parametrize('pol', ['TM', 'unpolarized', np.array([1, 1j])])
def test_fast_matches_literal(name, pol):
    top, cell, bot, periods, h = CONFIGS[name]
    energy = np.linspace(0.08, 0.16, 9)
    k0 = energy * CF
    kpar = k0 * np.array([0, .2, .5, .9, 1.3, 3, 10, .7, 25])   # propagating and evanescent
    args = (1.5e-6, periods, MATS, top, cell, bot, energy, kpar, 1.0, 2.25, h, pol)
    f = E.RTA(*args)
    l = E.RTA(*args, method='literal')
    names = ['R', 'T', 'A', 'signs', 'SGlobal', 'rAll']
    dev = deviations(dict(zip(names, f)), dict(zip(names, l)))
    bad = {k: v for k, v in dev.items() if not v[0] <= TOL}
    assert not bad, bad
    sf = E.SpecularAmplitudes(*args[:-1])
    sl = E.SpecularAmplitudes(*args[:-1], method='literal')
    for a, b in zip(sf, sl):
        assert refs.rel_scaled(a, b) <= TOL


@pytest.mark.parametrize('name', refs.list_cases('rta_') + refs.list_cases('spec_'))
def test_literal_still_matches_reference(name):
    """method='literal' (reference implementation) keeps passing the MATLAB references."""
    case = refs.load_case(name)
    dev = deviations(run_case(case, method='literal'), case['ref'])
    assert all(v[0] <= TOL for v in dev.values()), dev


def _random_S(P, m, rng, diag):
    shape = (P, m) if diag else (P, m, m)
    return tuple(0.3 * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
                 for _ in range(4))


def test_star_diag_equals_full_and_star2():
    rng = np.random.default_rng(0)
    SA, SB = _random_S(3, 4, rng, True), _random_S(3, 4, rng, True)
    d = fast._to_full(fast.star(SA, SB))
    f = fast.star(fast._to_full(SA), fast._to_full(SB))
    for a, b in zip(d, f):
        np.testing.assert_allclose(a, b, atol=1e-14)
    # full blocks vs star2.m port (pages on the last axis)
    SA, SB = _random_S(2, 4, rng, False), _random_S(2, 4, rng, False)
    join = lambda S: np.moveaxis(np.block([[S[0], S[1]], [S[2], S[3]]]), 0, 2)
    ref = E.star2(join(SA), join(SB))
    np.testing.assert_allclose(join(fast.star(SA, SB)), ref, atol=1e-13)


@pytest.mark.parametrize('periods', [0, 1, 2, 5, 10, 37, 64])
def test_period_doubling(periods):
    rng = np.random.default_rng(1)
    S = _random_S(2, 3, rng, False)
    ref = fast._identity(2, 3, diag=False)
    for _ in range(periods):
        ref = fast.star(ref, S)
    out = fast.period_power(S, periods, 2, 3)
    for a, b in zip(out, ref):
        np.testing.assert_allclose(a, b, atol=1e-12)


def test_grid_fast_matches_literal():
    case = refs.load_case('rta_grating_unpol')
    kw = case['kwargs']
    n = 5
    mats = {k: {**m, 'epsx': m['epsx'][:n], 'epsz': m['epsz'][:n]} for k, m in kw['materials'].items()}
    args = (kw['Lambda'], kw['periods'], mats, kw['top_layers'], kw['interior_layers'],
            kw['bottom_layers'], kw['energy'][:n], np.array([1e4, 2e5, 9e5]), 1.0, 1.0, 5,
            'unpolarized')
    g = E.rta_grid(*args)
    gl = E.rta_grid(*args, method='literal')
    for k in ('R', 'T', 'rx', 'ry', 'rz'):
        assert refs.rel_scaled(g[k], gl[k]) <= TOL, k
