"""n_jobs (process parallelism) and the (kx, energy) grid driver give the serial results."""
import numpy as np

import emerald.enginepy as E
from emerald.enginepy import parallel
import refs


def test_rta_parallel_identical():
    c = refs.load_case('rta_hmm_tacsic_HT_unpol_45')
    serial = E.RTA(*c['args'])
    par = E.RTA(*c['args'], n_jobs=3)
    for a, b in zip(serial[:4], par[:4]):
        np.testing.assert_array_equal(a, b)
    for k in serial[5]:
        np.testing.assert_array_equal(serial[5][k], par[5][k])
    np.testing.assert_array_equal(serial[4], par[4])           # SGlobal of the last point


def test_spec_parallel_identical():
    c = refs.load_case('spec_hmm_50deg')
    serial = E.SpecularAmplitudes(*c['args'])
    par = E.SpecularAmplitudes(*c['args'], n_jobs=2)
    for a, b in zip(serial, par):
        np.testing.assert_array_equal(a, b)


def test_rta_grid_matches_per_kx_calls():
    c = refs.load_case('rta_hmm_tacsic_HT_unpol_45')
    kw = c['kwargs']
    energy = kw['energy'][:7]
    mats = {k: {**m, 'epsx': m['epsx'][:7], 'epsz': m['epsz'][:7], 'energy': m['energy'][:7]}
            for k, m in kw['materials'].items()}
    kx = np.array([1e4, 3e5, 2e6])
    args = (kw['Lambda'], kw['periods'], mats, kw['top_layers'], kw['interior_layers'],
            kw['bottom_layers'])
    g = E.rta_grid(*args, energy, kx, kw['eps_inc'], kw['eps_exit'], kw['halfnpw'],
                   'unpolarized', n_jobs=2)
    for i, k in enumerate(kx):
        R, T, A, s, _, rAll = E.RTA(*args, energy, np.full(len(energy), k), kw['eps_inc'],
                                    kw['eps_exit'], kw['halfnpw'], 'unpolarized')
        np.testing.assert_array_equal(g['R'][i], R[:, 0])
        np.testing.assert_array_equal(g['T'][i], T[:, 0])
        np.testing.assert_array_equal(g['rx'][i, :, :, 0], rAll['rx'][:, :, 0])
        np.testing.assert_array_equal(g['ry'][i, :, :, 1], rAll['ry'][:, :, 1])
    parallel.shutdown()
