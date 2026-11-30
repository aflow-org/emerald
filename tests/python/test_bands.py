"""Band-structure code: literal port (matD, sort_vector, get_epsilon, bands2D_main, bands1D)
vs tests/reference (MATLAB)."""
import numpy as np
import pytest

import refs
from emerald.engine_py.bands1D import bands1D
from emerald.engine_py.bands2D_main import bands2D_main
from emerald.engine_py.get_epsilon import get_epsilon
from emerald.engine_py.matD import matD
from emerald.engine_py.sort_vector import sort_vector

TOL = 1e-8


def test_matD():
    c = refs.load_case('unit_matD')
    assert refs.rel_scaled(matD(*c['args']), c['ref']['M']) < TOL


def test_sort_vector():
    c = refs.load_case('unit_sort_vector')
    result, index = sort_vector(*c['args'])
    assert refs.rel_elem(result, c['ref']['result']) == 0
    assert index + 1 == c['ref']['index']          # 0-based in Python


def test_sort_vector_stable_ties():
    # equal real parts keep the input order (MATLAB sort is stable): sorted 0, 1+1j, 1-1j, 2
    result, index = sort_vector(np.array([1 + 1j, 1 - 1j, 0, 2]))
    assert index == 1 and np.array_equal(result, [1 - 1j, 2])


def test_get_epsilon_interp_extrap():
    E = np.array([1.0, 2.0, 4.0])
    data = {'a': {'energy': E, 'epsx': np.array([1, 3, 7 + 2j]), 'epsz': np.array([2, 2, 2]), 'type': 1},
            'c': {'energy': np.array([1.0]), 'epsx': np.array([5 + 1j]), 'epsz': np.array([6]), 'type': 2}}
    epsA, epsB = get_epsilon(data, [0.5, 1.5, 3.0, 5.0], ['a', 'c'], ['0', 'a'])
    np.testing.assert_allclose(epsA['x'][:, 0], [0, 2, 5 + 1j, 9 + 3j], atol=1e-15)   # linear extrapolation
    np.testing.assert_allclose(epsA['x'][:, 1], 5 + 1j)
    np.testing.assert_allclose(epsA['z'][:, 1], 6)
    np.testing.assert_allclose(epsB['x'][:, 0], 1)                                   # key '0' -> eps = 1
    # one energy point: nearest tabulated value, no interpolation
    epsA1, _ = get_epsilon(data, [2.9], ['a'], ['0'])
    assert epsA1['x'][0, 0] == 3


def _hy_points(ref_field):
    """Points where the selected mode has an Hy part (TM-like). Where sort_vector picks a TE
    mode, Hy is round-off (|Hy| ~ 1e-16) and its value is not reproducible."""
    return np.linalg.norm(ref_field, axis=-1) > 1e-6


@pytest.mark.parametrize('name', refs.list_cases('bands2D_'))
def test_bands2D_main(name):
    c = refs.load_case(name)
    atl, field, G = bands2D_main(*c['args'])
    ref = c['ref']
    assert refs.rel_elem(atl, ref['atl']) < TOL
    assert refs.rel_scaled(G, ref['G']) == 0
    np.testing.assert_allclose(np.linalg.norm(field, axis=-1), np.linalg.norm(ref['field'], axis=-1),
                               atol=1e-10)
    # eigenvectors: compare after removing the arbitrary global phase
    s = np.sum(np.conj(field) * ref['field'], axis=-1, keepdims=True)
    aligned = field * s / np.where(np.abs(s) == 0, 1, np.abs(s))
    m = _hy_points(ref['field'])
    assert m.any()
    assert refs.rel_scaled(aligned[m], ref['field'][m], axis=-1) < TOL


@pytest.mark.parametrize('name', refs.list_cases('bands1D_'))
def test_bands1D(name):
    c = refs.load_case(name)
    res = bands1D(*c['args'])
    ref = c['ref']['res']
    assert refs.rel_scaled(res['energy'], ref['energy']) < TOL
    assert res['pbn'] + 1 == ref['pbn']            # 0-based in Python


# ----------------------------------------------------------------- corrected solver (bands.py)
from emerald import bloch
from emerald.constants import EV_TO_K0
from emerald.engine_py.bands import bloch_bands, fourier_coefficients

E = np.linspace(0.08, 0.14, 13)
METAL = 1 - 1.2 ** 2 / (E * (E + 0.05j))
SIC = 6.7 * (1 + (0.12 ** 2 - 0.098 ** 2) / (0.098 ** 2 - E ** 2 - 1j * E * 6e-4))
T = [10.0, 30.0]                                                # nm
KX = np.array([0.0, 0.5, 3, 20, 80]) * 0.11 * EV_TO_K0


def _fold(k, Lz):
    g = 2 * np.pi / Lz
    return (k.real + g / 2) % g - g / 2 + 1j * k.imag


def _dev(kz, ref, Lz=sum(T)):
    Lz = Lz * 1e-9                                              # nm -> m
    return np.max(np.abs(_fold(kz, Lz) - _fold(ref, Lz))) / np.max(np.abs(ref))


def test_fourier_coefficients():
    # c_m of a two-layer profile vs the closed form f (e1 - e2) sinc(m f) exp(-i pi m f) (+ e2 at m = 0)
    f, e1, e2 = 0.3, 5 + 1j, 2.0
    c = fourier_coefficients([e1, e2], [f, 1 - f], 4)
    m = np.arange(-4, 5)
    np.testing.assert_allclose(c, f * (e1 - e2) * np.sinc(m * f) * np.exp(-1j * np.pi * m * f) + e2 * (m == 0),
                               atol=1e-15)


def test_te_vs_transfer_matrix():
    ref = bloch.bloch_kz([METAL, SIC], [METAL, SIC], T, E, KX, 's')
    assert _dev(bloch_bands(E, KX, [METAL, SIC], [METAL, SIC], T, 20, 'TE')['kz'], ref) < 1e-8


@pytest.mark.parametrize('Q, tol', [(20, 1e-3), (60, 5e-5)])
def test_tm_vs_transfer_matrix(Q, tol):
    # metal / polar dielectric, kx up to 80 k0: algebraic convergence (Li inverse rule for eps_z)
    ref = bloch.bloch_kz([METAL, SIC], [METAL, SIC], T, E, KX, 'p')
    assert _dev(bloch_bands(E, KX, [METAL, SIC], [METAL, SIC], T, Q, 'TM')['kz'], ref) < tol


def test_uniaxial_hyperbolic_layer():
    one = np.ones_like(E)
    ex, ez = [(-5 + 0.5j) * one, 2.25 * one], [(4 + 0.1j) * one, 2.25 * one]
    ref = bloch.bloch_kz(ex, ez, T, E, KX, 'p')
    assert _dev(bloch_bands(E, KX, ex, ez, T, 40, 'p')['kz'], ref) < 1e-5
    # eps_z does not enter TE
    a = bloch_bands(E, KX, ex, ez, T, 10, 's')['kz']
    b = bloch_bands(E, KX, ex, ex, T, 10, 's')['kz']
    assert np.array_equal(a, b)


def test_three_layer_cell_and_branch():
    ex = [METAL, SIC, 2.25 * np.ones_like(E)]
    t3 = [10.0, 20.0, 15.0]
    r = bloch_bands(E, KX, ex, ex, t3, 30, 's')
    assert _dev(r['kz'], bloch.bloch_kz(ex, ex, t3, E, KX, 's'), sum(t3)) < 1e-8
    assert np.all(r['kz'].imag >= 0) and np.all(np.abs(r['kz'].real) <= np.pi / (r['Lz'] * 1e-9) * (1 + 1e-12))
    np.testing.assert_allclose(r['kz_norm'], r['kz'] * r['Lz'] * 1e-9 / (2 * np.pi))


def test_field_and_n_jobs():
    a = bloch_bands(E, KX[:3], [METAL, SIC], [METAL, SIC], T, 8, 'p', field=True)
    b = bloch_bands(E, KX[:3], [METAL, SIC], [METAL, SIC], T, 8, 'p', field=True, n_jobs=2)
    assert np.array_equal(a['kz'], b['kz']) and a['field'].shape == (3, E.size, 17)
    # the selected eigenvector belongs to the selected eigenvalue: Hy of a TM mode is not zero
    assert np.all(np.linalg.norm(a['field'], axis=-1) > 1e-3)
