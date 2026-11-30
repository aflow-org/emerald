"""emerald/bloch.py: optics of the infinite periodic cell (Biehs et al., APL 102, 131106 (2013)).
Moved with its tests from the thermal modules on 2026-12-03. Python only.

* bloch_half_trace vs eq. 6 of Biehs 2013 as written independently in
  examples/block2_figures.ipynb (bloch_rhs), and its s-polarization analogue;
* transfer-matrix invariants: shifted cell, doubled cell (Chebyshev), EMT limit;
* hyperbolic_bands vs Multilayer.emt_epsilon.
"""
from pathlib import Path

import numpy as np
import pytest

from emerald import bloch, Multilayer

CASES = Path(__file__).resolve().parents[1] / 'emerald_cases'
FILE = 'systems_tests.yml'
ENERGY = np.linspace(0.09, 0.13, 41)          # SiC Reststrahlen: hyperbolic bands of TaC/SiC
CONV = bloch.CONV_OMEGA / bloch.c0          # energy [eV] -> k0 [1/m]
KX = np.linspace(1e4, 60 * 0.13 * CONV, 120)


@pytest.fixture(autouse=True)
def in_cases_dir(monkeypatch):
    monkeypatch.chdir(CASES)                  # 'prepath: data' is relative to this folder


def biehs_eq6(E, kx, e1, e2, l1, l2):
    """bloch_rhs of examples/block2_figures.ipynb (p polarization, real eps)."""
    k0 = E * CONV
    kz1 = np.sqrt(e1 * k0 ** 2 - kx ** 2 + 0j)
    kz2 = np.sqrt(e2 * k0 ** 2 - kx ** 2 + 0j)
    return (-0.5 * (e2 * kz1 / (e1 * kz2) + e1 * kz2 / (e2 * kz1))
            * np.sin(kz1 * l1) * np.sin(kz2 * l2) + np.cos(kz1 * l1) * np.cos(kz2 * l2))


def te_rhs(E, kx, e1, e2, l1, l2):
    k0 = E * CONV
    kz1 = np.sqrt(e1 * k0 ** 2 - kx ** 2 + 0j)
    kz2 = np.sqrt(e2 * k0 ** 2 - kx ** 2 + 0j)
    return (-0.5 * (kz1 / kz2 + kz2 / kz1) * np.sin(kz1 * l1) * np.sin(kz2 * l2)
            + np.cos(kz1 * l1) * np.cos(kz2 * l2))


def cell_eps():
    ex, ez, t = bloch._cell_permittivities(FILE, 'TaC_SiC_RT', ENERGY)
    return [np.real(e) for e in ex], [np.real(e) for e in ez], t


@pytest.mark.parametrize('pol, ref', [('p', biehs_eq6), ('s', te_rhs)])
def test_bloch_half_trace_vs_biehs_eq6(pol, ref):
    ex, ez, t = cell_eps()
    ht = bloch.bloch_half_trace(ex, ez, t, ENERGY, KX, pol)
    expected = np.array([ref(E, KX, ex[0][i], ex[1][i], t[0] * 1e-9, t[1] * 1e-9)   # nm -> m
                         for i, E in enumerate(ENERGY)]).T
    ok = np.isfinite(expected) & (np.abs(expected) < 1e12)
    assert np.max(np.abs(ht[ok] - expected[ok]) / np.maximum(1, np.abs(expected[ok]))) < 1e-8


def test_bloch_half_trace_cell_invariants():
    ex, ez, t = cell_eps()
    ht = bloch.bloch_half_trace(ex, ez, t, ENERGY, KX, 'p')
    # the trace does not depend on where the cell starts: [A/2, B, A/2]
    sh = bloch.bloch_half_trace([ex[0], ex[1], ex[0]], [ez[0], ez[1], ez[0]],
                                 [t[0] / 2, t[1], t[0] / 2], ENERGY, KX, 'p')
    # doubled cell [A, B, A, B]: cos(2 theta) = 2 cos^2(theta) - 1 (Chebyshev)
    db = bloch.bloch_half_trace(ex * 2, ez * 2, list(t) * 2, ENERGY, KX, 'p')
    small = np.abs(ht) < 1e6
    np.testing.assert_allclose(sh[small], ht[small], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(db[small], 2 * ht[small] ** 2 - 1, rtol=1e-7, atol=1e-8)


def test_bloch_half_trace_emt_limit():
    """1 nm + 1 nm cell: k_zB from the half-trace equals the uniaxial EMT kz."""
    e1, e2 = -20.0, 5.0
    E = np.array([0.2])
    kx = np.linspace(0.5, 20, 15) * 0.2 * CONV
    l = 1e-9                                                    # m (bloch takes nm)
    ht = bloch.bloch_half_trace([np.array([e1]), np.array([e2])],
                                 [np.array([e1]), np.array([e2])], [1.0, 1.0], E, kx, 'p')[:, 0]
    exx, ezz = (e1 + e2) / 2, 1 / ((1 / e1 + 1 / e2) / 2)       # type II hyperbolic
    k0 = 0.2 * CONV
    kz_emt = np.sqrt(exx * (k0 ** 2 - kx ** 2 / ezz) + 0j)
    kz_bloch = np.arccos(ht + 0j) / (2 * l)
    np.testing.assert_allclose(np.abs(kz_bloch), np.abs(kz_emt), rtol=2e-3)


def test_bloch_kz_branch_and_homogeneous_cell():
    """bloch_kz: Im >= 0, cos(k_zB Lambda) = half-trace, and for a cell of two identical
    lossy layers k_zB is the bulk kz of that medium (folded into the first zone)."""
    eps = np.full(ENERGY.shape, 4.0 + 0.3j)
    l = 20e-9                                                   # m (bloch takes nm)
    kz = bloch.bloch_kz([eps, eps], [eps, eps], [20.0, 20.0], ENERGY, KX, 'p')
    ht = bloch.bloch_half_trace([eps, eps], [eps, eps], [20.0, 20.0], ENERGY, KX, 'p')
    assert np.all(kz.imag >= 0)
    np.testing.assert_allclose(np.cos(kz * 2 * l), ht, rtol=1e-8, atol=1e-10)
    k0 = (ENERGY * CONV)[None, :]
    bulk = np.sqrt(eps[None, :] * k0 ** 2 - KX[:, None] ** 2)
    bulk = np.where(bulk.imag < 0, -bulk, bulk)
    np.testing.assert_allclose(np.cos(kz * 2 * l), np.cos(bulk * 2 * l), rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(kz.imag, bulk.imag, rtol=1e-6, atol=1e-3)


def test_bloch_kz_lossless_matches_bloch_mask():
    ex, ez, t = cell_eps()
    kz = bloch.bloch_kz(ex, ez, t, ENERGY, KX, 'p')
    ht = np.real(bloch.bloch_half_trace(ex, ez, t, ENERGY, KX, 'p'))
    lam = sum(t) * 1e-9                                         # thicknesses in nm
    is_bloch = np.abs(ht) <= 1
    real = np.abs(kz.imag) * lam < 1e-6
    np.testing.assert_array_equal(real[np.abs(np.abs(ht) - 1) > 1e-6], is_bloch[np.abs(np.abs(ht) - 1) > 1e-6])
    assert np.all((kz.real[is_bloch] * lam >= -1e-9) & (kz.real[is_bloch] * lam <= np.pi + 1e-9))


def test_hyperbolic_bands_vs_multilayer_emt():
    ex, ez, t = bloch._cell_permittivities(FILE, 'TaC_SiC_RT', ENERGY)
    band, ex_eff, ez_eff = bloch.hyperbolic_bands(ex, ez, t)
    emt = Multilayer(FILE, 'TaC_SiC_RT').emt_epsilon(ENERGY)
    np.testing.assert_allclose(ex_eff, emt['epsx'].to_numpy(), rtol=1e-12)
    np.testing.assert_allclose(ez_eff, emt['epsz'].to_numpy(), rtol=1e-12)
    rx, rz = ex_eff.real, ez_eff.real
    np.testing.assert_array_equal(band == 1, (rz < 0) & (rx > 0))
    np.testing.assert_array_equal(band == 2, (rx < 0) & (rz > 0))
    assert np.any(band > 0)                    # TaC/SiC has a hyperbolic band in this window
