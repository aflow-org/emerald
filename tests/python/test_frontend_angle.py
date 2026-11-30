"""Front-end angle convention (Python backend, no MATLAB needed).

theta in rta_energy / rta_angles / ellipsometry is the angle in the incidence medium of
RTA.m / SpecularAmplitudes.m, i.e. eps_out (the half space next to the top layers):
kpar = k0*sqrt(eps_out)*sin(theta). Before the fix sqrt(eps_in) was used, which is wrong
whenever eps_in != eps_out. fields() (stackFieldsCore.m, incidence medium eps_in) used
k0*eps_in*sin(theta), without the square root.
"""
import numpy as np
import pytest

from emerald import Multilayer
from emerald.multilayer import kpar_from_angle
from emerald.functions import conversion_factor
from test_physics import airy

YAML = """
predefined:
  slab4: 4
Slab:
  1: {eps: slab4, d: 500}
"""
EPS_OUT, EPS_IN = 2.25, 1.0        # incidence n = 1.5, exit air


@pytest.fixture(scope='module')
def slab(tmp_path_factory):
    path = tmp_path_factory.mktemp('angle') / 'slab.yml'
    path.write_text(YAML)
    return Multilayer(str(path), 'Slab')


def params(pol):
    return {'eps_in': EPS_IN, 'eps_out': EPS_OUT, 'periods': 1, 'halfnpw': 0,
            'polarization': pol, 'backend': 'python'}


def test_kpar_from_angle():
    k0 = np.array([1.0, 2.0])
    np.testing.assert_allclose(kpar_from_angle(k0, 2.25, 30.0), k0 * 1.5 * 0.5)
    np.testing.assert_allclose(kpar_from_angle(3.0, 4.0, [0.0, 90.0]), [0.0, 6.0], atol=1e-15)


@pytest.mark.parametrize('pol', ['TM', 'TE'])
def test_rta_energy_angle_in_incidence_medium(slab, pol):
    energy = np.linspace(0.2, 0.6, 11)
    theta = 40.0
    res = slab.rta_energy(energy, params=params(pol), theta=theta)
    k0 = energy * conversion_factor
    kxn = np.sqrt(EPS_OUT) * np.sin(np.deg2rad(theta))
    Ra, Ta = np.array([airy(EPS_OUT, 4.0, EPS_IN, 500e-9, k, kxn, pol) for k in k0]).T
    # eps_reg = 1e-3 (default artificial loss) limits the agreement to ~1e-3
    np.testing.assert_allclose(res['R'].ravel(), Ra, atol=3e-3)
    np.testing.assert_allclose(res['T'].ravel(), Ta, atol=3e-3)


def test_rta_angles_angle_in_incidence_medium(slab):
    angles = np.array([0.0, 20.0, 35.0, 41.0])     # 41.8 deg = total internal reflection
    res = slab.rta_angles(angles, 0.35, params=params('TE'))
    k0 = 0.35 * conversion_factor
    for i, th in enumerate(angles):
        kxn = max(np.sqrt(EPS_OUT) * np.sin(np.deg2rad(th)), 1e-9)
        Ra, Ta = airy(EPS_OUT, 4.0, EPS_IN, 500e-9, k0, kxn, 'TE')
        assert abs(np.ravel(res['R'])[i] - Ra) < 3e-3
        assert abs(np.ravel(res['T'])[i] - Ta) < 3e-3


def test_total_internal_reflection_beyond_critical_angle(slab):
    """Above the critical angle of the n = 1.5 -> air interface nothing is transmitted."""
    res = slab.rta_angles(np.array([50.0, 60.0]), 0.35, params=params('TM'))
    assert np.all(np.abs(np.ravel(res['T'])) < 1e-12)


def test_ellipsometry_reports_the_requested_angle(slab):
    p = params('TM')
    res = slab.ellipsometry(np.linspace(0.2, 0.5, 5), params=p, theta=65.0)
    # front-end and engine share EV_TO_K0 (emerald/constants.py). With the old sqrt(eps_in)
    # the reported angle was 37.1 deg instead of 65.
    np.testing.assert_allclose(res['theta0_deg'], 65.0, rtol=1e-12)


def test_delete_im_gives_lossless_materials():
    """Multilayer.delete_im: every material real in prepare_epsilon, and through the engine (eps_reg = 0 is not
    reachable from the front-end: compare with the engine on real eps directly)."""
    import os
    from pathlib import Path
    from emerald.materials import prepare_epsilon
    cwd = os.getcwd()
    os.chdir(Path(__file__).resolve().parents[1] / 'emerald_cases')
    try:
        m = Multilayer('systems_tests.yml', 'TaC_SiC_RT')
        E = np.linspace(0.09, 0.13, 9)
        before = prepare_epsilon(m.layers_config['materials'], E)
        assert any(np.any(v['epsx'].imag != 0) for v in before.values())
        assert m.delete_im() is m
        after = prepare_epsilon(m.layers_config['materials'], E)
        for k in before:
            np.testing.assert_array_equal(after[k]['epsx'], before[k]['epsx'].real)
            np.testing.assert_array_equal(after[k]['epsz'], before[k]['epsz'].real)
        p = {'periods': 2, 'eps_in': 1, 'eps_out': 1, 'halfnpw': 0, 'backend': 'python'}
        assert np.all(np.isfinite(m.rta_energy(E, params=p)['R']))
    finally:
        os.chdir(cwd)


def test_energy_index_gives_a_clear_error(slab):
    with pytest.raises(ValueError, match='energy_index'):
        slab.rta_energy(energy_index=0, params=params('TM'))


@pytest.mark.parametrize('eps_amb', [1.0, 2.25])
def test_ellipsometry_vs_fresnel_half_space(tmp_path, eps_amb):
    """Thick absorbing layer (= half space): rho, Delta and <eps> vs the exact two-phase Fresnel result in the
    exp(-i w t) convention (Im eps > 0 = loss). The engine adds eps_reg = 1e-3 of loss to the layer, so the
    reference uses eps + 1e-3i. Before 2026-12-03 rho was conjugated (Delta sign flipped, eps2 < 0)."""
    eps = 4 + 1j
    f = tmp_path / 's.yml'
    f.write_text('thick:\n  1: {eps: 4+1j, d: 20000}\n')
    E = np.array([1.0, 2.0])
    theta = 65.0
    res = Multilayer(str(f), 'thick').ellipsometry(
        E, params={'eps_in': 1, 'eps_out': eps_amb, 'periods': 1, 'backend': 'python'}, theta=theta)
    e = eps + 1e-3j
    t = np.deg2rad(theta)
    kz1 = np.sqrt(eps_amb) * np.cos(t)
    kz2 = np.sqrt(e - eps_amb * np.sin(t) ** 2)
    rs = (kz1 - kz2) / (kz1 + kz2)
    rp = (e * kz1 - eps_amb * kz2) / (e * kz1 + eps_amb * kz2)
    np.testing.assert_allclose(res['rho'], rp / rs, rtol=1e-6)
    np.testing.assert_allclose(res['Delta_deg'], np.degrees(np.angle(rp / rs)), atol=1e-4)
    np.testing.assert_allclose(res['eps_pseudo'], e, rtol=1e-6)
    assert np.all(res['eps2'] > 0)
