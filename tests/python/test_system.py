"""System tests: every rta_* / spec_* case of tests/inputs vs tests/reference (MATLAB)."""
import numpy as np
import pytest

import refs
from system_metrics import TOL, deviations, run_case
from emerald.constants import EV_TO_K0

CASES = refs.list_cases('rta_') + refs.list_cases('spec_')


@pytest.fixture(scope='module', params=CASES)
def result(request):
    case = refs.load_case(request.param)
    return case, run_case(case)


def test_case(result):
    case, res = result
    dev = deviations(res, case['ref'])
    report = ', '.join(f'{k}={v[0]:.1e}' for k, v in dev.items())
    print(f"{case['name']}: {report}")
    bad = {k: v for k, v in dev.items() if not v[0] <= TOL}
    assert not bad, f"{case['name']} exceeds {TOL}: {bad}"


def test_output_shapes(result):
    """Python outputs have the shapes MATLAB returns (before savemat squeezing)."""
    case, res = result
    Nw = len(case['kwargs']['energy'])
    if case['fn'] == 'RTA':
        Nh = 2 * int(case['kwargs']['halfnpw']) + 1
        assert res['R'].shape == (Nw, 1) and res['T'].shape == (Nw, 1)
        assert res['signs'].shape == (1, Nw)
        assert res['rAll']['kx'].shape == (Nw, Nh)
        assert res['rAll']['rx'].shape[:2] == (Nw, Nh)
    else:
        for k in ('rp0', 'rs0', 'Kxn0'):
            assert res[k].shape == (Nw, 1)


def test_slab_matches_airy():
    """Independent check: single eps=4 slab at normal incidence vs the Airy formula.

    The engine adds eps_reg = 1e-3 of loss, so the agreement is ~1e-3, as in MATLAB."""
    case = refs.load_case('rta_slab_analytic')
    res = run_case(case)
    E = case['kwargs']['energy']
    k0 = E * EV_TO_K0
    n = 2.0
    d = 1000e-9
    r12 = (1 - n) / (1 + n)
    phase = np.exp(2j * n * k0 * d)
    r = r12 * (1 - phase) / (1 - r12 ** 2 * phase)
    np.testing.assert_allclose(res['R'][:, 0], np.abs(r) ** 2, atol=5e-3)
