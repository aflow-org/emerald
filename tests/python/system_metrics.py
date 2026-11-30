"""Run a system case through emerald.engine_py and compute the deviations from the reference.

Shared by test_system.py, deviation_report.py and benchmark_engine.py.
"""
import numpy as np

import emerald.engine_py as engine_py
import refs

RTA_OUT = ['R', 'T', 'A', 'signs', 'SGlobal', 'rAll']
SPEC_OUT = ['rp0', 'rs0', 'Kxn0']
TOL = 1e-8

# quantity -> how it is compared (see refs.rel_elem / refs.rel_scaled)
#   'elem'  : elementwise relative (spectra: one value per energy point)
#   'order' : per energy point/polarization, scaled by the largest diffraction order
METRIC = {'R': 'elem', 'T': 'elem', 'A': 'elem', 'signs': 'elem', 'kx': 'elem',
          'rx': 'order', 'ry': 'order', 'rz': 'order',
          'rp0': 'elem', 'rs0': 'elem', 'Kxn0': 'elem'}


def run_case(case, **kwargs):
    fn = getattr(engine_py, case['fn'])
    out = fn(*case['args'], **kwargs)
    names = RTA_OUT if case['fn'] == 'RTA' else SPEC_OUT
    return dict(zip(names, out))


def flatten(res):
    """{'R': .., 'rAll': {'rx': ..}} -> {'R': .., 'rx': ..} squeezed to MATLAB-saved shapes."""
    flat = {}
    for k, v in res.items():
        if k == 'SGlobal':
            continue
        if isinstance(v, dict):
            flat.update({kk: np.squeeze(np.asarray(vv)) for kk, vv in v.items()})
        else:
            flat[k] = np.squeeze(np.asarray(v))
    return flat


def deviations(res, ref):
    """quantity -> (metric value used for pass/fail, elementwise relative, metric name)."""
    got, exp = flatten(res), flatten(ref)
    out = {}
    for k, b in exp.items():
        a = got[k].reshape(b.shape)
        elem = refs.rel_elem(a, b)
        if METRIC[k] == 'order' and b.ndim >= 2:
            val = refs.rel_scaled(a, b, axis=1)
        else:
            val = elem
        out[k] = (val, elem, METRIC[k])
    return out
