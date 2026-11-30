"""Deviation table of the Python engine vs the MATLAB references (system cases).

Usage:
    python tests/python/deviation_report.py [--matlab-local DIR]

For every rta_* / spec_* case and every compared quantity prints the deviation used by
test_system.py (elementwise relative for spectra, per-energy-point scaled for the
per-order amplitudes rx/ry/rz) and the plain elementwise relative deviation.
--matlab-local DIR (outputs of the MATLAB engine run on this machine) adds two columns:
Python vs MATLAB-here and MATLAB-here vs the reference (MATLAB-to-MATLAB noise floor).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import refs                                                    # noqa: E402
from system_metrics import TOL, deviations, run_case          # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--matlab-local', default=None)
    args = ap.parse_args()
    head = f'{"case":30s} {"qty":5s} {"metric":>9s} {"Py vs ref":>10s} {"elementw.":>10s}'
    if args.matlab_local:
        head += f' {"Py vs MLhere":>12s} {"MLhere vs ref":>13s}'
    print(head + '  status')
    worst = {}
    for name in refs.list_cases('rta_') + refs.list_cases('spec_'):
        case = refs.load_case(name)
        res = run_case(case)
        dev = deviations(res, case['ref'])
        dev_loc = dev_ml = None
        if args.matlab_local:
            loc = loadmat(Path(args.matlab_local) / f'{name}.mat', squeeze_me=True,
                          struct_as_record=False)['out']
            loc = {f: refs.ref_value(getattr(loc, f)) for f in loc._fieldnames}
            dev_loc = deviations(res, loc)
            dev_ml = deviations(loc, case['ref'])
        for q, (val, elem, metric) in dev.items():
            ok = val <= TOL
            row = f'{name:30s} {q:5s} {metric:>9s} {val:10.1e} {elem:10.1e}'
            if dev_loc:
                row += f' {dev_loc[q][0]:12.1e} {dev_ml[q][0]:13.1e}'
            print(row + ('  pass' if ok else '  FAIL'))
            worst[name] = max(worst.get(name, 0.0), val)
    print('\nmax deviation per case:')
    for name, v in worst.items():
        print(f'  {name:30s} {v:.1e}  {"pass" if v <= TOL else "FAIL"}')


if __name__ == '__main__':
    main()
