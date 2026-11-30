"""Benchmark of the Python engine (emerald/engine_py) against the MATLAB timings.

Usage:
    python tests/python/benchmark_engine.py [--nrep 5] [--matlab-local DIR] [--scaling]

* Per system case (rta_*, spec_*, fields_* = stackFieldsTM/TE): median wall time of the Python call, with
  OMP_NUM_THREADS=1 (fair single-thread comparison) and with the default BLAS threads,
  next to the MATLAB time stored in tests/reference (`elapsed`, default threads, machine in
  the reference `meta`). --matlab-local DIR adds MATLAB timings measured on this machine
  (.mat files with elapsed_1thread / elapsed_default).
* --scaling: process-parallel scaling (n_jobs) of the Python engine on
  (a) a (kx, energy) grid as used for near-field transmission (rta_grid, homogeneous HMM, unpolarized),
  (b) the grating case rta_grating_unpol (halfnpw = 5).

Every measurement runs in a fresh subprocess, because the BLAS thread count must be fixed
before numpy is imported.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from emerald.constants import EV_TO_K0

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
THREAD_VARS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')


def CASE_LIST(refs):
    return refs.list_cases('rta_') + refs.list_cases('spec_') + refs.list_cases('fields_')


# --------------------------------------------------------------------------- worker side

def _worker(args):
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(ROOT))
    import numpy as np
    import refs
    from system_metrics import run_case
    from emerald.engine_py import parallel

    def timed(fn, nrep):
        fn()                                   # warm-up (imports, pool start-up)
        t = []
        for _ in range(nrep):
            t0 = time.perf_counter()
            fn()
            t.append(time.perf_counter() - t0)
        return float(np.median(t))

    out = {}
    if args.task == 'cases':
        import emerald.engine_py as E
        for name in CASE_LIST(refs):
            case = refs.load_case(name)
            if case['fn'].startswith('stackFields'):
                fn = getattr(E, case['fn'])
                out[name] = timed(lambda: fn(*case['args']), args.nrep)
            else:
                out[name] = timed(lambda: run_case(case, n_jobs=args.n_jobs), args.nrep)
    elif args.task == 'grid':
        import emerald.engine_py as E
        case = refs.load_case('rta_hmm_tacsic_HT_unpol_45')
        kw = case['kwargs']
        k0 = kw['energy'] * EV_TO_K0
        kx = np.linspace(0.05, 30, args.nk) * k0.mean()
        fn = lambda: E.rta_grid(kw['Lambda'], kw['periods'], kw['materials'], kw['top_layers'],
                                kw['interior_layers'], kw['bottom_layers'], kw['energy'], kx,
                                kw['eps_in'], kw['eps_out'], kw['halfnpw'], 'unpolarized',
                                n_jobs=args.n_jobs)
        t0 = time.perf_counter()
        fn()
        out['cold'] = time.perf_counter() - t0  # includes worker start-up
        out['warm'] = timed(fn, args.nrep)
        out['points'] = int(len(kx) * len(kw['energy']))
    elif args.task == 'grating':
        case = refs.load_case('rta_grating_unpol')
        out['warm'] = timed(lambda: run_case(case, n_jobs=args.n_jobs), args.nrep)
        out['points'] = len(case['kwargs']['energy'])
    parallel.shutdown()
    print('JSON' + json.dumps(out))


# --------------------------------------------------------------------------- driver side

def run_worker(task, threads, n_jobs=1, nrep=5, nk=40):
    env = dict(os.environ)
    for v in THREAD_VARS:
        if threads is None:
            env.pop(v, None)
        else:
            env[v] = str(threads)
    cmd = [sys.executable, __file__, '--worker', '--task', task, '--n-jobs', str(n_jobs),
           '--nrep', str(nrep), '--nk', str(nk)]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    line = [l for l in res.stdout.splitlines() if l.startswith('JSON')][-1]
    return json.loads(line[4:])


def matlab_times(local_dir):
    sys.path.insert(0, str(HERE))
    import refs
    from scipy.io import loadmat
    times = {}
    for name in CASE_LIST(refs):
        mac = refs.load_case(name)['elapsed']
        loc = (None, None)
        if local_dir and (Path(local_dir) / f'{name}.mat').exists():
            m = loadmat(Path(local_dir) / f'{name}.mat', squeeze_me=True)
            loc = (float(m['elapsed_1thread']), float(m['elapsed_default']))
        times[name] = (mac,) + loc
    return times


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    ap.add_argument('--task', default='cases', help=argparse.SUPPRESS)
    ap.add_argument('--n-jobs', type=int, default=1, help=argparse.SUPPRESS)
    ap.add_argument('--nrep', type=int, default=5)
    ap.add_argument('--nk', type=int, default=40, help='kx points of the scaling grid')
    ap.add_argument('--matlab-local', default=None)
    ap.add_argument('--scaling', action='store_true')
    ap.add_argument('--jobs', default='1,2,4,6,12', help='n_jobs values for --scaling')
    args = ap.parse_args()
    if args.worker:
        _worker(args)
        return

    py1 = run_worker('cases', 1, nrep=args.nrep)
    pyd = run_worker('cases', None, nrep=args.nrep)
    mt = matlab_times(args.matlab_local)
    local = args.matlab_local is not None
    head = f'{"case":32s} {"Py 1thr":>9s} {"Py default":>10s} {"MATLAB ref":>10s}'
    if local:
        head += f' {"ML here 1thr":>12s} {"ML here def":>11s} {"Py1/ML1":>8s}'
    print(head + '   [s, median]')
    for name in py1:
        row = f'{name:32s} {py1[name]:9.3f} {pyd[name]:10.3f} {mt[name][0]:10.3f}'
        if local and mt[name][1] is not None:
            row += f' {mt[name][1]:12.3f} {mt[name][2]:11.3f} {py1[name] / mt[name][1]:8.2f}'
        print(row)
    print(f'{"total":32s} {sum(py1.values()):9.3f} {sum(pyd.values()):10.3f} '
          f'{sum(v[0] for v in mt.values()):10.3f}'
          + (f' {sum(v[1] for v in mt.values()):12.3f} {sum(v[2] for v in mt.values()):11.3f}'
             if local else ''))

    if args.scaling:
        jobs = [int(j) for j in args.jobs.split(',')]
        print(f'\nProcess scaling (BLAS 1 thread per process), median of {args.nrep}:')
        print(f'{"n_jobs":>6s} {"grid warm [s]":>13s} {"speed-up":>8s} {"grid cold [s]":>13s} '
              f'{"grating [s]":>11s} {"speed-up":>8s}')
        base_g = base_r = None
        for j in jobs:
            g = run_worker('grid', 1, n_jobs=j, nrep=args.nrep, nk=args.nk)
            r = run_worker('grating', 1, n_jobs=j, nrep=args.nrep)
            base_g = base_g or g['warm']
            base_r = base_r or r['warm']
            print(f'{j:6d} {g["warm"]:13.3f} {base_g / g["warm"]:8.2f} {g["cold"]:13.3f} '
                  f'{r["warm"]:11.3f} {base_r / r["warm"]:8.2f}')
        print(f'(grid: {g["points"]} (kx, E) points, TaC/SiC HT x10, unpolarized; '
              f'grating: {r["points"]} points, halfnpw = 5, unpolarized)')


if __name__ == '__main__':
    main()
