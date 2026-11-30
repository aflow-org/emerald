"""Compare two directories of EMERALD-level results written by tests/emerald_cases/run_cases.py.

Usage:
    python tests/python/compare_emerald_cases.py NEW_DIR [REF_DIR]
REF_DIR defaults to tests/emerald_cases/reference (MATLAB-backed front-end).

For every case and every array key the deviation is
    max |new - ref| / max |ref|      (the max of |ref| over the whole array)
plus the elementwise relative deviation for information. NaN/Inf must sit at the same
positions (field maps of evanescent incidence contain them by construction).
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TOL = 1e-8


def compare_arrays(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        return np.inf, np.inf, f'shape {a.shape} vs {b.shape}'
    if a.dtype.kind not in 'biufc':
        return 0.0, 0.0, '' if np.array_equal(a, b) else 'non-numeric differs'
    fa, fb = np.isfinite(a), np.isfinite(b)
    if not np.array_equal(fa, fb):
        return np.inf, np.inf, 'NaN/Inf pattern differs'
    if not fb.any():
        return 0.0, 0.0, ''
    a, b = a[fb], b[fb]
    diff = np.abs(a - b)
    scale = np.max(np.abs(b))
    scaled = 0.0 if scale == 0 and diff.max() == 0 else float(diff.max() / scale)
    with np.errstate(divide='ignore', invalid='ignore'):
        elem = np.where(diff == 0, 0.0, diff / np.abs(b))
    return scaled, float(elem.max()), ''


def compare_dirs(new_dir, ref_dir):
    rows = []
    for ref_file in sorted(Path(ref_dir).glob('*.npz')):
        new_file = Path(new_dir) / ref_file.name
        if not new_file.exists():
            rows.append((ref_file.stem, '-', np.inf, np.inf, 'missing'))
            continue
        ref, new = np.load(ref_file), np.load(new_file)
        worst = (0.0, 0.0, '', '')
        for key in ref.files:
            if key.startswith('_'):
                continue
            if key not in new.files:
                worst = (np.inf, np.inf, key, 'missing key')
                break
            s, e, note = compare_arrays(new[key], ref[key])
            if s > worst[0] or note:
                worst = (s, e, key, note)
        rows.append((ref_file.stem, worst[2], worst[0], worst[1], worst[3]))
    return rows


def main():
    new_dir = Path(sys.argv[1])
    ref_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / 'tests/emerald_cases/reference'
    rows = compare_dirs(new_dir, ref_dir)
    print(f'{"case":34s} {"worst key":16s} {"max|d|/max|ref|":>16s} {"elementwise":>12s}  status')
    for name, key, s, e, note in rows:
        status = 'ok' if s <= TOL and not note else f'FAIL {note}'
        print(f'{name:34s} {key:16s} {s:16.1e} {e:12.1e}  {status}')


if __name__ == '__main__':
    main()
