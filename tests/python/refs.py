"""Load the engine-level regression cases (tests/inputs, tests/reference) as Python data.

The .mat inputs hold the exact arguments the MATLAB engine received. They are converted
to the structures the Python front-end hands to the engine:
  materials -> {key: {'energy': float array, 'epsx': complex array, 'epsz': complex array, 'type': int}}
  layers    -> list of dicts {'epsA': str, 'epsB': str ('' = homogeneous), 'thickness', 'type', 'fg'}
MATLAB stores integer-valued doubles compactly (uint8/int16/int64 on disk): numeric values
are cast back to float/complex here.
"""
from pathlib import Path

import numpy as np
from scipy.io import loadmat

TESTS = Path(__file__).resolve().parents[1]
INPUTS = TESTS / 'inputs'
REFERENCE = TESTS / 'reference'


def _load(path):
    return loadmat(path, squeeze_me=True, struct_as_record=False)


def list_cases(prefix=''):
    return sorted(p.stem for p in INPUTS.glob(f'{prefix}*.mat'))


def is_struct(o):
    return hasattr(o, '_fieldnames')


def to_str(v):
    if isinstance(v, np.ndarray):
        return '' if v.size == 0 else str(v.item() if v.ndim == 0 else ''.join(v.ravel()))
    return str(v)


def num(v):
    """Numeric value with MATLAB double semantics (float or complex, scalars unwrapped)."""
    a = np.asarray(v)
    a = a.astype(complex) if np.iscomplexobj(a) else a.astype(float)
    return a.item() if a.ndim == 0 else a


def materials(m):
    out = {}
    for key in m._fieldnames:
        e = getattr(m, key)
        d = {}
        for f in e._fieldnames:
            v = getattr(e, f)
            if f in ('epsx', 'epsz'):
                d[f] = np.atleast_1d(np.asarray(v).astype(complex))
            elif f == 'energy':
                d[f] = np.atleast_1d(np.asarray(v).astype(float))
            elif f == 'type':
                d[f] = int(v)
            else:
                d[f] = v
        out[key] = d
    return out


def layer(s):
    d = {}
    for f in s._fieldnames:
        v = getattr(s, f)
        d[f] = to_str(v) if f in ('epsA', 'epsB') else num(v)
    d.setdefault('epsB', '')
    return d


def layers(v):
    """MATLAB cell of structs (squeezed: struct, object array or empty) -> list of dicts."""
    if is_struct(v):
        return [layer(v)]
    v = np.asarray(v, dtype=object)
    return [layer(e) for e in v.ravel()]


def data_list(v):
    """SMatrix `data` struct array -> list of dicts."""
    if is_struct(v):
        v = [v]
    out = []
    for e in np.asarray(v, dtype=object).ravel():
        out.append({f: num(getattr(e, f)) for f in e._fieldnames})
    return out


def _is_materials(v):
    return is_struct(v) and all(is_struct(getattr(v, f)) for f in v._fieldnames)


def convert_arg(name, v):
    if name in ('materials', 'epsilon_data') or (name == 'data' and _is_materials(v)):
        return materials(v)
    if name in ('top_layers', 'interior_layers', 'bottom_layers', 'layers'):
        return layers(v)
    if name == 'data':
        return data_list(v)
    if name == 'unit_cell':
        return {f: num(getattr(v, f)) for f in v._fieldnames}
    if name in ('epsA_keys', 'epsB_keys'):
        return [str(k) for k in np.atleast_1d(v)]
    if name == 'relativePath':
        return np.atleast_2d(np.asarray(v).astype(float))
    if name in ('energy', 'kpar', 'kx', 'Gx', 'Gz'):
        return np.atleast_1d(np.asarray(v).astype(float))
    if isinstance(v, str) or (isinstance(v, np.ndarray) and v.dtype.kind == 'U'):
        return to_str(v)
    return num(v)


def ref_value(v):
    if is_struct(v):
        return {f: ref_value(getattr(v, f)) for f in v._fieldnames}
    a = np.asarray(v)
    if a.dtype.kind in 'biuf':
        return a.astype(float)
    return a


# The .m files name the half spaces by engine port: RTA.m / SpecularAmplitudes.m take
# (eps_in, eps_out) = (exit, incidence), stackFields*.m (eps_in, eps_out) = (incidence, exit).
# enginepy takes (eps_inc, eps_exit) everywhere: (MATLAB name of eps_inc, of eps_exit).
_HALF_SPACES = {'RTA': ('eps_out', 'eps_in'), 'SpecularAmplitudes': ('eps_out', 'eps_in'),
                'stackFieldsTM': ('eps_in', 'eps_out'), 'stackFieldsTE': ('eps_in', 'eps_out'),
                'stackFieldsCore': ('eps_in', 'eps_out')}


def _python_half_spaces(fn, argnames, args):
    """MATLAB (eps_in, eps_out) arguments -> enginepy (eps_inc, eps_exit), same positions."""
    if fn not in _HALF_SPACES or 'eps_in' not in argnames:
        return argnames, args
    old = dict(zip(argnames, args))
    i, j = argnames.index('eps_in'), argnames.index('eps_out')
    argnames, args = list(argnames), list(args)
    inc, ex = _HALF_SPACES[fn]
    argnames[i], argnames[j] = 'eps_inc', 'eps_exit'
    args[i], args[j] = old[inc], old[ex]
    return argnames, args


def load_case(name):
    """-> dict(name, fn, kind, description, argnames, args (list), kwargs (dict), ref, elapsed, meta).

    argnames / args follow enginepy (half spaces eps_inc, eps_exit; see _HALF_SPACES)."""
    inp = _load(INPUTS / f'{name}.mat')
    ref = _load(REFERENCE / f'{name}.mat')
    argnames = [str(a) for a in np.atleast_1d(inp['argnames'])]
    # a 1-element cell is squeezed by loadmat to its content: do not split it
    raw = [inp['args']] if len(argnames) == 1 else list(np.atleast_1d(np.asarray(inp['args'], dtype=object)))
    args = [convert_arg(n, v) for n, v in zip(argnames, raw)]
    argnames, args = _python_half_spaces(str(inp['fn']), argnames, args)
    out = ref['out']
    return {
        'name': name, 'fn': str(inp['fn']), 'kind': str(inp['kind']),
        'description': str(inp['description']), 'argnames': argnames, 'args': args,
        'kwargs': dict(zip(argnames, args)),
        'ref': {f: ref_value(getattr(out, f)) for f in out._fieldnames},
        'elapsed': float(ref['elapsed']), 'meta': ref['meta'],
    }


def _prep(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        raise AssertionError(f'shape mismatch {a.shape} vs {b.shape}')
    nan_a, nan_b = np.isnan(a), np.isnan(b)
    if not np.array_equal(nan_a, nan_b):
        raise AssertionError('NaN pattern differs')
    return np.where(nan_a, 0, a), np.where(nan_b, 0, b)


def rel_elem(a, b):
    """Elementwise relative deviation max |a - b| / |b| (0/0 counts as 0, NaN == NaN)."""
    a, b = _prep(a, b)
    diff = np.abs(a - b)
    with np.errstate(divide='ignore', invalid='ignore'):
        r = np.where(diff == 0, 0.0, diff / np.abs(b))
    return float(np.max(r)) if r.size else 0.0


def rel_scaled(a, b, axis=None):
    """max |a - b| / max |b|, the max of |b| taken over `axis` (None: whole array).

    For per-order amplitude arrays (Nw, Nh[, Npol]) use axis=1: each energy point and
    polarization is scaled by its largest diffraction order, so weak orders are judged
    against the field actually present at that point, not against their own tiny value.
    """
    a, b = _prep(a, b)
    diff = np.abs(a - b)
    scale = np.max(np.abs(b), axis=axis, keepdims=axis is not None)
    with np.errstate(divide='ignore', invalid='ignore'):
        r = np.where(diff == 0, 0.0, diff / scale)
    return float(np.max(r)) if r.size else 0.0


def max_rel(a, b, floor=0.0):
    """max |a - b| / max(|b|, floor) (kept for quick interactive checks)."""
    a, b = _prep(a, b)
    diff = np.abs(a - b)
    with np.errstate(divide='ignore', invalid='ignore'):
        r = np.where(diff == 0, 0.0, diff / np.maximum(np.abs(b), floor))
    return float(np.max(r)) if r.size else 0.0
