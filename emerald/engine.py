# engine.py -- engine adapter: RTA, SpecularAmplitudes and stackFieldsTM/TE with one Python signature,
# computed either by the MATLAB engine (emerald/matlab_engine, through matlab.engine)
# or by the pure Python port (emerald/engine_py).
#
# Backend selection, first match wins:
#   1. the `backend` argument (Multilayer methods pass params['backend'])
#   2. the environment variable EMERALD_BACKEND
#   3. the `backend` key of config.yml / config.default.yml
#   4. 'matlab' (current default: unchanged behaviour)
# Both backends return the same Python-side types: the Python results are given the
# shapes matlab.engine produces (R, T as (Nw, 1), signs (1, Nw), 1x1 results as Python
# scalars, structs as dicts), so the post-processing in multilayer.py does
# not depend on the backend.

import os

import numpy as np

BACKENDS = ('matlab', 'python')


def to_fresnel_convention(rs, rp):
    """Engine -> Fresnel convention of the specular reflection coefficients.

    RTA.m / SpecularAmplitudes.m (and their Python port) work with conj(eps), i.e. in the exp(+i w t)
    convention, and give r_TM with the opposite sign:
        r_TE(engine) = conj(r_TE),   r_TM(engine) = -conj(r_TM)
    with r_TE = (kz1 - kz2)/(kz1 + kz2), r_TM = (eps2 kz1 - eps1 kz2)/(eps2 kz1 + eps1 kz2) in the exp(-i w t)
    convention of the stored materials (Im eps > 0 = loss). Returns (r_TE, r_TM). Used by
    Multilayer.ellipsometry.
    """
    return np.conj(rs), -np.conj(rp)


def get_backend(backend=None):
    """Resolve the backend name ('matlab' or 'python')."""
    if backend is None:
        backend = os.environ.get('EMERALD_BACKEND')
    if backend is None:
        from .config import config
        backend = config.get('backend', 'matlab')
    backend = str(backend).lower()
    if backend not in BACKENDS:
        raise ValueError(f"Unknown EMERALD backend '{backend}': use one of {BACKENDS}")
    return backend


def _matlab_like(value):
    """numpy result -> what matlab.engine would hand back (1x1 -> Python scalar)."""
    if isinstance(value, dict):
        return {k: _matlab_like(v) for k, v in value.items()}
    if isinstance(value, np.ndarray) and value.size == 1:
        v = value.reshape(-1)[0]
        return complex(v) if np.iscomplexobj(value) else float(v)
    return value


def _python_polarization(pol):
    """Polarization as accepted by engine_py (also converts a matlab.double)."""
    if isinstance(pol, str) or pol is None:
        return pol
    return np.asarray(pol).reshape(-1) if np.ndim(pol) else pol


def RTA(Lambda, periods, materials, top_layers, interior_layers, bottom_layers,
        energy, kpar, eps_in, eps_out, halfnpw, pol='TM', nargout=6, backend=None, n_jobs=1):
    """[R, T, A, signs, SGlobal, rAll][:nargout] from the selected engine (see RTA.m).

    n_jobs: worker processes over energy points (Python backend only).
    """
    if get_backend(backend) == 'matlab':
        from .matlab_bridge import eng, to_matlab_polarization
        return eng.RTA(Lambda, periods, materials, top_layers, interior_layers, bottom_layers,
                       energy, kpar, eps_in, eps_out, halfnpw, to_matlab_polarization(pol),
                       nargout=nargout)
    from . import engine_py
    out = engine_py.RTA(Lambda, periods, materials, top_layers, interior_layers, bottom_layers,
                        np.asarray(energy, dtype=float), np.asarray(kpar, dtype=float),
                        eps_in, eps_out, halfnpw, _python_polarization(pol), n_jobs=n_jobs)
    out = [_matlab_like(v) for v in out[:nargout]]
    return out[0] if nargout == 1 else out


def SpecularAmplitudes(Lambda, periods, materials, top_layers, interior_layers, bottom_layers,
                       energy, kpar, eps_in, eps_out, halfnpw, nargout=3, backend=None,
                       n_jobs=1):
    """[rp0, rs0, Kxn0][:nargout] from the selected engine (see SpecularAmplitudes.m)."""
    if get_backend(backend) == 'matlab':
        from .matlab_bridge import eng
        return eng.SpecularAmplitudes(Lambda, periods, materials, top_layers, interior_layers,
                                      bottom_layers, energy, kpar, eps_in, eps_out, halfnpw,
                                      nargout=nargout)
    from . import engine_py
    out = engine_py.SpecularAmplitudes(Lambda, periods, materials, top_layers, interior_layers,
                                       bottom_layers, np.asarray(energy, dtype=float),
                                       np.asarray(kpar, dtype=float), eps_in, eps_out, halfnpw,
                                       n_jobs=n_jobs)
    out = [_matlab_like(v) for v in out[:nargout]]
    return out[0] if nargout == 1 else out


def _fields(name, Lambda, periods, materials, top_layers, interior_layers, bottom_layers,
            energy, kpar, eps_in, eps_out, halfnpw, nx, nzTot, extL, backend):
    if get_backend(backend) == 'matlab':
        from .matlab_bridge import eng
        return getattr(eng, name)(Lambda, periods, materials, top_layers, interior_layers,
                                  bottom_layers, energy, kpar, eps_in, eps_out, halfnpw,
                                  nx, nzTot, extL, nargout=7)
    from . import engine_py
    return list(getattr(engine_py, name)(Lambda, periods, materials, top_layers,
                                         interior_layers, bottom_layers, energy, kpar,
                                         eps_in, eps_out, halfnpw, nx, nzTot, extL))


def stackFieldsTM(Lambda, periods, materials, top_layers, interior_layers, bottom_layers,
                  energy, kpar, eps_in, eps_out, halfnpw, nx, nzTot, extL, backend=None):
    """[x, z, Hy, Ex, Ez, Sz, er] from the selected engine (see stackFieldsTM.m).
    Python results have the matlab.engine shapes: x, z, Sz (1, n), fields (nx, nz)."""
    return _fields('stackFieldsTM', Lambda, periods, materials, top_layers, interior_layers,
                   bottom_layers, energy, kpar, eps_in, eps_out, halfnpw, nx, nzTot, extL,
                   backend)


def stackFieldsTE(Lambda, periods, materials, top_layers, interior_layers, bottom_layers,
                  energy, kpar, eps_in, eps_out, halfnpw, nx, nzTot, extL, backend=None):
    """[x, z, Ey, Hx, Hz, Sz, er] from the selected engine (see stackFieldsTE.m)."""
    return _fields('stackFieldsTE', Lambda, periods, materials, top_layers, interior_layers,
                   bottom_layers, energy, kpar, eps_in, eps_out, halfnpw, nx, nzTot, extL,
                   backend)


# ----------------------------------------------------------------------------- bands
def bands2D_main(energy, kx, epsilon_data, layers, fillingFactor, Lx, Lz, P, Q, backend=None):
    """[atl, field, G] from the selected engine (see bands2D_main.m / engine_py.bands2D_main).
    Literal band code: MATLAB starts a parallel pool (parfor) on the first call."""
    if get_backend(backend) == 'matlab':
        from .matlab_bridge import eng
        return [np.asarray(v) for v in eng.bands2D_main(
            np.asarray(energy, dtype=float).reshape(1, -1), np.asarray(kx, dtype=float).reshape(1, -1),
            epsilon_data, layers, float(fillingFactor), float(Lx), float(Lz), float(P), float(Q), nargout=3)]
    from .engine_py.bands2D_main import bands2D_main as py
    return list(py(energy, kx, epsilon_data, layers, fillingFactor, Lx, Lz, P, Q))


def bands1D(eps1, eps2, unit_cell, P, Q, relativePath, backend=None):
    """res dict {'energy', 'pbn'} from the selected engine (see bands1D.m). pbn is 0-based
    with both backends (MATLAB returns it 1-based)."""
    if get_backend(backend) == 'matlab':
        from .matlab_bridge import eng
        res = eng.bands1D(complex(eps1) if np.iscomplexobj(eps1) else float(eps1),
                          complex(eps2) if np.iscomplexobj(eps2) else float(eps2),
                          {k: float(v) for k, v in unit_cell.items()}, float(P), float(Q),
                          np.asarray(relativePath, dtype=float), nargout=1)
        return {'energy': np.asarray(res['energy']), 'pbn': int(res['pbn']) - 1}
    from .engine_py.bands1D import bands1D as py
    return py(eps1, eps2, unit_cell, P, Q, relativePath)
