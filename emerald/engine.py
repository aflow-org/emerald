import os

import numpy as np

BACKENDS = ('python',)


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
    """'python' (the only engine). 'matlab' raises: the MATLAB engine was removed on 2026-12-03."""
    if backend is None:
        backend = os.environ.get('EMERALD_BACKEND', 'python')
    backend = str(backend).lower()
    if backend == 'matlab':
        raise ValueError("The MATLAB backend was removed on 2026-12-03 (it is in earlier commits of this repository): "
                         "EMERALD runs on its Python engine, which reproduces the MATLAB references to ~1e-12")
    if backend not in BACKENDS:
        raise ValueError(f"Unknown EMERALD backend '{backend}': use 'python'")
    return backend


def _scalar_like(value):
    """1x1 results -> Python scalars (the shapes the old MATLAB adapter produced)."""
    if isinstance(value, dict):
        return {k: _scalar_like(v) for k, v in value.items()}
    if isinstance(value, np.ndarray) and value.size == 1:
        v = value.reshape(-1)[0]
        return complex(v) if np.iscomplexobj(value) else float(v)
    return value


def _python_polarization(pol):
    """Polarization as accepted by enginepy: string, number or Jones vector."""
    if isinstance(pol, str) or pol is None:
        return pol
    return np.asarray(pol).reshape(-1) if np.ndim(pol) else pol


def RTA(Lambda, periods, materials, top_layers, interior_layers, bottom_layers,
        energy, kpar, eps_inc, eps_exit, halfnpw, pol='TM', nargout=6, backend=None, n_jobs=1):
    """[R, T, A, signs, SGlobal, rAll][:nargout] (enginepy.RTA, fast method). n_jobs: worker processes."""
    get_backend(backend)
    from . import enginepy
    out = enginepy.RTA(Lambda, periods, materials, top_layers, interior_layers, bottom_layers,
                       np.asarray(energy, dtype=float), np.asarray(kpar, dtype=float),
                       eps_inc, eps_exit, halfnpw, _python_polarization(pol), n_jobs=n_jobs)
    out = [_scalar_like(v) for v in out[:nargout]]
    return out[0] if nargout == 1 else out


def SpecularAmplitudes(Lambda, periods, materials, top_layers, interior_layers, bottom_layers,
                       energy, kpar, eps_inc, eps_exit, halfnpw, nargout=3, backend=None,
                       n_jobs=1):
    """[rp0, rs0, Kxn0][:nargout] (enginepy.SpecularAmplitudes, fast method)."""
    get_backend(backend)
    from . import enginepy
    out = enginepy.SpecularAmplitudes(Lambda, periods, materials, top_layers, interior_layers,
                                      bottom_layers, np.asarray(energy, dtype=float),
                                      np.asarray(kpar, dtype=float), eps_inc, eps_exit, halfnpw,
                                      n_jobs=n_jobs)
    out = [_scalar_like(v) for v in out[:nargout]]
    return out[0] if nargout == 1 else out


def _fields(name, Lambda, periods, materials, top_layers, interior_layers, bottom_layers,
            energy, kpar, eps_inc, eps_exit, halfnpw, nx, nzTot, extL, backend):
    get_backend(backend)
    from . import enginepy
    return list(getattr(enginepy, name)(Lambda, periods, materials, top_layers,
                                        interior_layers, bottom_layers, energy, kpar,
                                        eps_inc, eps_exit, halfnpw, nx, nzTot, extL))


def stackFieldsTM(Lambda, periods, materials, top_layers, interior_layers, bottom_layers,
                  energy, kpar, eps_inc, eps_exit, halfnpw, nx, nzTot, extL, backend=None):
    """[x, z, Hy, Ex, Ez, Sz, er] (enginepy.stackFieldsTM): x, z, Sz (1, n), fields (nx, nz)."""
    return _fields('stackFieldsTM', Lambda, periods, materials, top_layers, interior_layers,
                   bottom_layers, energy, kpar, eps_inc, eps_exit, halfnpw, nx, nzTot, extL,
                   backend)


def stackFieldsTE(Lambda, periods, materials, top_layers, interior_layers, bottom_layers,
                  energy, kpar, eps_inc, eps_exit, halfnpw, nx, nzTot, extL, backend=None):
    """[x, z, Ey, Hx, Hz, Sz, er] (enginepy.stackFieldsTE)."""
    return _fields('stackFieldsTE', Lambda, periods, materials, top_layers, interior_layers,
                   bottom_layers, energy, kpar, eps_inc, eps_exit, halfnpw, nx, nzTot, extL,
                   backend)


# ----------------------------------------------------------------------------- bands
def bands2D_main(energy, kx, epsilon_data, layers, fillingFactor, Lx, Lz, P, Q, backend=None):
    """[atl, field, G]: literal port of the former bands2D_main.m (enginepy.bands2D_main)."""
    get_backend(backend)
    from .enginepy.bands2D_main import bands2D_main as py
    return list(py(energy, kx, epsilon_data, layers, fillingFactor, Lx, Lz, P, Q))


def bands1D(eps1, eps2, unit_cell, P, Q, relativePath, backend=None):
    """res dict {'energy', 'pbn' (0-based)}: port of the former bands1D.m (enginepy.bands1D)."""
    get_backend(backend)
    from .enginepy.bands1D import bands1D as py
    return py(eps1, eps2, unit_cell, P, Q, relativePath)
