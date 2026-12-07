"""Port of stackFieldsTE.m: TE field maps Ey, Hx, Hz and normalized Sz."""
import numpy as np

from .stackFieldsCore import stackFieldsCore, CONV


def stackFieldsTE(Lambda, periods, materials, top_layers, interior_layers, bottom_layers,
                  energy, kpar, eps_inc, eps_exit, halfnpw, nx, nzTot, extL):
    """[x, z, Ey, Hx, Hz, Sz, er]; Hx, Hz returned as Z0*H/k0 (k0 in 1/m)."""
    x, z, Ey, Hx, Hz, Sz, er = stackFieldsCore('TE', Lambda, periods, materials, top_layers,
                                               interior_layers, bottom_layers, energy, kpar,
                                               eps_inc, eps_exit, halfnpw, nx, nzTot, extL)
    k0 = float(np.asarray(energy).reshape(-1)[0]) * CONV
    return x, z, Ey, Hx / k0, Hz / k0, Sz, er
