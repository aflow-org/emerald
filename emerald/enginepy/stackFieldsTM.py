"""Port of stackFieldsTM.m: TM field maps Hy, Ex, Ez and normalized Sz."""
import numpy as np

from .stackFieldsCore import stackFieldsCore, CONV


def stackFieldsTM(Lambda, periods, materials, top_layers, interior_layers, bottom_layers,
                  energy, kpar, eps_inc, eps_exit, halfnpw, nx, nzTot, extL):
    """[x, z, Hy, Ex, Ez, Sz, er]; Hy returned as Z0*H/k0 (k0 in 1/m), as fields_tm.m."""
    x, z, Hy, Ex, Ez, Sz, er = stackFieldsCore('TM', Lambda, periods, materials, top_layers,
                                               interior_layers, bottom_layers, energy, kpar,
                                               eps_inc, eps_exit, halfnpw, nx, nzTot, extL)
    Hy = Hy / (float(np.asarray(energy).reshape(-1)[0]) * CONV)
    return x, z, Hy, Ex, Ez, Sz, er
