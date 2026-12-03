"""Port of precompute_indices.m: harmonic indices and gap eigenmodes."""
import numpy as np

from .getG import getG
from .layerMatrix import layerMatrix


def precompute_indices(P, Q, Lx, Lz, kx=0, k0=1):
    """[Cp, Cq, Pn, Qn, G, Wg, Vg] as in MATLAB.

    Pn, Qn are the MATLAB 1-based centre indices (P+1, Q+1), returned unchanged.
    Harmonic order: meshgrid(-P:P, -Q:Q) flattened column-major (order='F').
    """
    P = int(P)
    Q = int(Q)
    Mp, Mq = np.meshgrid(np.arange(-P, P + 1), np.arange(-Q, Q + 1))
    Vp = Mp.flatten(order='F').astype(float)
    Vq = Mq.flatten(order='F').astype(float)
    N = len(Vp)
    Bp = np.tile(Vp.reshape(-1, 1), (1, N))
    Bq = np.tile(Vq.reshape(-1, 1), (1, N))
    Cp = Bp - Bp.T
    Cq = Bq - Bq.T
    Tx = 2 * np.array([1.0, 0.0]) * np.pi / Lx
    Tz = 2 * np.array([0.0, 1.0]) * np.pi / Lz
    G = getG(Vp, Vq, Tx, Tz)
    Pn = P + 1
    Qn = Q + 1
    # gap space W and V (see the NOTE in precompute_indices.m about kx == 0)
    epsconv = np.eye(Cp.shape[0])
    Kxv = kx - G[:, 0]
    Kx = np.diag(Kxv)
    Kxn = Kx / k0
    Wg, Vg, _ = layerMatrix(epsconv, Kxn, 1)
    return Cp, Cq, Pn, Qn, G, Wg, Vg
