"""Port of getG.m: reciprocal lattice vectors of the retained harmonics."""
import numpy as np


def getG(Vp, Vq, Tx, Tz):
    """G = Vp*Tx' + Vq*Tz' -> (N, 2) array of reciprocal vectors [Gx, Gz].

    Vp, Vq: harmonic indices (N,); Tx, Tz: primitive reciprocal vectors (2,).
    """
    Vp = np.asarray(Vp, dtype=float).reshape(-1, 1)
    Vq = np.asarray(Vq, dtype=float).reshape(-1, 1)
    Tx = np.asarray(Tx, dtype=float).reshape(1, -1)
    Tz = np.asarray(Tz, dtype=float).reshape(1, -1)
    Ax = Vp @ Tx
    Az = Vq @ Tz
    G = Ax + Az
    return G
