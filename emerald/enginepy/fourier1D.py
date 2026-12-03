"""Port of fourier1D.m: single-energy version of fourier1D_multi (used by bands1D)."""
import numpy as np

from .fourier1D_multi import fourier1D_multi


def fourier1D(eps1, eps2, f, periods, Lambda, halfnpw, steps):
    """(2P+1,) Fourier coefficients of a binary profile; same sampling and formula as
    fourier1D_multi (eps1 + (eps2 - eps1)(square + 1)/2, trapz over `steps` samples)."""
    return fourier1D_multi(np.array([eps1], dtype=complex), np.array([eps2], dtype=complex),
                           f, periods, Lambda, halfnpw, steps)[0]
