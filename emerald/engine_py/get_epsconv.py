"""Port of get_epsconv.m: Toeplitz convolution matrix from Fourier coefficients."""
import numpy as np


def get_epsconv(epsTrasf, Cp, Cq):
    """epsconv(i, j) = epsTrasf(Cn + Cp(i, j), Cn + Cq(i, j)) of the FIRST page only.

    Reproduces MATLAB: sub2ind(size(epsTrasf), rows, cols) with a 2-D index gives the
    page-1 entries, so further pages (energy steps) are ignored.
    """
    epsTrasf = np.asarray(epsTrasf)
    if epsTrasf.ndim == 2:
        epsTrasf = epsTrasf[:, :, None]
    C = epsTrasf.shape[0]
    Cn = (C - 1) // 2 + 1                     # MATLAB 1-based centre
    rows = (Cn + np.asarray(Cp)).astype(int) - 1
    cols = (Cn + np.asarray(Cq)).astype(int) - 1
    return epsTrasf[rows, cols, 0]
