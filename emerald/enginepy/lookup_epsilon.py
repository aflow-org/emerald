"""Port of lookup_epsilon.m: per-layer epsilon at one grid point."""
import numpy as np


def lookup_epsilon(materials, epsA_keys, epsB_keys, j):
    """[epsxA, epszA, epsxB, epszB] (each (N,) complex) at grid point j.

    j is 0-based (MATLAB: 1-based). materials[key]['epsx'][j] is the value at energy[j]
    (materials already resolved on the grid by prepare_epsilon). An empty epsB key ('')
    means "same as A".
    """
    N = len(epsA_keys)
    epsxA = np.zeros(N, dtype=complex)
    epszA = np.zeros(N, dtype=complex)
    epsxB = np.zeros(N, dtype=complex)
    epszB = np.zeros(N, dtype=complex)
    for i in range(N):
        ma = materials[epsA_keys[i]]
        epsxA[i] = np.atleast_1d(ma['epsx'])[j]
        epszA[i] = np.atleast_1d(ma['epsz'])[j]
        if epsB_keys[i] == '':
            epsxB[i] = epsxA[i]
            epszB[i] = epszA[i]
        else:
            mb = materials[epsB_keys[i]]
            epsxB[i] = np.atleast_1d(mb['epsx'])[j]
            epszB[i] = np.atleast_1d(mb['epsz'])[j]
    return epsxA, epszA, epsxB, epszB
