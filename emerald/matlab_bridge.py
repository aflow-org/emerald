# Copyright (C) 2026 AFLOW-EMERALD group
# This file is distributed under the terms of the
# GNU General Public License v3.0 or later. See the file `LICENSE`
# in the root directory of this repository or,
# http://github.com/aflow-org/emerald/LICENCE.
#
# Written by Stefano Campanaro <stefano@campanaro.net>, 2026
# matlab_bridge.py -- the MATLAB engine, started lazily on the first eng.* call (so that importing
# emerald does not need MATLAB with the Python backend), and argument conversions for it.
import numbers

import numpy as np

from .config import base_dir


class _LazyMatlabEngine:
    """Starts the MATLAB engine (and adds matlab_engine/ to its path) on first use, so that
    importing emerald does not need MATLAB when only the Python backend is used."""

    def __init__(self):
        self._eng = None

    def _start(self):
        if self._eng is None:
            import matlab.engine
            self._eng = matlab.engine.start_matlab()
            # Adjust the absolute path of matlab functions as needed
            self._eng.addpath(str(base_dir / "matlab_engine/"))
        return self._eng

    def __getattr__(self, name):
        return getattr(self._start(), name)


def to_matlab_polarization(polarization):
    import matlab
    # a numeric angle must reach RTA.m as a double: an int (or numpy integer / 0-d array) arrives
    # as int64 and resolve_polarization errors out
    if isinstance(polarization, np.ndarray) and polarization.ndim == 0:
        polarization = polarization.item()
    if isinstance(polarization, numbers.Real) and not isinstance(polarization, bool):
        return float(polarization)
    if isinstance(polarization, (list, tuple, np.ndarray)):
        values = [complex(v) for v in polarization]
        is_complex = any(v.imag != 0 for v in values)
        if is_complex:
            return matlab.double(values, is_complex=True)
        return matlab.double([v.real for v in values])
    return polarization


eng = _LazyMatlabEngine()
