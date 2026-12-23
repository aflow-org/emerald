"""Pure Python/NumPy port of the EMERALD MATLAB engine (RTA / SpecularAmplitudes chain,
the stackFields* field solver) and the band solver (bands.py).

One function per MATLAB file, same names and argument order.
Literal translation of the current MATLAB behaviour, including its known issues;
validated against the outputs of the MATLAB engine.
"""
from .getG import getG
from .getf import getf
from .joinMatrix4 import joinMatrix4
from .splitMatrix4 import splitMatrix4
from .star2 import star2
from .layerMatrix import layerMatrix
from .precompute_indices import precompute_indices
from .fourier1D_multi import fourier1D_multi
from .get_epsconv import get_epsconv
from .lookup_epsilon import lookup_epsilon
from .boundarySMatrix import boundarySMatrix
from .SMatrix import SMatrix
from .RTA import RTA, resolve_polarization
from .SpecularAmplitudes import SpecularAmplitudes
from .grid import rta_grid
from .stackFieldsCore import stackFieldsCore
from .stackFieldsTM import stackFieldsTM
from .stackFieldsTE import stackFieldsTE
from .bands import bloch_bands

__all__ = ['getG', 'getf', 'joinMatrix4', 'splitMatrix4', 'star2', 'layerMatrix',
           'precompute_indices', 'fourier1D_multi', 'get_epsconv', 'lookup_epsilon',
           'boundarySMatrix', 'SMatrix', 'RTA', 'resolve_polarization',
           'SpecularAmplitudes', 'rta_grid', 'stackFieldsCore', 'stackFieldsTM',
           'stackFieldsTE', 'bloch_bands']
