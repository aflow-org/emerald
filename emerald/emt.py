# Copyright (C) 2026 AFLOW-EMERALD group
# This file is distributed under the terms of the
# GNU General Public License v3.0 or later. See the file `LICENSE`
# in the root directory of this repository or,
# http://github.com/aflow-org/emerald/LICENCE.
#
# Written by Stefano Campanaro <stefano@campanaro.net>, 2026
# emt.py -- effective medium theory of a stack of uniaxial layers (one formula for bloch.hyperbolic_bands
# and Multilayer.emt_epsilon).
import numpy as np


def effective_permittivity(eps_x, eps_z, fractions):
    """(eps_x_eff, eps_z_eff) of a stack whose layers have volume fractions `fractions` (sum 1):
    eps_x_eff = sum f_i eps_x_i (tangential E continuous), 1/eps_z_eff = sum f_i / eps_z_i (normal D continuous).
    eps_x, eps_z: one array (or scalar) per layer."""
    ex = sum(f * np.asarray(e, dtype=complex) for f, e in zip(fractions, eps_x))
    iz = sum(f / np.asarray(e, dtype=complex) for f, e in zip(fractions, eps_z))
    return ex, 1.0 / iz
