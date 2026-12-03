# constants.py -- physical constants used in the whole software.
import scipy.constants as cn

HBAR = cn.hbar                    # J s
C0 = cn.c                         # m/s
EV = cn.e                         # J
KB = cn.k                         # J/K
HBAR_EVS = cn.hbar / cn.e         # eV s
EV_TO_OMEGA = cn.e / cn.hbar      # omega [rad/s] = energy [eV] * EV_TO_OMEGA
EV_TO_K0 = cn.e / (cn.hbar * cn.c)  # k0 [1/m] = energy [eV] * EV_TO_K0 (5067730.716156395)
NM = 1e-9                         # m per nm (layer thicknesses and gaps are given in nm)
DEG = cn.pi / 180                 # rad per degree
