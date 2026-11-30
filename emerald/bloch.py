# Copyright (C) 2026 AFLOW-EMERALD group
# This file is distributed under the terms of the
# GNU General Public License v3.0 or later. See the file `LICENSE`
# in the root directory of this repository or,
# http://github.com/aflow-org/emerald/LICENCE.
#
# Written by Stefano Campanaro <stefano@campanaro.net>, 2026
# bloch.py -- optics of an infinite periodic stack of uniaxial layers (transfer matrix): Bloch half-trace,
# complex Bloch wavevector, EMT hyperbolic bands, Bloch / hyperbolic mode masks (Biehs et al., APL 102,
# 131106 (2013)). Lengths in nm. Moved from thermo.py on 2026-12-03.
import numpy as np

from .constants import NM, C0 as c0, EV_TO_OMEGA as CONV_OMEGA
from .emt import effective_permittivity
from .materials import prepare_epsilon
from .multilayer import Multilayer


def _nm_to_m(x, name):
    """Length(s) given in nm -> m. Values below 1e-3 nm are rejected: they are lengths in metres
    (the gap d and the cell thicknesses were in metres before 2026-12-02)."""
    x = np.asarray(x, dtype=float)
    if np.any((x > 0) & (x < 1e-3)) or np.any(x < 0):
        raise ValueError(f"{name} must be in nm (since 2026-12-02), got {x}: it looks like a length in metres")
    return x * NM


def bloch_half_trace(eps_x, eps_z, thicknesses, energy, kx, pol="p"):
    """
    Half-trace of the unit-cell transfer matrix, i.e. cos(k_zB * Lambda),
    for an arbitrary N-layer periodic cell of uniaxial layers (optical
    axis along z). For a two-layer isotropic cell and pol='p' this is
    exactly eq. 6 of Biehs et al. (2013):

        cos(k_zB (l1+l2)) = cos(kz1 l1) cos(kz2 l2)
            - 1/2 (eps2 kz1/(eps1 kz2) + eps1 kz2/(eps2 kz1)) sin(kz1 l1) sin(kz2 l2)

    Parameters
    ----------
    eps_x, eps_z : sequence of N arrays of shape (Nw,)
        In-plane and out-of-plane permittivity of each layer of the cell.
    thicknesses : sequence of N floats, layer thicknesses [nm]
    energy : (Nw,) photon energies [eV]
    kx : (Nk,) in-plane wavevector grid [1/m]
    pol : 'p' (TM) or 's' (TE)

    Returns
    -------
    (Nk, Nw) complex array. With real (lossless) permittivities it is
    real; Bloch modes (real k_zB) are where |half-trace| <= 1.
    """
    k0 = (np.asarray(energy, dtype=float) * CONV_OMEGA / c0)[None, :]   # (1,Nw)
    kx = np.asarray(kx, dtype=float)[:, None]                           # (Nk,1)
    shape = np.broadcast(kx, k0).shape
    M11 = np.ones(shape, dtype=complex)
    M12 = np.zeros(shape, dtype=complex)
    M21 = np.zeros(shape, dtype=complex)
    M22 = np.ones(shape, dtype=complex)

    for ex, ez, l in zip(eps_x, eps_z, _nm_to_m(thicknesses, "thicknesses")):
        ex = np.asarray(ex, dtype=complex)[None, :]
        ez = np.asarray(ez, dtype=complex)[None, :]
        if pol == "p":
            kz = np.sqrt(ex * (k0**2 - kx**2 / ez))
            g = ex          # admittance Y = kz/ex
        elif pol == "s":
            kz = np.sqrt(ex * k0**2 - kx**2 + 0j)
            g = np.ones_like(ex)   # admittance Y = kz
        else:
            raise ValueError("pol must be 'p' or 's'")
        c = np.cos(kz * l)
        s_over_Y = g * l * np.sinc(kz * l / np.pi)     # sin(kz l)/Y, safe at kz=0
        Y_s = kz * np.sin(kz * l) / g                  # Y sin(kz l)
        # layer matrix L = [[c, s/Y], [-Y s, c]];  M <- L @ M
        M11, M12, M21, M22 = (c * M11 + s_over_Y * M21,
                              c * M12 + s_over_Y * M22,
                              -Y_s * M11 + c * M21,
                              -Y_s * M12 + c * M22)
    return 0.5 * (M11 + M22)


def bloch_kz(eps_x, eps_z, thicknesses, energy, kx, pol="p"):
    """
    Complex Bloch wavevector k_zB [1/m] of the infinite periodic medium
    (Rytov / complex-k band structure of a planar cell, losses included),
    from cos(k_zB Lambda) = bloch_half_trace.

    Branch: Im(k_zB) >= 0 (wave decaying along +z); for lossless Bloch
    modes Re(k_zB) Lambda is in [0, pi]. Re(k_zB) is defined modulo
    2 pi / Lambda. 1 / (Im(k_zB) Lambda) is the decay length in periods.
    Same arguments as bloch_half_trace; returns an (Nk, Nw) complex array.
    """
    lam = float(np.sum(_nm_to_m(thicknesses, "thicknesses")))
    ht = bloch_half_trace(eps_x, eps_z, thicknesses, energy, kx, pol)
    q = np.arccos(ht.astype(complex)) / lam
    return np.where(q.imag < 0, -q, q)


def bloch_kz_map(file, m, energy, kx, pol="p", lossless=False):
    """bloch_kz for the periodic cell of structure m (complex eps by default)."""
    eps_x, eps_z, thick = _cell_permittivities(file, m, energy)
    if lossless:
        eps_x = [np.real(e) for e in eps_x]
        eps_z = [np.real(e) for e in eps_z]
    return bloch_kz(eps_x, eps_z, thick, energy, kx, pol)


def hyperbolic_bands(eps_x, eps_z, thicknesses):
    """
    EMT hyperbolic bands of the periodic cell (eqs. 2-3 of Biehs 2013),
    from the real parts of the effective permittivities:
        eps_par  = sum f_i eps_x_i               (in-plane)
        eps_perp = 1 / sum (f_i / eps_z_i)       (along the optical axis z)

    Returns
    -------
    band : (Nw,) int array: 0 = not hyperbolic,
           1 = type I  (eps_z_eff < 0, eps_x_eff > 0),
           2 = type II (eps_x_eff < 0, eps_z_eff > 0)
    eps_x_eff, eps_z_eff : (Nw,) complex
    """
    t = np.asarray(thicknesses, dtype=float)
    ex_eff, ez_eff = effective_permittivity(eps_x, eps_z, t / t.sum())
    rx, rz = np.real(ex_eff), np.real(ez_eff)
    band = np.zeros(rx.shape, dtype=int)
    band[(rz < 0) & (rx > 0)] = 1
    band[(rx < 0) & (rz > 0)] = 2
    return band, ex_eff, ez_eff


def _cell_permittivities(file, m, energy):
    """eps_x, eps_z (lists of (Nw,) arrays) and thicknesses [nm] of the
    interior (periodic) cell of structure m. Gratings are not supported."""
    mat = Multilayer(file, m)
    for el in mat.interior_layers:
        if el.get("epsB") or el.get("fg", 1) != 1:
            raise ValueError(
                "Bloch/hyperbolic classification needs a cell of plain (non-grating) "
                f"layers; layer {el!r} is a grating."
            )
    grid = prepare_epsilon(mat.epsilon_data, np.asarray(energy, dtype=float))
    eps_x = [grid[el["epsA"]]["epsx"] for el in mat.interior_layers]
    eps_z = [grid[el["epsA"]]["epsz"] for el in mat.interior_layers]
    thick = [float(el["thickness"]) for el in mat.interior_layers]   # nm
    return eps_x, eps_z, thick


def mode_masks(file, m, energy, kx, lossless=True):
    """
    Boolean (Nk, Nw) masks classifying the (kx, omega) plane for the
    periodic cell of structure m, following Biehs et al. (2013):

        'bloch_p', 'bloch_s' : real Bloch wavevector (|cos k_zB Lambda| <= 1)
                               for p and s polarization ("Bloch modes")
        'hyperbolic'         : p-polarized Bloch modes inside the EMT
                               hyperbolic bands Delta_1 / Delta_2
        'band'               : (Nw,) EMT band type (0, 1=type I, 2=type II)

    Everything outside the Bloch bands ('non-Bloch') is ~bloch_p / ~bloch_s:
    for a phonon-polaritonic HMM this is dominated by the coupled surface
    modes of the topmost layers (Fig. 2 of the paper), plus ordinary
    propagating / frustrated-TIR modes.

    lossless=True (default, as in the paper) uses Re(eps) to locate the
    band edges; with losses k_zB is never strictly real.
    """
    return cell_mode_masks(*_cell_permittivities(file, m, energy), energy, kx, lossless)


def cell_mode_masks(eps_x, eps_z, thick, energy, kx, lossless=True):
    """mode_masks for a periodic cell given by its layers: eps_x, eps_z (lists of (Nw,) arrays),
    thicknesses [nm]. Same output as mode_masks."""
    if lossless:
        eps_x = [np.real(e) for e in eps_x]
        eps_z = [np.real(e) for e in eps_z]
    ht_p = np.real(bloch_half_trace(eps_x, eps_z, thick, energy, kx, "p"))
    ht_s = np.real(bloch_half_trace(eps_x, eps_z, thick, energy, kx, "s"))
    band, ex_eff, ez_eff = hyperbolic_bands(eps_x, eps_z, thick)
    bloch_p = np.abs(ht_p) <= 1
    bloch_s = np.abs(ht_s) <= 1
    return {
        "bloch_p": bloch_p,
        "bloch_s": bloch_s,
        "hyperbolic": bloch_p & (band[None, :] > 0),
        "band": band,
        "eps_x_eff": ex_eff,
        "eps_z_eff": ez_eff,
        "cos_kzB_p": ht_p,
        "cos_kzB_s": ht_s,
    }
