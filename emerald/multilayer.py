# Copyright (C) 2026 AFLOW-EMERALD
# This file is distributed under the terms of the
# GNU General Public License v3.0 or later. See the file `LICENSE`
# in the root directory of the present distribution,
# in the root directory of this repository or,
# http://github.com/aflow-org/emerald/LICENCE.
#
# Written by Stefano Campanaro <stefano@campanaro.net>, 2026
#
# multilayer.py -- defines the Multilayer class, the main API of AFLOW-EMERALD:
# loads a multilayer structure from a YAML file and computes optical spectra (RTA),
# electromagnetic field profiles, and the photonic bandstructures.

import os
import subprocess

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import USE_DATABASE
from .emt import effective_permittivity
from .constants import DEG as deg, EV_TO_K0 as conversion_factor
from .materials import load_predefined, load_structure_layers, prepare_epsilon, read_yaml
from .matlab_bridge import eng
from .plotting import formatter, get_bloch_k, plot_field
from .remote import insert_row, remote_job_id
from .utils import ensure_array, get_alias, run_length_encode
from . import engine


def kpar_from_angle(k0, eps_incidence, theta_deg):
    """In-plane wavevector of a plane wave at theta_deg [deg] in a medium eps_incidence:
    kpar = k0 * sqrt(eps_incidence) * sin(theta).

    The incidence medium is the half space next to the top layers: it is called eps_out by
    RTA.m / SpecularAmplitudes.m (rta_energy, rta_angles, ellipsometry) and eps_in by
    stackFieldsCore.m (fields).
    """
    return k0 * np.sqrt(eps_incidence) * np.sin(np.asarray(theta_deg) * deg)
import tempfile
import warnings



class Multilayer:
    # noinspection PyTypeChecker
    def __init__(self, filepath, structure_name=None, parameters=None):
        """Load a multilayer structure definition from a YAML file and prepare it for calculations."""
        self.filepath = filepath
        self.system_name = structure_name
        self.extL_default = 0.3
        self.periods = None
        self.Lambda = None
        self.thickness_list = []
        self.predefined = None
        self.predefined_list = None
        default_params = {'Lambda': 1e-06, 'periods': 1, 'epssup': 1, 'epssub': 1, 'epsA_coeff': 1, 'halfnpw': 0}
        if parameters is None:
            parameters = default_params
        legacy_param_aliases = {'periodi': 'periods'}
        for key, val in parameters.items():
            key = legacy_param_aliases.get(key, key)
            self.__setattr__(key, val)

        # Parse the YAML file and resolve the requested structure into its layer stack
        # (materials, interior/top/bottom layers). Epsilon values are not yet evaluated
        # on an energy grid at this point -- that happens lazily via prepare_epsilon
        # when a calculation actually needs them.
        data = read_yaml(filepath)['data']
        self.data = data
        layers_config = load_structure_layers(data, structure_name)
        self.layers_config = layers_config
        self.epsilon_data = layers_config['materials']
        self.interior_layers = layers_config['interior_layers']
        self.top_layers = layers_config['top_layers']
        self.bottom_layers = layers_config['bottom_layers']
        period_thicknesses = [float(el.get('thickness', 0)) for el in self.interior_layers]
        self.period_thickness = sum(period_thicknesses)
        self.load_predefined(get_alias(self.data, 'predefined', 'predefiniti', default={}))

    def load_predefined(self, predefined):
        """Load preset materials for this structure and cache them on the instance."""
        self.predefined = load_predefined(predefined)
        self.predefined_list = self.predefined.keys()
        return self

    def delete_im(self):
        """Discard the imaginary part of every material's permittivity (lossless model), in place: every later
        calculation of this instance uses Re(eps_x), Re(eps_z). Works for every material source (tabulated,
        constant, refractiveindex.info, QE) through the 'real_only' flag read by prepare_epsilon.
        Note that the engine adds eps_reg = 1e-3 of loss to the layers of RTA / SpecularAmplitudes anyway."""
        for mat in self.epsilon_data.values():
            mat['real_only'] = True
        return self

    def get_thicknesses(self):
        """Return the thickness of each interior layer as an array."""
        thicknesses = [el['thickness'] for el in self.interior_layers]
        return np.array(thicknesses)

    def emt_epsilon(self, energy):
        """Compute the effective anisotropic permittivity (epsx, epsz) of the *interior* stack via
        effective medium theory (EMT), for the given energy value(s), as a DataFrame.

        Each interior layer must be a plain, single-material layer (no grating): epsx is the
        filling-fraction-weighted average of every layer's own epsx (tangential E is continuous
        across interfaces), while epsz is the filling-fraction-weighted harmonic average of every
        layer's epsz (normal D is continuous across interfaces). If any interior layer is a
        grating (fg < 1 / a second material in epsB), there is no single closed-form EMT formula
        for it, so this raises a ValueError explaining why instead of returning a bogus result.
        """
        for el in self.interior_layers:
            if el.get('epsB') or el.get('fg', 1) != 1:
                raise ValueError(
                    "emt_epsilon: EMT only applies to a stack of plain (non-grating) interior "
                    f"layers, each with a single material. Layer {el!r} is a grating (fg="
                    f"{el.get('fg')}, epsB={el.get('epsB')!r}); there is no single filling-fraction "
                    "formula to homogenize a grating together with the surrounding layers. Keep "
                    "the grating out of the interior stack (e.g. as a top/bottom layer) to use EMT."
                )

        energy_array = ensure_array(energy).astype(float)
        materials_grid = prepare_epsilon(self.epsilon_data, energy_array)  # every material, same energy grid
        ff = self.get_thicknesses() / self.period_thickness  # filling fraction of each interior layer

        layers = [materials_grid[el['epsA']] for el in self.interior_layers]
        epsx_eff, epsz_eff = effective_permittivity([m['epsx'] for m in layers], [m['epsz'] for m in layers], ff)

        return pd.DataFrame({'energy': energy_array, 'epsx': epsx_eff, 'epsz': epsz_eff})

    # EMT regime of the homogenized interior stack, from Re(epsx_eff), Re(epsz_eff).
    # Same numbering as bloch.hyperbolic_bands() (0 / 1 / 2), plus 3 for the
    # case where both components are negative (effective metal).
    EMT_TYPES = {
        0: ("ordinary", "#d9d9d9"),        # epsx > 0, epsz > 0  (elliptic, dielectric-like)
        1: ("type I", "#1f77b4"),          # epsz < 0, epsx > 0  (hyperbolic)
        2: ("type II", "#d62728"),         # epsx < 0, epsz > 0  (hyperbolic)
        3: ("metallic", "#7f7f7f"),        # epsx < 0, epsz < 0  (effective metal)
    }

    def emt_type(self, energy):
        """Classify the EMT regime at each energy: 0 = ordinary, 1 = type I hyperbolic
        (epsz < 0 < epsx), 2 = type II hyperbolic (epsx < 0 < epsz), 3 = metallic (both < 0),
        from the real parts of emt_epsilon(). Returns (types, eps_eff DataFrame)."""
        eps_eff = self.emt_epsilon(energy)
        rx = np.real(eps_eff['epsx'].to_numpy())
        rz = np.real(eps_eff['epsz'].to_numpy())
        types = np.zeros(len(rx), dtype=int)
        types[(rz < 0) & (rx > 0)] = 1
        types[(rx < 0) & (rz > 0)] = 2
        types[(rx < 0) & (rz < 0)] = 3
        return types, eps_eff

    def emt_bar(self, energy, ax=None, ymin=0.0, height=None, colors=None, labels=None,
                legend=True, legend_kw=None, alpha=1.0, fontsize=None, show=True):
        """Draw a horizontal bar along the energy axis colored by EMT regime
        (ordinary / type I / type II, plus metallic if present), see emt_type().

        ax=None   -> a new thin figure with just the bar (height = full axis).
        ax given  -> the bar is drawn as a strip on that axis (e.g. on top of an RTA or
                     heat-flux spectrum plotted vs energy), spanning the axes-fraction
                     interval [ymin, ymin + height] (default height 0.06), so it does not
                     depend on the data y-range.
        colors / labels : optional dicts {type: value} overriding EMT_TYPES.
        legend    : add a legend with only the regimes actually present.
        Returns (ax, types).
        """
        from matplotlib.patches import Patch

        energy = ensure_array(energy).astype(float)
        types, _ = self.emt_type(energy)
        col = {k: v[1] for k, v in self.EMT_TYPES.items()}
        lab = {k: v[0] for k, v in self.EMT_TYPES.items()}
        col.update(colors or {})
        lab.update(labels or {})

        new_fig = ax is None
        if new_fig:
            fig, ax = plt.subplots(figsize=(8, 1.6))
            height = 1.0 if height is None else height
        elif height is None:
            height = 0.06

        # each energy point owns the interval up to the midpoints with its neighbours
        order = np.argsort(energy)
        e, t = energy[order], types[order]
        mid = 0.5 * (e[1:] + e[:-1])
        left = np.concatenate([[e[0]], mid])
        right = np.concatenate([mid, [e[-1]]])
        for count, val, start in run_length_encode(list(t)):
            ax.axvspan(left[start], right[start + count - 1], ymin=ymin, ymax=ymin + height,
                       facecolor=col[val], alpha=alpha, lw=0, zorder=3)   # above the spectrum lines

        if new_fig:
            ax.set_xlim(e[0], e[-1])
            ax.set_yticks([])
            ax.set_xlabel('Energy (eV)', fontsize=fontsize)
            if fontsize:
                ax.tick_params(labelsize=fontsize)
            for side in ('top', 'right', 'left'):
                ax.spines[side].set_visible(False)

        if legend:
            present = [k for k in sorted(lab) if np.any(t == k)]
            handles = [Patch(facecolor=col[k], label=lab[k], alpha=alpha) for k in present]
            kw = dict(frameon=False, fontsize=fontsize)
            if new_fig:
                kw.update(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=len(handles))
            kw.update(legend_kw or {})
            if new_fig or not ax.get_legend():
                ax.legend(handles=handles, **kw)
            else:   # keep the existing legend of the spectrum and add a second one
                ax.add_artist(ax.get_legend())
                ax.legend(handles=handles, **kw)

        if new_fig:
            fig.subplots_adjust(left=0.05, right=0.97, bottom=0.38, top=0.68)
        if show:
            plt.show()
        return ax, types

    def emt(self, energy_array, bar=False, ax=None, **bar_kw):
        """Collapse the real interior stack into a single homogeneous layer whose epsx/epsz
        reproduce the EMT effective values over `energy_array`. Used by rta_energy/rta_angles/
        fields when called with `emt=True`; only the interior of the system is affected -- top/
        bottom layers and eps_in/eps_out are left exactly as they are.

        bar=True additionally draws the EMT-regime bar (ordinary / type I / type II) along
        energy, on `ax` if given or on a new figure; extra keywords go to emt_bar() (e.g.
        ymin, height, colors, labels, legend, fontsize). The return value is unchanged."""
        if bar:
            self.emt_bar(energy_array, ax=ax, **bar_kw)
        eps_eff = self.emt_epsilon(energy_array)
        emt_key = 'emt'  # must be a valid MATLAB identifier (struct field name): no leading underscore
        emt_material = {
            'energy': eps_eff['energy'].to_numpy(),
            'epsx': eps_eff['epsx'].to_numpy(),
            'epsz': eps_eff['epsz'].to_numpy(),
            'type': 1,
        }
        emt_layer = [{'epsA': emt_key, 'epsB': '', 'thickness': self.period_thickness, 'type': 1, 'fg': 1}]
        return emt_key, emt_material, emt_layer

    def rta_energy(self, energy=None, energy_index=None, params=None, theta=0, kx=0, emt=False):
        """Compute reflectance/transmittance/absorbance vs energy at fixed angle (or kx).
        If emt=True, the interior stack is replaced by its single EMT-homogenized layer
        (see emt_epsilon); top/bottom layers and eps_in/eps_out are unaffected.

        params['polarization'] (alias 'polarizzazione') selects the incident polarization,
        forwarded as-is to RTA.m: 'TM'/'p' (default), 'TE'/'s', 'unpolarized' (incoherent
        50/50 TM+TE average, as for an unpolarized experimental source), a numeric angle in
        degrees for linear polarization at that angle from the TM axis (e.g. matching a
        polarizer setting), or a 2-element [px, py] Jones vector.
        """
        if params is None:
            params = {}

        self.periods = get_alias(params, 'periods', 'periodi', default=1)
        params.setdefault('halfnpw', 0)
        # raw value: the engine adapter converts it for MATLAB (to_matlab_polarization)
        polarization = get_alias(params, 'polarization', 'polarizzazione', default='TM')
        Lambda = float(params.get('Lambda', self.Lambda))
        if energy_index is not None:
            raise ValueError("energy_index is not supported any more (it indexed an energy table that no longer "
                             "exists): pass the energies as energy=...")
        if energy is None:
            raise ValueError("You must specify the energy range (energy=...)")
        energy = np.array(energy).astype(float)
        eps_in = float(params['eps_in'])

        # kpar per energy point (this used to be computed inside RTAen.m): fixed angle unless
        # a fixed kx was requested instead.
        k0 = energy * conversion_factor
        # theta is the angle in the incidence medium, which for RTA.m / engine_py is eps_out
        # (the half space next to the top layers; see SpecularAmplitudes.m).
        kpar = kpar_from_angle(k0, float(params['eps_out']), theta) if kx == 0 else np.full(len(energy), float(kx))

        # Resolve every material's epsilon onto the requested energy grid, then hand the
        # whole layer stack off to the MATLAB engine for the actual RTA computation.
        materials_data = prepare_epsilon(self.layers_config['materials'], energy)
        interior_layers = self.interior_layers
        if emt:
            # Swap the periodic interior stack for its EMT-effective homogeneous layer.
            emt_key, emt_material, interior_layers = self.emt(energy)
            materials_data[emt_key] = emt_material

        # Call the MATLAB engine to compute RTA for the given energy grid.
        # nargout=6 additionally pulls SGlobal and rAll -- the latter carries
        # the full complex per-order reflection field (rx, ry, rz) for every
        # polarization state that was actually solved (see resolve_polarization()
        # in RTA.m). This is where the complex specular r_TE/r_TM coefficients
        # (rs / rp of the result, engine convention: see engine.to_fresnel_convention) come from.
        # engine.RTA runs RTA.m (backend 'matlab', default) or emerald/engine_py
        # (backend 'python'): params['backend'] or EMERALD_BACKEND; params['n_jobs']
        # sets the worker processes of the Python engine.
        [R, T, A2, signs, SGlobal, rAll] = engine.RTA(Lambda, float(self.periods), materials_data, self.top_layers,
                                       interior_layers, self.bottom_layers, energy, kpar,
                                       eps_in, float(params['eps_out']), float(params['halfnpw']),
                                       polarization, nargout=6, backend=params.get('backend'),
                                       n_jobs=params.get('n_jobs', 1))

        AA = np.array(A2)
        Atot = np.sum(AA, axis=1)
        result = {'R': np.array(R), 'T': np.array(T), 'Al': AA, 'A': Atot, 'Atot': Atot, 's': signs, 'energy': energy}

        # Specular (n=0 diffraction order) complex reflection coefficients,
        # split by polarization. Column order in rAll.rx/ry matches
        # resolve_polarization() in RTA.m: column 0 is always TM (r = rx at
        # the specular order), and column 1 -- present only when both states
        # were solved, i.e. polarization='unpolarized' -- is TE (r = ry).
        # NOTE: MATLAB drops a trailing singleton dimension, so rAll.rx/ry
        # come back 2-D (points x Nh) when only one polarization was solved,
        # and 3-D (points x Nh x 2) for 'unpolarized'.
        rx_all = np.asarray(rAll['rx'], dtype=complex)
        ry_all = np.asarray(rAll['ry'], dtype=complex)
        spec = int(params['halfnpw'])  # 0-based index of the n=0 order
        result['rAll'] = {k: np.asarray(v) for k, v in rAll.items()}
        pol_str = polarization if isinstance(polarization, str) else None
        if rx_all.ndim == 3 and rx_all.shape[-1] >= 2:
            result['rp'] = rx_all[:, spec, 0]   # TM
            result['rs'] = ry_all[:, spec, 1]   # TE
        elif pol_str is not None and pol_str.lower() in ('tm', 'p'):
            result['rp'] = rx_all[:, spec] if rx_all.ndim == 2 else rx_all[:, spec, 0]
        elif pol_str is not None and pol_str.lower() in ('te', 's'):
            result['rs'] = ry_all[:, spec] if ry_all.ndim == 2 else ry_all[:, spec, 0]
        plot_kind = get_alias(params, 'plot', 'grafico', default='')
        if plot_kind:
            fig, ax = plt.subplots()
            if 'R' in plot_kind:
                plt.plot(energy, result['R'], label='R')
            if 'T' in plot_kind:
                plt.plot(energy, result['T'], label='T')
            if 'A' in plot_kind:
                plt.plot(energy, result['A'], 'k', label='A')
            if signs is not None and not params.get('vertical_lines_off', False):
                differences = np.diff(signs).flatten()
                sign_changes = np.where(differences != 0)
                for change_point in sign_changes:
                    plt.vlines(energy[change_point], ymin=0, ymax=1, color='black', linestyle='--', linewidth=1)
            plt.legend()
            plt.ylim([0, 1])
            default_xlim = [min(energy), max(energy)]
            xlims = params.get('xlim', default_xlim)
            plt.xlim(xlims)
            if 'f' in plot_kind:
                ax.xaxis.set_major_formatter(formatter)
                ax.yaxis.set_major_formatter(formatter)
            plt.xlabel("Energy (eV)")
            if font := params.get('fontsize'):
                plt.rcParams.update({'font.size': font})
            if file := params.get('file'):
                plt.savefig(file)
            if params.get('not_close_plot') is None:
                plt.show()

        return result

    def rta_grid(self, energy, kx, params=None, emt=False):
        """
        rta_energy() on a whole (kx, energy) grid in one call of the Python engine
        (emerald/engine_py.rta_grid): same inputs as rta_energy(energy, kx=kx_i, params)
        for every kx_i, without the Python loop. Python backend only.

        params as in rta_energy (eps_in, eps_out, periods, halfnpw, Lambda, polarization),
        plus 'n_jobs' (worker processes over the grid points).

        Returns a dict: 'R', 'T', 'A' (Nk, Nw); 'rx', 'ry', 'rz' (Nk, Nw, Nh, Npol);
        'kx_orders' (Nk, Nw, Nh); 'rp' (TM) and/or 'rs' (TE) specular (Nk, Nw), with the
        same polarization rules as rta_energy ('unpolarized' gives both).
        """
        from . import engine_py
        if params is None:
            params = {}
        self.periods = get_alias(params, 'periods', 'periodi', default=1)
        halfnpw = int(params.get('halfnpw', 0))
        polarization = get_alias(params, 'polarization', 'polarizzazione', default='TM')
        Lambda = float(params.get('Lambda', self.Lambda))
        energy = np.array(energy).astype(float)
        kx = np.atleast_1d(np.asarray(kx, dtype=float))
        materials_data = prepare_epsilon(self.layers_config['materials'], energy)
        interior_layers = self.interior_layers
        if emt:
            emt_key, emt_material, interior_layers = self.emt(energy)
            materials_data[emt_key] = emt_material
        res = engine_py.rta_grid(Lambda, float(self.periods), materials_data, self.top_layers,
                                 interior_layers, self.bottom_layers, energy, kx,
                                 float(params['eps_in']), float(params['eps_out']), halfnpw,
                                 polarization, n_jobs=params.get('n_jobs', 1))
        pol_str = polarization.lower() if isinstance(polarization, str) else None
        if res['rx'].shape[-1] >= 2:
            res['rp'] = res['rx'][..., halfnpw, 0]   # TM
            res['rs'] = res['ry'][..., halfnpw, 1]   # TE
        elif pol_str in ('tm', 'p'):
            res['rp'] = res['rx'][..., halfnpw, 0]
        elif pol_str in ('te', 's'):
            res['rs'] = res['ry'][..., halfnpw, 0]
        res['energy'] = energy
        res['kx'] = kx
        return res

    def ellipsometry(self, energy=None, energy_index=None, params=None, theta=0, kx=0):
        """Compute the ellipsometric angles (Psi, Delta), the complex reflectance
        ratio rho=rp/rs, and the pseudo-dielectric function  a spectroscopic
        ellipsometer would measure on this stack vs. energy, at fixed angle of
        incidence (or kx) -- for direct comparison against experimental
        ellipsometry data (e.g. to validate/fit a material's dielectric function).
        Only valid for a laterally homogeneous (non-grating) stack. Convention: exp(-i w t), as the stored
        materials (Im eps > 0 = loss): rho = r_p / r_s with r_p = (eps2 kz1 - eps1 kz2)/(eps2 kz1 + eps1 kz2),
        Delta = arg(rho) (e.g. -67.5 deg for eps = 4 + 1i at 65 deg), <eps> with eps2 > 0 for absorbing samples.
        The angle is in the incidence medium eps_out (the ambient of the two-phase inversion).

        Returns a dict: 'Psi_deg', 'Delta_deg', 'rho' (complex), 'eps1', 'eps2'
        (real/imag parts of the pseudo-dielectric function), 'eps_pseudo'
        (complex), 'theta0_deg', 'energy'.
        """
        if params is None:
            params = {}

        self.periods = get_alias(params, 'periods', 'periodi', default=1)
        params.setdefault('halfnpw', 0)
        Lambda = float(params.get('Lambda', self.Lambda))
        if energy_index is not None:
            raise ValueError("energy_index is not supported any more (it indexed an energy table that no longer "
                             "exists): pass the energies as energy=...")
        if energy is None:
            raise ValueError("You must specify the energy range (energy=...)")
        energy = np.array(energy).astype(float)
        eps_in = float(params['eps_in'])
        eps_out = float(params['eps_out'])

        # Non-grating guard: done here in Python, since the layer definitions
        # (with their 'fg' filling factor) already live on this side.
        all_layers = self.top_layers + self.interior_layers + self.bottom_layers
        grating_layers = [i for i, l in enumerate(all_layers) if l.get('fg', 1) != 1]
        if grating_layers:
            raise ValueError("ellipsometry() only supports laterally homogeneous (non-grating) stacks")

        k0 = energy * conversion_factor
        kpar = kpar_from_angle(k0, eps_out, theta) if kx == 0 else np.full(len(energy), float(kx))

        materials_data = prepare_epsilon(self.layers_config['materials'], energy)
        interior_layers = self.interior_layers

        [rp0, rs0, Kxn0] = engine.SpecularAmplitudes(
            Lambda, float(self.periods), materials_data, self.top_layers,
            interior_layers, self.bottom_layers, energy, kpar,
            eps_in, eps_out, float(params['halfnpw']), nargout=3,
            backend=params.get('backend'), n_jobs=params.get('n_jobs', 1))

        rp0 = np.array(rp0).flatten().astype(complex)
        rs0 = np.array(rs0).flatten().astype(complex)
        Kxn0 = np.array(Kxn0).flatten().astype(complex)

        # --- Ellipsometry post-processing (pure Python, no MATLAB involved) ---
        # Engine r (exp(+i w t)) -> Fresnel coefficients in the exp(-i w t) convention of the stored materials,
        # r_p = (eps2 kz1 - eps1 kz2)/(eps2 kz1 + eps1 kz2): rho = r_p / r_s, Delta = arg(rho), and the two-phase
        # inversion below gives <eps> = eps1 + i eps2 with eps2 > 0 for an absorbing sample (fixed 2026-12-03:
        # rho was conjugated, i.e. Delta had the opposite sign and eps2 < 0).
        rs, rp = engine.to_fresnel_convention(rs0, rp0)
        rho = rp / rs
        Psi = np.arctan(np.abs(rho))
        Delta = np.angle(rho)

        # Two-phase (ambient/substrate) pseudo-dielectric-function inversion:
        #   <eps> = eps_amb * sin(theta0)^2 * (1 + tan(theta0)^2*((1-rho)/(1+rho))^2)
        # Ambient = eps_out (see angle-convention caveat above); theta0 is
        # derived from kx/k0 (Kxn0) and eps_out directly, not from the nominal
        # `theta` argument.
        eps_amb = eps_out
        theta0 = np.arcsin(Kxn0 / np.sqrt(eps_amb))
        if np.any(np.abs(theta0.real) < np.deg2rad(5)):
            warnings.warn(
                "ellipsometry(): some angle(s) are within 5 deg of normal incidence, where rho -> -1 and the "
                "pseudo-dielectric function is ill-conditioned"
            )
        w = (1 - rho) / (1 + rho)
        eps_pseudo = eps_amb * np.sin(theta0)**2 * (1 + np.tan(theta0)**2 * w**2)

        result = {
            'Psi_deg': np.degrees(Psi),
            'Delta_deg': np.degrees(Delta),
            'rho': rho,
            'eps1': eps_pseudo.real,
            'eps2': eps_pseudo.imag,
            'eps_pseudo': eps_pseudo,
            'theta0_deg': np.degrees(theta0.real),
            'energy': energy,
        }
        plot_kind = get_alias(params, 'plot', 'grafico', default='')
        if plot_kind:
            fig, ax = plt.subplots()
            if 'Psi' in plot_kind:
                plt.plot(energy, result['Psi_deg'], label=r'$\Psi$')
            if 'Delta' in plot_kind:
                plt.plot(energy, result['Delta_deg'], label=r'$\Delta$')
            if 'eps1' in plot_kind:
                plt.plot(energy, result['eps1'], label=r'$\langle\varepsilon_1\rangle$')
            if 'eps2' in plot_kind:
                plt.plot(energy, result['eps2'], label=r'$\langle\varepsilon_2\rangle$')
            plt.legend()
            default_xlim = [min(energy), max(energy)]
            xlims = params.get('xlim', default_xlim)
            plt.xlim(xlims)
            plt.xlabel("Energy (eV)")
            if font := params.get('fontsize'):
                plt.rcParams.update({'font.size': font})
            if file := params.get('file'):
                plt.savefig(file)
            if params.get('not_close_plot') is None:
                plt.show()

        return result

    def rta_angles(self, angles, energy, params=None, emt=False):
        """Compute reflectance/transmittance/absorbance vs. incidence angle, at fixed energy.
        If emt=True, the interior stack is replaced by its single EMT-homogenized layer

        params['polarization'] (alias 'polarizzazione') selects the incident polarization;
        see rta_energy() for accepted values.
        """
        if params is None:
            params = {}
        Lambda = float(params.get('Lambda', self.Lambda))
        self.periods = get_alias(params, 'periods', 'periodi', default=1)
        polarization = get_alias(params, 'polarization', 'polarizzazione', default='TM')
        energy = float(energy)
        angles = np.array(angles).astype(float)
        eps_in = float(params['eps_in'])

        # Same unified solver as rta_energy, sweeping angle instead of energy: kpar varies.
        k0 = energy * conversion_factor
        kpar = kpar_from_angle(k0, float(params['eps_out']), angles)
        energy_array = np.full(len(angles), energy)

        materials_data = prepare_epsilon(self.layers_config['materials'], energy_array)
        interior_layers = self.interior_layers
        if emt:
            # Swap the periodic interior stack for its EMT-effective homogeneous layer.
            emt_key, emt_material, interior_layers = self.emt(energy_array)
            materials_data[emt_key] = emt_material

        # Run the calculation
        [R, T, AA, signs] = engine.RTA(Lambda, float(self.periods), materials_data, self.top_layers,
                                       interior_layers, self.bottom_layers, energy_array, kpar,
                                       eps_in, float(params['eps_out']), float(params.get('halfnpw', 0)),
                                       polarization, nargout=4, backend=params.get('backend'),
                                       n_jobs=params.get('n_jobs', 1))

        A = np.array(AA)
        try:
            Atot = np.sum(A, axis=1)
        except:
            Atot = np.sum(A)

        result = {'R': np.array(R), 'T': np.array(T), 'A': A, 'Atot': Atot, 'angles': angles, 's': np.array(signs)}
        plot_kind = get_alias(params, 'plot', 'grafico', default='')
        if plot_kind:
            if 'R' in plot_kind:
                plt.plot(angles, result['R'], label='R')
            if 'T' in plot_kind:
                plt.plot(angles, result['T'], label='T')
            if 'A' in plot_kind:
                plt.plot(angles, result['Atot'], 'k', label='A')
            if params.get('not_legend') is None:
                plt.legend()
            plt.ylim([0, 1])
            plt.xlim([0, 90])
            plt.xlabel(r"$\theta$")
            plt.ylabel("R")

            if title := get_alias(params, 'plot_title', 'titolo_grafico', default=None):
                plt.title(title)
            if font := params.get('fontsize'):
                plt.rcParams.update({'font.size': font})
            if file := params.get('file'):
                plt.savefig(file)
            plt.show()
        return result

    def fields(self, energy, theta=0, nx=80, nz=80, kx=None, params=None, absolute=False, symmetry=True, emt=False):
    # Compute the Hy/Ex/Ez/Sz field profiles through the multilayer stack at one energy/angle.
        if params is None:
            params = {}

        self.periods = get_alias(params, 'periods', 'periodi', default=self.periods)
        material_thickness = sum(self.thickness_list) * self.periods
        halfnpw = params.get('halfnpw', 0)
        if kx is None:
            # stackFieldsCore.m: the incidence medium (next to the top layers) is eps_in
            kx = kpar_from_angle(energy * conversion_factor, params.get('eps_in', 1), theta)

        plot_kind = get_alias(params, 'plot', 'grafico', default='')
        return_result = params.get('return_result', True)
        Lambda = float(params.get('Lambda', self.Lambda))
        extL = material_thickness * self.extL_default
        if extL_coeff := params.get('extL_coeff'):
            extL = material_thickness * extL_coeff
        if extL_dist := params.get('extL_dist'):
            extL = extL_dist

        energy_array = ensure_array(energy).astype(float)
        # Same pattern as rta_energy: prepare materials on the grid, then call MATLAB.
        materials_data = prepare_epsilon(self.layers_config['materials'], energy_array)
        interior_layers = self.interior_layers
        if emt:
            # Swap the periodic interior stack for its EMT-effective homogeneous layer.
            emt_key, emt_material, interior_layers = self.emt(energy_array)
            materials_data[emt_key] = emt_material
        [x, z, Hy, Ex, Ez, Sz, er] = engine.stackFieldsTM(Lambda, float(self.periods), materials_data,
                                                       self.top_layers, interior_layers, self.bottom_layers,
                                                       float(energy), float(kx),
                                                       float(params['eps_in']), float(params['eps_out']),
                                                       float(halfnpw), float(nx), float(nz), float(extL),
                                                       backend=params.get('backend'))

        ert = np.array(er)
        thicknesses, eps_layers = ert[1, :], ert[0, :]

        # Same layer order as passed to fields_tm2 (top + interior*periods + bottom), padded
        # with a non-grating placeholder on each side for the two extL boundary entries in
        # `er`, so grating layers can be flagged and colored distinctly in the plot below,
        # regardless of the sign of their epsilon.
        physical_layers = self.top_layers + list(interior_layers) * int(self.periods) + self.bottom_layers
        is_grating = [False] + [l.get('fg', 1) != 1 for l in physical_layers] + [False]

        layer_types = []
        for grating, eps in zip(is_grating, eps_layers):
            if grating:
                v = 3
            elif eps == 0:
                v = 0
            elif eps > 0:
                v = 1
            else:
                v = 2
            layer_types.append(v)
        layers_dict = {'thicknesses': thicknesses, 'types': layer_types, 'eps': eps_layers}
        result = {'x': np.array(x), 'z': np.array(z), 'Hy': np.array(Hy), 'Ex': np.array(Ex),
                  'Ez': np.array(Ez), 'Sz': np.array(Sz), 'layers': layers_dict}

        if kx is not None and symmetry:
            params2 = params.copy()
            params2.update({'plot': '', 'grafico': '', 'kb': False, 'return_result': True})
            sym_result = self.fields(energy, theta, nx, nz, -kx, params2, absolute, symmetry=False, emt=emt)
            result['Hy'] = (result['Hy'] + sym_result['Hy']) / 2
            result['Ex'] = (result['Ex'] + sym_result['Ex']) / 2
            result['Ez'] = (result['Ez'] + sym_result['Ez']) / 2
            result['Sz'] = (result['Sz'] + sym_result['Sz']) / 2

        if font := params.get('fontsize'):
            plt.rcParams.update({'font.size': font})
        if params.get('kb', False):
            kb = get_bloch_k(result, round(nx / 2), extL * 1e-9,
                             plot=get_alias(params, 'kb_plot', 'kb_grafico', default=False))
            result['kb'] = kb
        if plot_kind:
            xp = params.get('xp', round(nx / 2))
            plot_field(result, plot_kind, absolute=absolute, xp=xp, filename=params.get('file'), params=params)

        if return_result:
            return result
        else:
            return None

    def update_thickness(self, d):
        """Set every interior layer to thickness d (updating the total period thickness accordingly)."""
        self.period_thickness = d * len(self.interior_layers)
        for el in self.interior_layers:
            el['thickness'] = d

    def bands1D(self, P, Q, path, eps1, eps2, backend=None):
        """Real photonic bands of an eps1/eps2 stack (fraction 0.5, period = period_thickness) along
        `path` ((steps, 2) points in units of 2 pi / period), via engine.bands1D (bands1D.m or its
        Python port; backend as params['backend']). Returns {'energy' (steps, 3N) [eV], 'pbn' (0-based)}."""
        cell = {'Lx': self.period_thickness * 1e-9, 'Lz': self.period_thickness * 1e-9}
        return engine.bands1D(eps1, eps2, cell, P, Q, path, backend=backend)

    def _literal_band_layers(self):
        """interior_layers for bands2D_main.m, which reads epsB of each layer: '' -> epsA."""
        return [dict(el, epsB=el['epsB'] or el['epsA']) for el in self.interior_layers]

    def bands2D(self, energy, kx, params=None):
        """Complex band structure k_z(E, kx) of the periodic cell (interior_layers) of the stack.

        params:
          Q (default 20)      harmonics -Q..Q along z
          pol ('TM')          'TM'/'p' or 'TE'/'s' (method 'corrected')
          method              'corrected' (default): engine_py.bands.bloch_bands, any number of homogeneous
                              uniaxial layers, TM/TE separated, Li factorization, k0 = E * EV_TO_K0;
                              'literal': bands2D_main.m behaviour (MATLAB or its Python port, params['backend']):
                              first two layers only (eps_z, isotropic), P, Lambda (lateral period Lx [m]), f
          field (False)       also return the H_y (TM) / E_y (TE) harmonics of the mode
          n_jobs (1)          worker processes (method 'corrected')
        Returns a dict: kz (Nk, Nw) [1/m] (corrected only), kz_norm (Nk, Nw) = k_z / (2 pi / Lz),
        atl (Nw, Nk) = kz_norm.T (layout of bands2D_main / bandplot.py), energy, kx, Lz [nm], method,
        [field], and for 'literal' G (N, 2).
        """
        params = {} if params is None else dict(params)
        energy = np.atleast_1d(np.asarray(energy, dtype=float))
        kx = np.atleast_1d(np.asarray(kx, dtype=float))
        Q = int(params.get('Q', 20))
        method = params.get('method', 'corrected')
        Lz = self.period_thickness * 1e-9          # m, for the literal engine call
        materials_data = prepare_epsilon(self.layers_config['materials'], energy)
        out = {'energy': energy, 'kx': kx, 'Lz': self.period_thickness, 'method': method}
        if method == 'literal':
            atl, field, G = engine.bands2D_main(energy, kx, materials_data, self._literal_band_layers(),
                                                float(params.get('f', 0.5)),
                                                float(params.get('Lambda', self.Lambda)), Lz,
                                                int(params.get('P', 0)), Q, backend=params.get('backend'))
            atl = np.asarray(atl).reshape(energy.size, kx.size)
            out.update(atl=atl, kz_norm=atl.T, G=np.asarray(G))
            if params.get('field', False):
                out['field'] = np.asarray(field).reshape(energy.size, kx.size, -1)
            return out
        if method != 'corrected':
            raise ValueError("params['method'] must be 'corrected' or 'literal'")
        eps_x, eps_z, thick = [], [], []
        for el in self.interior_layers:
            if el.get('epsB') or el.get('fg', 1) != 1:
                raise ValueError('bands2D: grating layers in the periodic cell are not supported '
                                 "(use params['method'] = 'literal')")
            m = materials_data[el['epsA']]
            eps_x.append(np.broadcast_to(np.asarray(m['epsx'], dtype=complex), energy.shape))
            eps_z.append(np.broadcast_to(np.asarray(m['epsz'], dtype=complex), energy.shape))
            thick.append(float(el['thickness']))
        from .engine_py.bands import bloch_bands
        r = bloch_bands(energy, kx, eps_x, eps_z, thick, Q, params.get('pol', 'TM'),
                        field=params.get('field', False), n_jobs=params.get('n_jobs', 1))
        out.update(kz=r['kz'], kz_norm=r['kz_norm'], atl=r['kz_norm'].T, Gz=r['Gz'])
        if 'field' in r:
            out['field'] = r['field']
        return out

    def bands2Dz(self, energy, kx, params=None, only_save=False, file=None):
        """Former entry point of the literal band code (it called the missing bands2Dbis.m):
        now bands2D with method 'literal'. Returns (atl, field, G) as bands2D_main."""
        params = dict(params or {}, method='literal', field=True)
        r = self.bands2D(energy, kx, params)
        return r['atl'], r['field'], r['G']

    def bands2D_prepare(self, energy, kx, params=None, file=None):
        """Save the inputs for a 2D band-structure calculation to a .mat file, without running it."""
        if params is None:
            params = {}

        epsilon_data = prepare_epsilon(self.layers_config['materials'], energy)
        jobid = params.get('jobid', '')
        if file is None and params.get('file') is not None:
            file = params.get('file')
        # create a temporary file if none was specified
        if file is None:
            temp_file = tempfile.NamedTemporaryFile(
                suffix=".mat",
                delete=False
            )

            file = temp_file.name
            temp_file.close()

        P = params.get('P', 0)
        Q = params.get('Q', 0)
        eng.bands2D_prepare(file, energy, kx, epsilon_data, self._literal_band_layers(),
                            float(params.get('f', 0.5)),
                            float(params.get('Lambda')), float(self.period_thickness * 1e-9),
                            float(P), float(Q), str(jobid), nargout=1
                            )

        return file

    def bands2D_remote(self, energy, kx, params=None):
        """Submit a 2D band-structure calculation as a batch job on a remote host."""
        if params is None:
            params = {}

        pkg = os.path.dirname(os.path.abspath(__file__))
        with open(os.path.join(pkg, "templates", "job.txt")) as f:
            job_template = f.read()

        host = params.get("host", "ly2")
        jobid = remote_job_id(host)
        params['jobid'] = jobid
        path = f"bande/jobs/{jobid}"
        inputfile = self.bands2D_prepare(energy, kx, params)

        subprocess.run(
            ["ssh", host, f"mkdir -p {path}"],
            check=True, timeout=9,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )

        job_content = job_template.format(
            id=str(jobid), timeout=9,
            partition=params['partition']
        )

        with tempfile.NamedTemporaryFile(
                mode="w",
                delete=False
        ) as tmp:

            tmp.write(job_content)
            jobfile = tmp.name

        try:
            subprocess.run(
                ["scp",
                 os.path.join(pkg, "bandplot.py"),
                 f"{host}:{path}"],
                check=True, timeout=9,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )

            subprocess.run(
                ["scp",
                 inputfile,
                 f"{host}:{path}/in.mat"],
                check=True, timeout=9,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )

            subprocess.run(
                ["scp",
                 os.path.join(pkg, "templates", "script.m"),
                 f"{host}:{path}/script.m"],
                check=True, timeout=9,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )

            subprocess.run(
                ["scp",
                 jobfile,
                 f"{host}:{path}/job.j"],
                check=True, timeout=9,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )

        finally:
            os.remove(jobfile)
            os.remove(inputfile)

        cmd = f"""
        cd {path}
        sbatch job.j
        """

        subprocess.run(
            ["ssh", host, cmd],
            check=True, timeout=9,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL
        )

        if USE_DATABASE:
            lx = params['Lambda'] * 1e9
            lz = self.period_thickness
            data = {'id': jobid, 'computer': host, 'system': self.system_name, 'filename': self.filepath,
                    'Q': params.get('Q', 0), 'P': params.get('P', 0),
                    'lx': lx, 'lz': lz, 'steps_energy': len(energy), 'steps_kx': len(kx),
                    'energy_min': energy[0], 'energy_max': energy[-1], 'kx_max': max(kx)}
            insert_row(data)
        return jobid
