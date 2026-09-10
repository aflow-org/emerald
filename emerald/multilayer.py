# Copyright (C) 2026 AFLOW-EMERALD group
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

from .functions import *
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
        self.energies = 1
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
        """Discard the imaginary part of every material's epsilon data (in place).
        Can be used for tests or comparisons with lossless models."""
        for key, el in self.epsilon_data.items():
            real_matrix = np.real(el)
            contiguous_matrix = np.copy(real_matrix)
            self.epsilon_data[key] = contiguous_matrix

    def get_thicknesses(self):
        """Return the thickness of each interior layer as an array."""
        thicknesses = [el['thickness'] for el in self.interior_layers]
        return np.array(thicknesses)

    # --- Legacy EMT methods (emt3/emt_energy/emt_angle/emt_bars), replaced by emt_epsilon ---
    # Kept commented for reference.
    #
    # def emt3(self, energy):
    #     """Compute the effective-medium (parallel, perpendicular) permittivity at one energy."""
    #     ff = self.get_thicknesses() / self.period_thickness
    #     epsilon_values = [get_epsilon_value(self.epsilon_data, 'z', int(el['epsB']), energy) for el in
    #                       self.interior_layers]
    #     eps_array = np.array(epsilon_values)
    #     eps_par = 1 / np.sum(ff / eps_array)
    #     eps_perp = np.sum(ff * eps_array)
    #     return np.array([eps_par, eps_perp])
    #
    # def emt_energy(self, energy=None):
    #     """Compute the effective-medium permittivity over a range of energies, as a DataFrame."""
    #     if energy is None:
    #         energy = [1]
    #     elif not (isinstance(energy, list) or isinstance(energy, np.ndarray)):
    #         energy = [energy]
    #
    #     eps = np.array([self.emt3(en) for en in energy])
    #     result = {'energy': energy, 'epspar': eps[:, 0], 'epsperp': eps[:, 1]}
    #     return pd.DataFrame(result)
    #
    # def emt_angle(self, energy, angles):
    #     """Compute the effective-medium dispersion factor as a function of incidence angle, at fixed energy."""
    #     n = len(angles)
    #     angles = np.array(angles)
    #     deg = np.pi / 180
    #     eps = self.emt3(energy)
    #     eps_par = eps[0]
    #     eps_perp = eps[1]
    #     result = np.ones((n,), dtype=complex)
    #     for i, phi in enumerate(angles):
    #         result[i] = (np.sin(phi * deg) ** 2) / eps_par + (np.cos(phi * deg) ** 2) / eps_perp
    #     return result
    #
    # def emt_bars(self, energy):
    #     """Classify the effective-medium type across energy and run-length encode it into colored bars."""
    #     eps_eff = self.emt_energy(energy)
    #     eps_par_real = np.real(eps_eff['epspar'])
    #     eps_perp_real = np.real(eps_eff['epsperp'])
    #     types = determine_type(list(eps_par_real), list(eps_perp_real))
    #     bars = run_length_encode(types)
    #     return bars

    def epsilon(self, energy: np.ndarray):
        """Compute the interior-layer epsilon(z) values for a range of energies (energy, eps_layer1, eps_layer2, ...)."""
        ff = self.get_thicknesses() / self.period_thickness  # kept for parity with emt3, not used below

        # Convert 'epsB' to an integer array once (optimization)
        epsB_indices = np.array([int(el['epsB']) for el in self.interior_layers])

        # Vectorized approach: compute epsilon values for all energies and layers
        epsilon_values = np.array([
            [get_epsilon_value(self.epsilon_data, 'z', epsB, en)
             for epsB in epsB_indices]
            for en in energy
        ])

        result = np.column_stack((energy, epsilon_values))

        return result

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

        epsx_eff = np.zeros(len(energy_array), dtype=complex)
        inv_epsz_eff = np.zeros(len(energy_array), dtype=complex)
        for f, el in zip(ff, self.interior_layers):
            mat = materials_grid[el['epsA']]
            epsx_eff += f * mat['epsx']
            inv_epsz_eff += f / mat['epsz']
        epsz_eff = 1 / inv_epsz_eff

        return pd.DataFrame({'energy': energy_array, 'epsx': epsx_eff, 'epsz': epsz_eff})

    def emt(self, energy_array):
        """Collapse the real interior stack into a single homogeneous layer whose epsx/epsz
        reproduce the EMT effective values over `energy_array`. Used by rta_energy/rta_angles/
        fields when called with `emt=True`; only the interior of the system is affected -- top/
        bottom layers and eps_in/eps_out are left exactly as they are."""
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

    def get_epsilon(self, energy):
        """Return the epsilon value of each interior layer at the given energy."""
        epsilon_values = [get_epsilon_value(self.epsilon_data, 'z', int(el['epsB']), energy) for el in
                          self.interior_layers]
        return epsilon_values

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
        polarization = to_matlab_polarization(get_alias(params, 'polarization', 'polarizzazione', default='TM'))
        Lambda = float(params.get('Lambda', self.Lambda))
        if energy_index is not None:
            energy = self.energies[:, energy_index]
        elif energy is None:
            raise Exception("You must specify the energy range or its index")
        energy = np.array(energy).astype(float)
        eps_in = float(params['eps_in'])

        # kpar per energy point (this used to be computed inside RTAen.m): fixed angle unless
        # a fixed kx was requested instead.
        k0 = energy * conversion_factor
        kpar = k0 * np.sqrt(eps_in) * np.sin(theta * deg) if kx == 0 else np.full(len(energy), float(kx))

        # Resolve every material's epsilon onto the requested energy grid, then hand the
        # whole layer stack off to the MATLAB engine for the actual RTA computation.
        materials_data = prepare_epsilon(self.layers_config['materials'], energy)
        interior_layers = self.interior_layers
        if emt:
            # Swap the periodic interior stack for its EMT-effective homogeneous layer.
            emt_key, emt_material, interior_layers = self.emt(energy)
            materials_data[emt_key] = emt_material

        # Call the MATLAB engine to compute RTA for the given energy grid
        [R, T, A2, signs] = eng.RTA(Lambda, float(self.periods), materials_data, self.top_layers,
                                       interior_layers, self.bottom_layers, energy, kpar,
                                       eps_in, float(params['eps_out']), float(params['halfnpw']),
                                       polarization, nargout=4)

        AA = np.array(A2)
        Atot = np.sum(AA, axis=1)
        result = {'R': np.array(R), 'T': np.array(T), 'Al': AA, 'A': Atot, 'Atot': Atot, 's': signs, 'energy': energy}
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

    def ellipsometry(self, energy=None, energy_index=None, params=None, theta=0, kx=0):
        """Compute the ellipsometric angles (Psi, Delta), the complex reflectance
        ratio rho=rp/rs, and the pseudo-dielectric function  a spectroscopic
        ellipsometer would measure on this stack vs. energy, at fixed angle of
        incidence (or kx) -- for direct comparison against experimental
        ellipsometry data (e.g. to validate/fit a material's dielectric function).
        Only valid for a homogeneous (non-grating) stack: every layer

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
            energy = self.energies[:, energy_index]
        elif energy is None:
            raise Exception("You must specify the energy range or its index")
        energy = np.array(energy).astype(float)
        eps_in = float(params['eps_in'])
        eps_out = float(params['eps_out'])

        # Non-grating guard: done here in Python, since the layer definitions
        # (with their 'fg' filling factor) already live on this side.
        all_layers = self.top_layers + self.interior_layers + self.bottom_layers
        grating_layers = [i for i, l in enumerate(all_layers) if l.get('fg', 1) != 1]
        if grating_layers:
            raise ValueError(
                "ellipsometry() only supports laterally homogeneous (non-grating) stacks"
            )

        k0 = energy * conversion_factor
        kpar = k0 * np.sqrt(eps_in) * np.sin(theta * deg) if kx == 0 else np.full(len(energy), float(kx))

        materials_data = prepare_epsilon(self.layers_config['materials'], energy)
        interior_layers = self.interior_layers

        [rp0, rs0, Kxn0] = eng.SpecularAmplitudes(
            Lambda, float(self.periods), materials_data, self.top_layers,
            interior_layers, self.bottom_layers, energy, kpar,
            eps_in, eps_out, float(params['halfnpw']), nargout=3)

        rp0 = np.array(rp0).flatten().astype(complex)
        rs0 = np.array(rs0).flatten().astype(complex)
        Kxn0 = np.array(Kxn0).flatten().astype(complex)

        # --- Ellipsometry post-processing (pure Python, no MATLAB involved) ---
        rp = -rp0
        rs = rs0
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
                "ellipsometry(): some angle(s) are within 5 deg of normal incidence, where "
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
        polarization = to_matlab_polarization(get_alias(params, 'polarization', 'polarizzazione', default='TM'))
        energy = float(energy)
        angles = np.array(angles).astype(float)
        eps_in = float(params['eps_in'])

        # Same unified solver as rta_energy, sweeping angle instead of energy: kpar varies.
        k0 = energy * conversion_factor
        kpar = k0 * np.sqrt(eps_in) * np.sin(angles * deg)
        energy_array = np.full(len(angles), energy)

        materials_data = prepare_epsilon(self.layers_config['materials'], energy_array)
        interior_layers = self.interior_layers
        if emt:
            # Swap the periodic interior stack for its EMT-effective homogeneous layer.
            emt_key, emt_material, interior_layers = self.emt(energy_array)
            materials_data[emt_key] = emt_material

        # Run the calculation
        [R, T, AA, signs] = eng.RTA(Lambda, float(self.periods), materials_data, self.top_layers,
                                       interior_layers, self.bottom_layers, energy_array, kpar,
                                       eps_in, float(params['eps_out']), float(params.get('halfnpw', 0)),
                                       polarization, nargout=4)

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
        """Compute the Hy/Ex/Ez/Sz field profiles through the multilayer stack at one energy/angle.
        If emt=True, the interior stack is replaced by its single EMT-homogenized layer
        (see `emt_epsilon`); top/bottom layers and eps_in/eps_out are unaffected.
        """
        if params is None:
            params = {}

        self.periods = get_alias(params, 'periods', 'periodi', default=self.periods)
        material_thickness = sum(self.thickness_list) * self.periods
        halfnpw = params.get('halfnpw', 0)
        if kx is None:
            kx = energy * conversion_factor * params.get('eps_in', 1) * np.sin(theta * deg)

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
        [x, z, Hy, Ex, Ez, Sz, er] = eng.fields_tm(Lambda, float(self.periods), materials_data, self.top_layers,
                                                    interior_layers, self.bottom_layers, float(energy), float(kx),
                                                    float(params['eps_in']), float(params['eps_out']),
                                                    float(halfnpw), float(nx), float(nz),
                                                    float(extL), nargout=7)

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
            params2.update({'grafico': '', return_result: True})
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

    def bands1D(self, P, Q, path, eps1, eps2):
        """Run a 1D band-structure calculation via the MATLAB engine."""
        cell = {'Lx': self.period_thickness * 1e-9, 'Lz': self.period_thickness * 1e-9}
        res = eng.bands1D(eps1, eps2, cell, P, Q, path, nargout=1)
        return res

    def bands2Dz(self, energy, kx, params=None, only_save=False, file=None):
        """Run the 2D complex band-structure calculation for a bilayer period.

        Returns atl (NxM matrix of Bloch wavevector z-components), field (NxMxK eigenvector
        tensor used to reconstruct the fields), and G (Kx1 array).
        """
        if params is None:
            params = {}

        if file is None and (params.get('file') is not None):
            file = params.get('file')

        halfnpw = params.get('halfnpw', 0)
        P = params.get('P', 0)
        Q = params.get('Q', 0)
        epsilon = np.array(self.epsilon(energy), dtype=np.complex64)  # Ensure epsilon is a complex numpy array
        # Call to the MATLAB engine
        # energy_start, energy_end, epsilon, kx, fillingFactor, Lx, Lz, P, Q, halfnpw
        atl, field, G = eng.bands2Dbis(
            1, len(energy),
            epsilon, kx,
            float(params.get('f', 0.5)),
            float(params.get('Lambda')),
            float(self.period_thickness * 1e-9),
            float(P), float(Q), halfnpw, nargout=3
        )
        return atl, field, G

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

        halfnpw = params.get('halfnpw', 0)
        P = params.get('P', 0)
        Q = params.get('Q', 0)
        eng.bands2D_prepare(file, energy, kx, epsilon_data, self.interior_layers,
                            float(params.get('f', 0.5)),
                            float(params.get('Lambda')), float(self.period_thickness * 1e-9),
                            float(P), float(Q), str(jobid), nargout=1
                            )

        return file

    def bands2D_remote(self, energy, kx, params=None):
        """Submit a 2D band-structure calculation as a batch job on a remote host."""
        if params is None:
            params = {}

        with open("templates/job.txt") as f:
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
                 "bandplot.py",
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
                 "templates/script.m",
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
