# Copyright (C) 2026 AFLOW-EMERALD
# This file is distributed under the terms of the
# GNU General Public License v3.0 or later. See the file `LICENSE`
# in the root directory of this repository or,
# http://github.com/aflow-org/emerald/LICENCE.
#
# Written by Stefano Campanaro <stefano@campanaro.net>, 2026
# materials.py -- structure YAML files and materials: YAML / CSV / Quantum ESPRESSO / refractiveindex.info
# loaders, predefined materials, layer resolution (load_structure_layers) and the interpolation of every
# material on a calculation grid (prepare_epsilon).
import re

import numpy as np
import pandas as pd
import yaml
from refractiveindex import RefractiveIndexMaterial
from scipy.interpolate import interp1d

from .constants import EV_TO_K0
from .utils import add_bar, complex_cast, ensure_list, get_alias, numeric_dataframe, vector


def add_space_9digit(text):
    """Insert a space after the 9th decimal digit of numbers embedded in text (fixes glued-together columns)."""
    pattern = r'(\d+\.\d{9})(\d)'

    def replace(match):
        return match.group(1) + ' ' + match.group(2)

    result = re.sub(pattern, replace, text)
    return result


def read_yaml(filepath):
    """Load a structure-description YAML file and split it into structures / raw data / defaults."""
    with open(filepath, 'r') as file:
        content = yaml.load(file, yaml.FullLoader)
    structures = [x for x in content if str(x).startswith(('struttura', 'structure'))]
    result = {'structures': structures, 'data': content,
              'defaults': get_alias(content, 'defaults', 'predefiniti', default={})}
    return result


def parse_epsilon_lines(file_name):
    """Read a Quantum Espresso epsilon.x output file and split each data line into fields."""
    data = []
    with open(file_name, 'r') as file:
        lines = file.readlines()

    for line in lines:
        stripped = line.strip()
        if not stripped.startswith('#'):
            line_data = stripped.split()
            if len(line_data) == 4:
                data.append(line_data)
            else:
                data.append(add_space_9digit(stripped).split())
    return data


def epsilon_parser(params):
    """ Parse one or more epsilon.x output folders into a single energy/epsilon DataFrame.
        params is a dict with:
        folders: folder(s) containing epsilon.x .dat output files.
            A list can also be passed, useful if the calculation was split across several runs
            to get non-uniform sampling of the energy range; in that case the resulting
            dataframes are concatenated.
        prefix: prefix used for the calculation filenames.
        realPath and imPath: if given, used instead of folders/prefix to locate the data files.
            These can also be lists, for the same reason as folders.
    """
    columns = ['energy', 'eps_x', 'eps_y', 'eps_z']
    real_cols = ['energy', 'epsr_x', 'epsr_y', 'epsr_z']
    im_cols = ['energy', 'epsi_x', 'epsi_y', 'epsi_z']
    if real_path := params.get('realPath'):
        real_paths = ensure_list(real_path)
        im_paths = ensure_list(params.get('imPath', []))
    else:
        if not (params.get('folders') and params.get('prefix')):
            raise Exception('Folder or prefix not specified')
        folders = ensure_list(params['folders'])
        prefix = params.get('prefix', '')
        real_paths = [f"{folder}/epsr_{prefix}.dat" for folder in folders]
        im_paths = [f"{folder}/epsi_{prefix}.dat" for folder in folders]

    # Build a DataFrame from the parsed data
    im_present = bool(im_paths)
    if len(real_paths) != len(im_paths) and im_present:
        raise Exception('The number of paths for imaginary path does not match that of the actual parts')

    dataframes = []
    for n, real_path in enumerate(real_paths):
        if im_present:
            im_path = im_paths[n]
            rdf = numeric_dataframe(parse_epsilon_lines(real_path), real_cols)
            idf = numeric_dataframe(parse_epsilon_lines(im_path), im_cols)
            df = rdf.merge(idf, on=columns[0])
            for mul in range(1, 4):
                df[columns[mul]] = df[real_cols[mul]] + df[im_cols[mul]] * 1j
            df = df.drop(real_cols[1:4] + im_cols[1:4], axis=1)
        else:
            df = numeric_dataframe(parse_epsilon_lines(real_path), columns)
        dataframes.append(df)

    result = pd.concat(dataframes, ignore_index=True)
    if params.get('average'):
        result['eps'] = result[['eps_x', 'eps_y', 'eps_z']].mean(axis=1)
    return result


def get_epsilon_from_dat(layer):
    """Build an epsilon dataset for a layer whose permittivity comes from Quantum Espresso .dat output files."""
    layer['is_data_driven'] = True
    layer_name = get_alias(layer, 'name', 'nome', default='')
    folders = get_alias(layer, 'folders', 'cartelle', default=[])
    if folder := get_alias(layer, 'folder', 'cartella', default=None):
        folders = [folder]
    if prefix_path_raw := get_alias(layer, 'prefix_path', 'prepath', default=''):
        prefix_path = add_bar(prefix_path_raw)
        folders = [prefix_path + folder for folder in folders]
    average = False if get_alias(layer, 'anisotropic', 'anisotropico', default=False) else True
    params = {'folders': folders, 'prefix': layer.get('prefix', layer_name), 'average': average}
    data = epsilon_parser(params)
    if average:
        result = {'energy': vector(data['energy']), 'epsx': vector(data['eps']),
                  'epsz': vector(data['eps']), 'type': 1}
    else:
        result = {'energy': vector(data['energy']), 'epsx': vector(data['eps_x']),
                  'epsz': vector(data['eps_z']), 'type': 1}

    return result


def get_epsilon_from_csv(filepath):
    """Build an epsilon dataset for a layer from a csv file with energy/eps(x/z) columns."""
    data = pd.read_csv(filepath)
    result = {'energy': vector(data['energy']), 'type': 1}
    if 'epsz' in data.columns:
        result['epsx'] = vector(data['epsx'])
        result['epsz'] = vector(data['epsz'])
    else:
        result['epsx'] = vector(data['eps'])
        result['epsz'] = vector(data['eps'])
    return result


def _rii_n(formula_id, C, wl):
    """Refractive index of the dispersion formulas 1-9 of refractiveindex.info (wl in um)."""
    Cp = list(C) + [0.0] * 20
    if formula_id == 1:      # Sellmeier
        return np.sqrt(1 + Cp[0] + sum(C[i] * wl**2 / (wl**2 - C[i + 1]**2) for i in range(1, len(C) - 1, 2)))
    if formula_id == 2:      # Sellmeier-2
        return np.sqrt(1 + Cp[0] + sum(C[i] * wl**2 / (wl**2 - C[i + 1]) for i in range(1, len(C) - 1, 2)))
    if formula_id == 3:      # polynomial
        return np.sqrt(Cp[0] + sum(C[i] * wl**C[i + 1] for i in range(1, len(C) - 1, 2)))
    if formula_id == 4:      # RefractiveIndex.INFO
        nsq = Cp[0] + sum(Cp[i] * wl**Cp[i + 1] / (wl**2 - Cp[i + 2]**Cp[i + 3]) for i in (1, 5) if i < len(C))
        return np.sqrt(nsq + sum(C[i] * wl**C[i + 1] for i in range(9, len(C) - 1, 2)))
    if formula_id == 5:      # Cauchy
        return Cp[0] + sum(C[i] * wl**C[i + 1] for i in range(1, len(C) - 1, 2))
    if formula_id == 6:      # gases
        return 1 + Cp[0] + sum(C[i] / (C[i + 1] - wl**-2.0) for i in range(1, len(C) - 1, 2))
    if formula_id == 7:      # Herzberger
        L = 1 / (wl**2 - 0.028)
        return Cp[0] + Cp[1] * L + Cp[2] * L**2 + sum(C[i] * wl**(2 * (i - 2)) for i in range(3, len(C)))
    if formula_id == 8:      # Retro
        t = Cp[0] + Cp[1] * wl**2 / (wl**2 - Cp[2]) + Cp[3] * wl**2
        return np.sqrt((2 * t + 1) / (1 - t))
    if formula_id == 9:      # exotic
        return np.sqrt(Cp[0] + Cp[1] / (wl**2 - Cp[2]) + Cp[3] * (wl - Cp[4]) / ((wl - Cp[4])**2 + Cp[5]))
    raise ValueError(f"unknown refractiveindex.info formula {formula_id}")


def get_epsilon_from_rii(filepath, samples=2000):
    """Build an epsilon dataset from a material file of refractiveindex.info (the .yml of a database page, with
    DATA entries 'tabulated nk', 'tabulated n', 'tabulated k' or 'formula 1'..'formula 9'; wavelengths in um).
    n and k are interpolated linearly in wavelength (as the refractiveindex package does) onto the tabulated
    wavelengths plus `samples` log-spaced points, and eps = (n + i k)^2 (Im eps > 0 = loss). Only the range where
    both n and k are given is kept (k = 0 if the file has no k); it is stored as 'valid_range' [eV] for the range
    check of prepare_epsilon."""
    with open(filepath, encoding='utf-8') as f:
        data = yaml.safe_load(f)
    parts = {}           # 'n' / 'k' -> (function of wl, (wl_min, wl_max), tabulated wavelengths)
    for entry in data['DATA']:
        kind, _, sub = entry['type'].partition(' ')
        if kind == 'tabulated':
            table = np.array([[float(x) for x in row.split()] for row in entry['data'].strip().splitlines()
                              if row.strip()])
            table = table[np.argsort(table[:, 0])]
            wl = table[:, 0]
            for j, q in enumerate(sub, start=1):            # 'nk' -> n in column 1, k in column 2
                parts[q] = (interp1d(wl, table[:, j]), (wl[0], wl[-1]), wl)
        elif kind == 'formula':
            C = [float(x) for x in entry['coefficients'].split()]
            rng = entry.get('wavelength_range', entry.get('range'))
            lo, hi = (float(x) for x in rng.split())
            parts['n'] = (lambda w, fid=int(sub), C=C: _rii_n(fid, C, w), (lo, hi), np.array([lo, hi]))
        else:
            raise ValueError(f"{filepath}: unsupported DATA type {entry['type']!r}")
    if 'n' not in parts:
        raise ValueError(f"{filepath}: no refractive index n in DATA")
    lo = max(p[1][0] for p in parts.values())
    hi = min(p[1][1] for p in parts.values())
    if lo >= hi:
        raise ValueError(f"{filepath}: the n and k data have no common wavelength range")
    wl = np.unique(np.concatenate([p[2] for p in parts.values()] + [np.geomspace(lo, hi, samples)]))
    wl = wl[(wl >= lo) & (wl <= hi)]
    n = parts['n'][0](wl)
    k = parts['k'][0](wl) if 'k' in parts else 0.0
    eps = vector((n + 1j * k) ** 2)
    energy = 2 * np.pi * 1e6 / (EV_TO_K0 * wl)          # eV (wl in um)
    order = np.argsort(energy)
    return {'energy': vector(energy[order]), 'epsx': eps[order], 'epsz': eps[order], 'type': 1,
            'valid_range': (float(energy.min()), float(energy.max())), 'source': str(filepath)}


def get_epsilon_from_number(layer):
    """Build an epsilon dataset for a layer with a directly specified (possibly complex) dielectric constant."""
    if not isinstance(layer, dict):
        eps = complex(layer)
        epsx, epsz = eps, eps
    elif eps := layer.get('eps'):
        epsx, epsz = eps, eps
    else:
        epsx, epsz = layer['epsx'], layer['epsz']
    result = {'energy': vector([0]),
              'epsx': vector(complex_cast(epsx)),
              'epsz': vector(complex_cast(epsz)),
              'type': 2
              }
    return result


def load_predefined(data):
    """Load predefined materials declared in the YAML predefined section."""
    defaults = {}
    reserved_keys = ['prepath', 'prepath_csv', 'prepath_qe', 'csv_prefix']
    material_names = [x for x in data.keys() if x not in reserved_keys]
    csv_prefix_path = add_bar(get_alias(data, 'csv_prefix', 'prepath_csv', 'prepath', default='.'))
    # Not bar-terminated: get_epsilon_from_dat/epsilon_parser join it with '/' themselves.
    qe_prefix_path = get_alias(data, 'prepath_qe', 'prepath', default='.')

    for material in material_names:
        val = data[material]
        res = None
        if isinstance(val, str):
            if val == 'qe':  # Shorthand: load .dat files named after the material from the qe folder
                res = get_epsilon_from_dat({'folder': qe_prefix_path, 'name': material})
            elif val in ('csv', 'def'):  # Load from a csv file named after the material
                filepath = csv_prefix_path + material + '.csv'
                res = get_epsilon_from_csv(filepath)
            elif val.lower().endswith(('.yml', '.yaml')):  # material file of refractiveindex.info
                res = get_epsilon_from_rii(csv_prefix_path + val)
            else:  # Load from a csv file with the given filename
                filepath = csv_prefix_path + val
                res = get_epsilon_from_csv(filepath)

        elif isinstance(val, dict):
            keys = set(val.keys())
            if {'shelf'} & keys:  # From the refractiveindex.info database
                res = {'type': 1, 'shelf': val['shelf'], 'book': val['book'], 'page': val['page'],
                       'energy': [], 'epsx': [], 'epsz': []}

            elif 'snapshots' in keys:  # MD-snapshot materials: not in this version
                raise ValueError(f"material {material!r}: 'snapshots:' materials (epsilon.x on MD snapshots) are "
                                 "not supported in this version of EMERALD")

            elif {'cartella', 'cartelle', 'folder', 'folders'} & keys:  # From .dat Quantum Espresso outputs
                res = get_epsilon_from_dat(val)

            elif 'prefix' in keys:  # QE output with only a filename prefix given: fall back to the qe folder
                res = get_epsilon_from_dat({**val, 'folder': qe_prefix_path})

            elif {'eps', 'epsz'} & keys:  # From user-defined epsilon values
                res = get_epsilon_from_number(val)

        elif isinstance(val, (int, float, complex)):  # Directly specified dielectric constant, e.g. `air: 1`
            res = get_epsilon_from_number(val)

        if res is not None:
            defaults[material] = res

    return defaults


def get_epsilon_from_db(data):
    """Build the refractiveindex.info material handle for a database-sourced material.

    This only resolves *which* material to use (shelf/book/page); evaluating it at
    specific energies and validating the requested energy range is the caller's
    responsibility (see `prepare_epsilon2`), not this function's.
    """
    return RefractiveIndexMaterial(shelf=data['shelf'], book=data['book'], page=data['page'])


def _interp_complex(energy_source, values_source, energy_target):
    """Interpolate (with linear extrapolation past the edges) a complex-valued
    epsilon vector from its native energy grid onto a new one. Mirrors the behavior of
    MATLAB's `interp1(..., 'linear', 'extrap')` used on the MATLAB side of the pipeline."""
    energy_source = np.asarray(np.real(energy_source), dtype=float).flatten()
    values_source = np.asarray(values_source, dtype=complex).flatten()
    order = np.argsort(energy_source)
    energy_source = energy_source[order]
    values_source = values_source[order]
    energy_target = np.asarray(energy_target, dtype=float).flatten()
    f_real = interp1d(energy_source, values_source.real, kind='linear', fill_value='extrapolate')
    f_imag = interp1d(energy_source, values_source.imag, kind='linear', fill_value='extrapolate')
    return f_real(energy_target) + 1j * f_imag(energy_target)


def prepare_epsilon(materials, energy):
    """Resolve a materials dict (as produced by `load_structure_layers`) into one where every
    material's epsx/epsz are evaluated on the same `energy` grid, ready to be handed to the
    MATLAB engine.

    This merges two jobs that used to be separate:
    - fetching database-sourced materials (refractiveindex.info, identified by 'shelf'/'book'/'page')
      at the requested energies, including the valid-range check (previously done inside
      `get_epsilon_from_db`);
    - interpolating already-tabulated materials (from csv/.dat files) from their own native
      energy grid onto the requested one.

    Non-dispersive (constant, type 2) materials are simply broadcast across the grid.
    Every entry in the returned dict has 'energy' equal to the input energy array,
    and 'epsx'/'epsz' arrays of that same length, so all materials line up index-for-index.
    """
    energy_target = np.asarray(energy, dtype=float).flatten()
    n_energy = len(energy_target)
    result = {}

    for name, mat in materials.items():
        mat_type = mat.get('type', 1)

        if 'shelf' in mat:
            # Database-sourced material: fetch epsilon directly at the requested energies,
            # after checking that they fall within the material's valid range.
            m = get_epsilon_from_db(mat)
            lo, hi = m.get_wl_range(unit='eV')
            lo, hi = min(lo, hi), max(lo, hi)
            if np.min(energy_target) < lo or np.max(energy_target) > hi:
                raise ValueError(
                    f"Material '{name}' ({mat['shelf']}/{mat['book']}/{mat['page']}): requested "
                    f"energy range [{np.min(energy_target)}, {np.max(energy_target)}] eV is outside "
                    f"the material's valid range [{lo}, {hi}] eV."
                )
            eps = np.asarray(m.get_epsilon(energy_target, unit='eV'), dtype=complex)
            epsx, epsz = eps, eps

        elif mat_type == 1 and len(np.atleast_1d(mat['energy'])) > 1:
            # Tabulated dispersive material (csv/.dat-sourced): interpolate onto the target grid.
            # A refractiveindex.info file has a valid range, checked as for the database.
            if 'valid_range' in mat:
                lo, hi = mat['valid_range']
                if np.min(energy_target) < lo * (1 - 1e-9) or np.max(energy_target) > hi * (1 + 1e-9):
                    raise ValueError(
                        f"Material '{name}' ({mat['source']}): requested energy range "
                        f"[{np.min(energy_target)}, {np.max(energy_target)}] eV is outside the material's valid "
                        f"range [{lo}, {hi}] eV."
                    )
            epsx = _interp_complex(mat['energy'], mat['epsx'], energy_target)
            epsz = _interp_complex(mat['energy'], mat['epsz'], energy_target)

        else:
            # Non-dispersive (constant) material: broadcast the single value across the grid.
            epsx0 = complex(np.asarray(mat['epsx']).flatten()[0])
            epsz0 = complex(np.asarray(mat['epsz']).flatten()[0])
            epsx = np.full(n_energy, epsx0, dtype=complex)
            epsz = np.full(n_energy, epsz0, dtype=complex)

        if mat.get('real_only'):
            # lossless model (Multilayer.delete_im): imaginary part discarded
            epsx, epsz = np.real(epsx).astype(complex), np.real(epsz).astype(complex)

        result[name] = {
            'energy': energy_target,
            'epsx': epsx,
            'epsz': epsz,
            'type': mat_type,
        }

    return result


def resolve_grating_component(key, eps_val, fallback_key, predefined, predefined_list, materials, predefined_inserted):
    """Resolve one grating epsA/epsB value into a material key, accepting either a directly
    specified dielectric constant (number) or the name of a predefined material."""
    if isinstance(eps_val, str) and eps_val in predefined_list:
        if eps_val not in predefined_inserted:
            materials[eps_val] = predefined[eps_val]
            predefined_inserted[eps_val] = eps_val
        return eps_val
    elif isinstance(eps_val, (int, float, complex)):
        materials[fallback_key] = get_epsilon_from_number({'eps': eps_val})
        return fallback_key
    else:
        raise Exception(
            f"Layer {key}: epsA/epsB value {eps_val!r} must be a number or a predefined material name"
        )


def load_structure_layers(data, structure=None, predefined_inserted=None, materials=None, nested=False):
    """Recursively resolve one structure's layer stack from the parsed YAML data, handling includes and predefined."""
    if structure is None:
        structure = ''
    if predefined_inserted is None:
        predefined_inserted = {}
    if materials is None:
        materials = {}
    predefined = load_predefined(get_alias(data, 'predefined', 'predefiniti', default={}))
    predefined_list = list(predefined.keys())
    layers_dict = data[structure] if structure else data
    layers = []
    top_layers, bottom_layers = [], []
    interior_layers = []
    thickness_list = []
    mul = 0
    for key, layer in layers_dict.items():
        if str(key) in ('include_ep', 'append', 'prepend'):
            # if nested:
            #     raise Exception('Includes cannot be nested more than one level deep')
            included = load_structure_layers(data, layer, predefined_inserted, materials, nested=True)
            predefined_inserted = included['predefined_inserted']
            materials = included['materials']
            included_layers = included.get('interior_layers', [])
            if key == 'include_ep' or key == 'prepend':
                top_layers = included_layers
            elif key == 'append':
                bottom_layers = included_layers
            else:
                interior_layers.extend(included_layers)
            mul += 1

        if isinstance(key, int):
            if isinstance(layer, str):
                # Shorthand one-line form, e.g. "1: air 50" -> material name + thickness.
                # Only usable with a predefined ('predefined') material.
                parts = layer.split()
                if len(parts) != 2:
                    raise Exception(
                        f"Layer {key}: shorthand definition must be 'material thickness' "
                        f"(e.g. 'air 50'), got: {layer!r}"
                    )
                material_name, thickness_str = parts
                if material_name not in predefined_list:
                    raise Exception(
                        f"Layer {key}: '{material_name}' is not a predefined material "
                        f"(the shorthand form only works with materials listed in 'predefined')"
                    )
                try:
                    thickness_val = float(thickness_str)
                except ValueError:
                    raise Exception(f"Layer {key}: invalid thickness value {thickness_str!r} in shorthand definition")
                layer = {'eps': material_name, 'd': thickness_val}

            layer['id'] = key
            layers.append(layer)
            thickness = get_alias(layer, 'd', 'thickness', 'spessore', default=0)
            thickness_list.append(thickness)
            predefined_used = {}
            layer_epsilon_data = None
            keys = layer.keys()
            fg = layer.get('fg', 1)
            if fg < 1:
                # Grating layer: epsA/epsB can each be either a directly specified
                # dielectric constant (number) or the name of a predefined material.
                eps_a_key = resolve_grating_component(
                    key, layer['epsA'], f'a{key}', predefined, predefined_list, materials, predefined_inserted
                )
                eps_b_key = resolve_grating_component(
                    key, layer['epsB'], f'b{key}', predefined, predefined_list, materials, predefined_inserted
                )
                interior_layers.append({
                    'epsA': eps_a_key,
                    'epsB': eps_b_key,
                    'thickness': thickness,
                    'type': 1,
                    'fg': fg,
                })
            else:
                if {'folder', 'folders'} & set(keys):
                    # Read data produced by Quantum Espresso
                    layer_epsilon_data = get_epsilon_from_dat(layer)

                if {'eps', 'epsz'} & set(keys):
                    eps_name = layer.get('eps', '0')
                    if eps_name in predefined_list:
                        # Load an already-resolved default material
                        predefined_used = {'eps': eps_name}
                        layer_epsilon_data = predefined.get(eps_name)
                    elif eps_name == 'def':
                        # Read data from a csv file
                        csv_prefix_path = add_bar(get_alias(layer, 'prefix_path', 'prepath', default='.'))
                        filepath = csv_prefix_path + layer.get('prefix', get_alias(layer, 'name', 'nome')) + '.csv'
                        layer_epsilon_data = get_epsilon_from_csv(filepath)
                    else:
                        # Directly specified dielectric constant
                        layer_epsilon_data = get_epsilon_from_number(layer)

            if layer_epsilon_data is not None and fg == 1:
                update_layers(materials, layer_epsilon_data, layer, interior_layers, predefined, predefined_inserted,
                              predefined_used)
            mul += 1

    result = {'materials': materials, 'predefined_inserted': predefined_inserted,
              'interior_layers': interior_layers, 'top_layers': top_layers, 'bottom_layers': bottom_layers}
    return result


def update_layers(materials, epsilon_data, layer_dict,
                  layers, predefined,
                  predefined_inserted, predefined_used):
    """Append one resolved layer entry to layers, registering its materials in materials variable."""

    if not isinstance(predefined_inserted, dict):
        predefined_inserted = {}

    if not isinstance(predefined_used, dict):
        predefined_used = {}

    # Identifying key for this layer
    layer_key = get_alias(layer_dict, 'name', 'nome', default=layer_dict['id'])
    if isinstance(layer_key, int):
        layer_key = 'm' + str(layer_key)

    if predefined_used:
        # Layer sourced from a predefined material (or a grating with epsA/epsB): register
        # whichever of those materials haven't been added to `materials` yet.
        for _, val in predefined_used.items():
            if val not in predefined_inserted:
                materials[val] = predefined[val]

                predefined_inserted[val] = val

        if 'epsA' in predefined_used:
            eps_a = layer_dict['epsA']
            eps_b = layer_dict['epsB']
        else:
            eps_b = ''  # single-material layer: no second (grating) material
            eps_a = layer_dict['eps']

        output_dict = {
            'epsA': eps_a,
            'epsB': eps_b,
            'thickness': get_alias(layer_dict, 'd', 'thickness', 'spessore', default=0),
            'type': 1,
            'fg': layer_dict.get('fg', 1)
        }

    else:
        # Layer with its own directly-computed epsilon dataset (number/csv/.dat): register
        # it as a new material under its own key.
        materials[layer_key] = {
            'energy': epsilon_data['energy'],
            'epsx': epsilon_data['epsx'],
            'epsz': epsilon_data['epsz'],
            'type': epsilon_data['type']
        }

        output_dict = {
            'epsA': layer_key,
            'epsB': '',  # single-material layer: no second (grating) material
            'thickness': get_alias(layer_dict, 'd', 'thickness', 'spessore', default=0),
            'type': epsilon_data['type'],
            'fg': 1
        }

    layers.append(output_dict)
    return materials
