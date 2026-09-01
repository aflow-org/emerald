# Copyright (C) 2026 AFLOW-EMERALD group
# This file is distributed under the terms of the
# GNU General Public License v3.0 or later. See the file `LICENSE`
# in the root directory of this repository or,
# http://github.com/aflow-org/emerald/LICENCE.
#
# Written by Stefano Campanaro <stefano@campanaro.net>, 2026
# functions.py -- auxiliary functions used by multilayer.py: YAML/CSV/Quantum ESPRESSO
# parsing, material and layer resolution, epsilon lookup, and field/spectrum plotting.

import numpy as np
import pandas as pd
import matlab.engine
import yaml
import os
import re
import json
from pathlib import Path
import subprocess
import scipy.constants as cn
from scipy.io import savemat
from scipy.optimize import curve_fit
from scipy.signal import argrelextrema
from scipy.interpolate import interp1d
from refractiveindex import RefractiveIndexMaterial
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.ticker import FormatStrFormatter
from matplotlib.ticker import FuncFormatter
import mplcursors  # Import cursor library
import urllib.request
import psycopg2

# ---------- LOAD CONFIGURATION FILE ---------
base_dir = Path(__file__).parent
config_file = base_dir / "config.yml"
config_file = config_file if config_file.exists() else base_dir / "config.default.yml"
with open(config_file) as f:
    config = yaml.safe_load(f)
# ---------- DATABASE CONFIGURATION ----------
# Database connection parameters
USE_DATABASE = config['use_database']
if USE_DATABASE:
    conn = psycopg2.connect(
        host=config['database']['host'],
        dbname=config['database']['name'],
        user=config['database']['user'],
        password=config['database']['password']
)
# ---------  END CONFIGURATION    ------------
# ---------   MATLAB ENGINE       ------------
eng = matlab.engine.start_matlab()
# Adjust the absolute path of matlab functions as needed
eng.addpath(str(base_dir / "matlab_engine/"))

# ---------   CONSTANTS       ------------
conversion_factor = cn.e / (cn.hbar * cn.c)
nm = 1e-9
deg = np.pi / 180

colors = [
    "#1f77b4",  # blue
    "#d62728",  # red
    "#2ca02c",  # green
    "#9467bd",  # purple
    "#ff7f0e",  # orange
    "#17becf"  # cyan
]
plt.rcParams['axes.prop_cycle'] = plt.cycler(color=colors)


# ---------  AUXILIARY FUNCTIONS    ----------
def vector(x):
    """Cast x to a complex numpy array."""
    return np.array(x).astype(complex)


def en2wl(x, mode=1):
    a = cn.h * cn.c / x
    ris = a * 1e9 / cn.e
    return ris

def get_alias(d, *keys, default=None):
    """Fetch the first present key from a dict.
    Lets configuration/YAML dictionaries be read with either the new English keywords
    or the original Italian keywords (e.g. get_alias(layer, 'thickness', 'spessore')), so old
    YAML description files keep working unchanged.
    """
    for key in keys:
        if key in d:
            return d[key]
    return default


def to_matlab_polarization(polarization):
    if isinstance(polarization, (list, tuple, np.ndarray)):
        values = [complex(v) for v in polarization]
        is_complex = any(v.imag != 0 for v in values)
        if is_complex:
            return matlab.double(values, is_complex=True)
        return matlab.double([v.real for v in values])
    return polarization


def generate_points(vertices, points_per_segment):
    """
    Generate equally spaced points along consecutive line segments.

    Parameters
    ----------
    vertices : array-like of shape (N, D)
        Sequence of vertices defining the polyline.

    points_per_segment : int
        Number of equally spaced points to generate along each segment.

    Returns
    -------
    ndarray
        Array containing the generated points along the entire polyline.
    """

    vertices = np.asarray(vertices)

    n_segments = len(vertices) - 1
    points = []

    for k in range(n_segments):

        start = vertices[k]
        end = vertices[k + 1]

        t = np.linspace(0, 1, points_per_segment)

        # Linear interpolation between consecutive vertices
        segment = start + np.outer(t, (end - start))

        # Avoid duplicating shared vertices between adjacent segments
        if k < n_segments - 1:
            segment = segment[:-1]

        points.append(segment)

    return np.vstack(points)

def debug_query(query, params):
    """Return the query text with %s placeholders substituted in, for logging/debugging only."""
    for p in params:
        query = query.replace("%s", sql_repr(p), 1)
    return query


def insert_row(data):
    """Insert a row into the 'jobs' table and return the new row's id."""
    columns = ", ".join(data.keys())
    values = [str(val) for val in data.values()]
    placeholders = ", ".join(["%s"] * len(values))
    query = f" INSERT INTO jobs ({columns}) VALUES ({placeholders}) RETURNING id "
    with conn.cursor() as cur:
        debug_sql = debug_query(query, data.values())  # kept only for debugging/logging purposes
        cur.execute(query, tuple(data.values()))
        row_id = cur.fetchone()[0]

    conn.commit()
    return row_id


def epsilon_dbmat(energy, shelf, book, page):
    """Fetch epsilon from the refractiveindex.info database (result currently discarded - legacy helper)."""
    m = RefractiveIndexMaterial(shelf=shelf, book=book, page=page)
    m.get_epsilon(energy, unit='eV')


def my_formatter(x, pos=1):
    """Format tick values as '0' or a fixed one-decimal string, for matplotlib axis formatters."""
    if x == 0:
        return str(0)
    else:
        return str(f"{x:.1f}")


formatter = FuncFormatter(my_formatter)


def ensure_list(value):
    """Wrap value in a list if it is not already one."""
    if not isinstance(value, list):
        return [value]
    else:
        return value


def ensure_array(x):
    """Convert x to a numpy array unless it already is one."""
    res = x if isinstance(x, np.ndarray) else np.array(ensure_list(x))
    return res


def add_space_9digit(text):
    """Insert a space after the 9th decimal digit of numbers embedded in text (fixes glued-together columns)."""
    pattern = r'(\d+\.\d{9})(\d)'

    def replace(match):
        return match.group(1) + ' ' + match.group(2)

    result = re.sub(pattern, replace, text)
    return result


def remote_job_id(host):
    """Read/increment a remote counter file (id.txt) over SSH and return the next job id."""
    result = subprocess.run(
        ["ssh", host, "cat id.txt"],
        capture_output=True, timeout=9,
        text=True
    )

    content = result.stdout.strip()
    if content == "":
        content = 0

    new_id = int(content) + 1
    subprocess.run(
        ["ssh", host, f"echo {new_id} > id.txt"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )
    return new_id


def complex_cast(inp):
    """Cast a string or number to a Python complex, accepting 'i' as the imaginary unit suffix."""
    if isinstance(inp, str):
        inp = inp.replace('i', 'j')
    return complex(inp)


def numeric_dataframe(data, columns):
    """Build a DataFrame from raw string rows, coercing each column to numeric values."""
    df = pd.DataFrame(data, columns=columns)
    for col in columns:
        df[col] = pd.to_numeric(df[col].str.replace('[^0-9.]', ''), errors='coerce')
    return df


def planewave(x, k, a, phi0):
    """Sinusoidal plane-wave model a*sin(k*x + phi0), used to fit the Bloch wavevector."""
    phase = k * x + phi0
    return a * np.sin(k * x + phi0)


def determine_type(parallel, perpendicular, reverse=False):
    """Classify each energy point (isotropic / type-I / type-II) from the sign of eps_parallel * eps_perpendicular."""
    result = []
    n = len(parallel)
    for i in range(n):
        val_par = parallel[i]
        val_perp = perpendicular[i]
        if val_par * val_perp < 0:
            category = 2 if val_par > 0 else 1
        else:
            category = 0
        result.append(category)
    if reverse:
        result.reverse()
    return result


def read_yaml(filepath):
    """Load a structure-description YAML file and split it into structures / raw data / defaults."""
    with open(filepath, 'r') as file:
        content = yaml.load(file, yaml.FullLoader)
    structures = [x for x in content if str(x).startswith(('struttura', 'structure'))]
    result = {'structures': structures, 'data': content,
              'defaults': get_alias(content, 'defaults', 'predefiniti', default={})}
    return result


def add_bar(path):
    """Ensure a path string ends with a trailing slash."""
    if path[-1] != '/':
        path += '/'
    return path


def run_length_encode(values):
    """Compress a sequence into [count, value, start_index] runs of consecutive equal values."""
    previous = values[0]
    count = 0
    runs = []
    for val in values:
        if val == previous:
            count += 1
        else:
            runs.append([count, previous])
            count = 1
        previous = val
    runs.append([count, previous])
    cumulative_sum = 0
    result = []
    for item in runs:
        result.append(item + [cumulative_sum])
        cumulative_sum += item[0]
    return result


# ---------  MAIN FUNCTIONS    ----------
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


def find_peaks(x, y, mode):
    """Return the local extrema of y(x) as a DataFrame with index, x and y (mode: 0=minima, 1=maxima)."""
    x = x.flatten()
    y = y.flatten()
    comparators = [np.less, np.greater]
    indices = argrelextrema(y, comparators[mode])[0]
    result = {'n': indices, 'x': np.array(x[indices].flatten()), 'val': np.array(y[indices].flatten())}
    return pd.DataFrame(result)


def find_maxima(x, y):
    """Return the local maxima of y(x)."""
    return find_peaks(x, y, 1)

def find_minima(x, y):
    """Return the local maxima of y(x)."""
    return find_peaks(x, y, 0)

def get_epsilon_value(data, axis, material, energy):
    """Look up the (possibly energy-dependent) epsilon value for one material along one axis."""
    types = np.real(data['type']).flatten()
    field_name = f'eps{axis}'
    if types[material] == 1:
        index = np.argmin(abs(data['energy'][:, material] - energy))
        result = data[field_name][:, material][index]
    else:
        result = data[field_name][:, material][0]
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
            else:  # Load from a csv file with the given filename
                filepath = csv_prefix_path + val
                res = get_epsilon_from_csv(filepath)

        elif isinstance(val, dict):
            keys = set(val.keys())
            if {'shelf'} & keys:  # From the refractiveindex.info database
                res = {'type': 1, 'shelf': val['shelf'], 'book': val['book'], 'page': val['page'],
                       'energy': [], 'epsx': [], 'epsz': []}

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
            epsx = _interp_complex(mat['energy'], mat['epsx'], energy_target)
            epsz = _interp_complex(mat['energy'], mat['epsz'], energy_target)

        else:
            # Non-dispersive (constant) material: broadcast the single value across the grid.
            epsx0 = complex(np.asarray(mat['epsx']).flatten()[0])
            epsz0 = complex(np.asarray(mat['epsz']).flatten()[0])
            epsx = np.full(n_energy, epsx0, dtype=complex)
            epsz = np.full(n_energy, epsz0, dtype=complex)

        result[name] = {
            'energy': energy_target,
            'epsx': epsx,
            'epsz': epsz,
            'type': mat_type,
        }

    return result


def plot_field(fields, key, absolute=True, xp=50, filename=None, params=None):
    """Plot a field profile (Hy/Ex/Ez) along z, with the layer stack shown as shaded bands."""

    if params is None:
        params = {}

    # Plot parameters
    fig_size = params.get('size', (8, 6))
    font_size = params.get('fontsize', 20)
    line_width = params.get('linewidth', 2)
    fig, ax = plt.subplots(figsize=fig_size)
    ax.set_position([0.2, 0.2, 0.5, 0.5])
    key_label = f"${key[0]}_{key[1]}$" if (len(key) == 2) else key

    if absolute:
        val = np.abs(fields[key][xp, :]).flatten()
        bar = '|'
    else:
        bar = ''
        val = np.real(fields[key][xp, :]).flatten()

    unit = ' (V/m)' if key[0] == 'E' else ' (A/m)'
    label = bar + key_label + bar + unit

    layers = fields['layers']['thicknesses'] * 1e6
    layer_types = fields['layers']['types']
    z = fields['z'].flatten() * 1e6
    # Main plot
    ax.plot(
        z,
        val,
        lw=line_width,
        c='b'
    )

    # Axis labels
    ax.set_xlabel(r'$z$ (µm)', fontsize=font_size)
    ax.set_ylabel(label, fontsize=font_size)
    ax.set_xlim(left=0, right=z[-1])
    if absolute:
        ax.set_ylim(bottom=0)

    # Tick size
    ax.tick_params(axis='both', labelsize=font_size)

    # Reduce x-axis tick overlap
    ax.xaxis.set_major_locator(ticker.MaxNLocator(5))
    ax.yaxis.set_major_locator(ticker.MaxNLocator(5))

    # Scientific notation style x10^n
    sci_formatter = ticker.ScalarFormatter(useMathText=True)
    sci_formatter.set_powerlimits((0, 0))

    ax.yaxis.set_major_formatter(sci_formatter)
    ax.xaxis.set_major_formatter(FormatStrFormatter('%g'))
    # Size of the x10^n label
    ax.yaxis.get_offset_text().set_size(font_size)

    # Margins
    plt.subplots_adjust(bottom=0.154, left=0.16)

    # Interface coordinates
    z_coordinates = np.insert(np.cumsum(layers), 0, 0)

    colors_by_type = {
        0: '#DCEEF7',  # extL boundary (superstrate/substrate, usually air): pale blue
        1: '#9CCEE5',  # plain dielectric layer, positive real permittivity: sky blue
        2: '#E3B23C',  # plain metal layer, negative real permittivity: gold
        3: '#8FC490',  # grating layer (fg != 1), regardless of its epsilon sign: green
    }

    # Vertical lines at interfaces
    for zc in z_coordinates[1:]:
        ax.axvline(
            x=zc,
            color='black',
            linestyle='--',
            linewidth=0.5
        )

    # Highlight layers
    # print(layer_types)

    for i, layer_type in enumerate(layer_types):

        color = colors_by_type.get(layer_type, 'gray')
        if i == 0 or i == len(layer_types) - 1:
            color = colors_by_type[0]
        ax.axvspan(
            z_coordinates[i],
            z_coordinates[i + 1],
            facecolor=color,
            alpha=0.8
        )

    if filename is not None:
        plt.savefig(filename, dpi=300)

    if not params.get('not_close_plot'):
        plt.show()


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
    n = 0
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
                # Only usable with a predefined ('predefined'/'predefiniti') material.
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
                        f"(the shorthand form only works with materials listed in 'predefined'/'predefiniti')"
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

# ==========================
# def resolve_predefined(key, predefined_data, prepath=None):
#     data = predefined_data[key]
#     prepath_qe = get_alias(predefined_data, 'prepath_qe', 'prepath', default='.')
#     prepath_csv = get_alias(predefined_data, 'prepath_csv', 'prepath', default='.')
#
#     if isinstance(data, str):
#         if data == 'csv':
#             return get_epsilon_from_csv(f"{prepath_csv}/{key}.csv")
#         elif 'csv' in data:
#             return get_epsilon_from_csv(f"{prepath_csv}/{data}")
#         else:
#             try:
#                 eps = complex(data)
#                 return get_epsilon_from_number(eps)
#             except:
#                 raise ValueError(f"Cannot convert {data} to complex number")
#
#     if isinstance(data, dict):
#         prepath_csv2 = data.get('prepath', prepath_csv)
#         prepath_qe2 = data.get('prepath', prepath_qe)
#         if 'file' in data:
#             return get_epsilon_from_csv(f"{prepath_csv2}/{data['file']}")
#         elif 'eps' in data:
#             return get_epsilon_from_number(data['eps'])
#         elif 'prefix' in data:
#             return get_epsilon_from_dat(data)
#         elif 'book' in data:
#             # Database-sourced material: store the metadata only; evaluating it at
#             # specific energies is deferred to prepare_epsilon2.
#             return {'type': 1, 'shelf': data['shelf'], 'book': data['book'], 'page': data['page'],
#                     'energy': [], 'epsx': [], 'epsz': []}
#         else:
#             raise TypeError(f"Invalid predefined material data: {data!r}")
#
#     eps = data["eps"]
#
#     if isinstance(eps, (int, float, complex)):
#         return get_epsilon_from_number(eps)
#
#     if eps == "qe" or {"prefix", "folder", "folders"} & data.keys():
#         return get_epsilon_from_dat(data)
#
#     if "book" in data.keys():
#         return {'type': 1, 'shelf': data['shelf'], 'book': data['book'], 'page': data['page'],
#                 'energy': [], 'epsx': [], 'epsz': []}
#
#     raise ValueError(f"Invalid predefined material data: {data!r}")
#
#
# def resolve_eps(key, eps_val, material_key, predefined, materials):
#     """Resolve a number or predefined-material name into a material key, registering it in `materials`."""
#     if isinstance(eps_val, (int, float, complex)):
#         materials[material_key] = get_epsilon_from_number({'eps': eps_val})
#         return material_key
#     elif isinstance(eps_val, str) and eps_val in predefined:
#         if eps_val not in materials:
#             materials[eps_val] = resolve_predefined(predefined[eps_val])
#         return eps_val
#     else:
#         raise Exception(f"Layer {key}: eps value {eps_val!r} must be a number or a predefined material name")
#
#
# def resolve_layer(key, layer, data, materials=None):
#     if materials is None:
#         materials = {}
#
#     predefined = get_alias(data, 'predefined', 'predefiniti', default={})
#
#     if isinstance(layer, str):
#         # Shorthand one-line form, e.g. "1: air 50" -> material name + thickness
#         # Only usable with a predefined material
#         parts = layer.split()
#         if len(parts) != 2:
#             raise Exception(
#                 f"Layer {key}: shorthand definition must be 'material thickness' "
#                 f"(e.g. 'air 50'), got: {layer!r}"
#             )
#         material_name, thickness_str = parts
#         if material_name not in predefined:
#             raise Exception(
#                 f"Layer {key}: '{material_name}' is not a predefined material "
#                 f"(the shorthand form only works with materials listed in 'predefined'/'predefiniti')"
#             )
#         try:
#             thickness_val = float(thickness_str)
#         except ValueError:
#             raise Exception(f"Layer {key}: invalid thickness value {thickness_str!r} in shorthand definition")
#         layer = {'eps': material_name, 'd': thickness_val}
#
#     layerD = {'id': key, 'epsB': '', 'fg': 1}
#     epsA = layer.get('eps', layer.get('epsA'))
#     layerD['epsA'] = resolve_eps(key, epsA, 'a' + str(key), predefined, materials)
#
#     epsB = layer.get('epsB')
#     if epsB is not None:
#         layerD['epsB'] = resolve_eps(key, epsB, 'b' + str(key), predefined, materials)
#         layerD['fg'] = layer.get('fg', 1)
#
#     layerD['d'] = get_alias(layer, 'd', 'thickness', 'spessore', default=0)
#
#     return layerD, materials

# ==========================

def load_layers(data, structure, defaults_inserted=None, materials=None):
    if defaults_inserted is None:
        defaults_inserted = {}
    if materials is None:
        materials = {}
    result = load_structure_layers(data, structure, defaults_inserted, materials)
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


def get_bloch_k(fields, nxc, extlayer, full_output=False, plot=False):
    """Fit a plane wave to the Hy field maxima to extract the Bloch wavevector k."""
    z = fields['z'].flatten()
    z1, z2 = extlayer, z[-1] - extlayer
    thickness = z2 - z1
    k0 = 2 * np.pi / thickness
    i1 = np.abs(z - z1).argmin()
    i2 = np.abs(z - z2).argmin()
    a0 = max(fields['Hy'][nxc, i1:i2])
    initial_params = [k0, np.real(a0), 0]
    maxima = find_maxima(z[i1:i2], fields['Hy'][nxc, i1:i2])
    optimized_params, cov = curve_fit(planewave, maxima['x'], np.real(maxima['val']), p0=initial_params)
    result = optimized_params if full_output else optimized_params[0]
    if plot:
        steps = 200
        step = (max(maxima['x']) - min(maxima['x'])) / steps
        nx = np.arange(min(maxima['x']), max(maxima['x']), step)
        ny = planewave(nx, *optimized_params)
        plt.plot(maxima['x'], maxima['val'])
        plt.plot(nx, ny)
        plt.grid()
        plt.show()

    return result
