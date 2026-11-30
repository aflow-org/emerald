# EMERALD code map (for developers)

Complete map of the EMERALD code base: what every module, class, method and function
does, its inputs/outputs, what it calls and who calls it, and whether it is part of a
**current workflow** or kept only for **legacy** reasons.

Generated 2026-10-19 from branch `atlas6` (commit `0b1c68d` + uncommitted changes), by
static analysis (AST / call scan over `emerald/`, `examples/`, `tests/`) plus manual
reading and runtime probes. Line numbers are indicative; re-check before editing.

---

## 0. How to read this file

Status tags used everywhere below:

| tag | meaning |
|---|---|
| **ACTIVE** | used by a current workflow (example scripts, notebooks) |
| **INTERNAL** | private helper of ACTIVE code (not called by users directly) |
| **OPTIONAL** | live code path, but only reached with a specific input option (e.g. QE `.dat` materials, refractiveindex.info, database) |
| **LEGACY** | kept, not called anywhere in current code/examples; safe to ignore, do not build on it |
| **BROKEN** | would fail if called with the current data model (verified or evident from code) |
| **DEBUG** | developer scratch / debugging helper |

Rules of thumb:
- Do **not** edit `*.bak`, `*.before-*`, `emerald/bak/`, `emerald/matlab_engine/*.p`: they are snapshots.
- The MATLAB engine (`emerald/matlab_engine/*.m`) is the numerical core; Python is the front-end.
- Regression data for the engine and the front-end live in `tests/` (see `tests/README.md`).
  Run them after any change to physics code.
- Band structures (section 3.7): `Multilayer.bands2D` (corrected Python solver by default, or the literal
  bands2D_main.m behaviour on either backend) and `bands1D`; ported 2026-12-02.

---

## 1. Repository layout

```
src/
  emerald/                     Python package (version 1.3.0, in pyproject.toml and __init__.__version__)
    __init__.py                exports Multilayer
    functions.py               compatibility facade (since 2026-12-02): re-exports the modules below, so
                               `from emerald.functions import *` gives the same names as before
    config.py                  config.yml / config.default.yml, optional PostgreSQL connection
    utils.py                   generic helpers (get_alias, casts, run-length encoding, extrema)
    materials.py               YAML / CSV / QE .dat / refractiveindex.info loaders, layers, prepare_epsilon
    matlab_bridge.py           lazy MATLAB engine `eng`, to_matlab_polarization
    plotting.py                plot_field, get_bloch_k, colour cycle (set at import), tick formatter
    remote.py                  remote band-job helpers (job id over ssh, database log)
    constants.py               physical constants: EV_TO_K0, HBAR_EVS, NM, DEG, ...
    emt.py                     effective_permittivity: the one EMT formula (bloch, Multilayer)
    bloch.py                   periodic-cell optics: bloch_half_trace, bloch_kz, hyperbolic_bands, mode masks
    multilayer.py              class Multilayer: the user-facing API (RTA, ellipsometry, fields, EMT, bands)
    bandplot.py                stand-alone script that plots out.mat of a remote band job
    templates/                 job.txt, script.m of the remote band job
    config.default.yml         DB settings (use_database: false); copy to config.yml to override
    matlab_engine/             MATLAB numerical engine (RCWA / S-matrix, field maps, bands)
    *.bak, *.before-*, bak/    LEGACY snapshots: ignore
  examples/                    tutorials (ipynb), TaC/SiC and Ag/SiC thermal runs, data CSVs
  tests/                       regression references (engine-level .mat + EMERALD-level YAML/CSV)
  documentation.md, README.md  user docs
```

Runtime environment (author's Mac): conda env `mp` (Python 3.13, numpy 2.4, matlabengine 25.2,
MATLAB R2025b). `pyproject.toml` lists the Python deps; `matlab.engine` must match the local MATLAB.

---

## 2. Architecture and data flow

```
 YAML (structures, predefined materials)        CSV / QE .dat / refractiveindex.info / numbers
        |                                                   |
        v                                                   v
 functions.read_yaml ──> functions.load_structure_layers ──> materials dict (native grids)
                              |  (load_predefined, get_epsilon_from_*,          + layer lists
                              |   resolve_grating_component, update_layers)       top / interior / bottom
                              v
                    multilayer.Multilayer(file, structure)
                              |
        per calculation:  functions.prepare_epsilon(materials, energy_grid)   (interpolate on the grid)
                              |
                              v   emerald/engine.py: backend 'matlab' (module-level lazy `eng`, MATLAB
                              v   started on first use) or 'python' (emerald/engine_py, RTA/SpecularAmplitudes)
   ┌─────────────────────────────────────────────────────────────────────────────────────┐
   │ RTA.m  ─┬─ lookup_epsilon, SMatrix(─ precompute_indices, fourier1D_multi, get_epsconv,│
   │         │                      layerMatrix, star2, getf), boundarySMatrix, star2,     │
   │         │                      joinMatrix4, splitMatrix4                               │
   │ SpecularAmplitudes.m  (same chain, returns complex rp0/rs0 only)                     │
   │ stackFieldsTM/TE.m ── stackFieldsCore.m (own Li-rule solver: precompute_indices,      │
   │                       get_epsconv, lookup_epsilon, star2, splitMatrix4)               │
   └─────────────────────────────────────────────────────────────────────────────────────┘
                              |
                              v
           Python post-processing / plots (multilayer.py, plotting.plot_field)
```

### 2.1 Units and conventions (critical for any port)

| quantity | unit / convention |
|---|---|
| energy | eV |
| layer thickness (`thickness`, YAML `d`) | **nm** (engine multiplies by 1e-9) |
| `Lambda` (lateral grating period) | **m** (default 1e-6) |
| `kpar`, `kx` | 1/m; energy->k0 factor e/(hbar c) = 5067730.716156395 everywhere (since 2026-12-02): Python `emerald/constants.py` `EV_TO_K0` (also `functions.conversion_factor`, thermo, nearfield, snapshots, engine_py), MATLAB hard-codes the same digits (RTA/SpecularAmplitudes/stackFields); only the LEGACY bands code keeps `5067730` |
| angles | degrees in the Python API |
| `halfnpw` | harmonics kept: -halfnpw..+halfnpw (Nh = 2*halfnpw+1) |
| time convention | materials stored with Im(eps) > 0 = loss (exp(-i w t)). `RTA.m`/`SpecularAmplitudes.m` use `conj(eps) - 1i*eps_reg` for the layers (eps_reg = 1e-3 artificial loss for regularization; not applied to the half spaces eps_in/eps_out since 2026-11-06); `stackFieldsCore.m` uses eps as stored |
| incidence side | in `RTA.m`/`SpecularAmplitudes.m` the physical incidence/ambient side is `eps_out` ("R" port) and the exit side is `eps_in` ("T" port), opposite to the names (documented in SpecularAmplitudes.m) |
| `Hy` from fields | returned as Z0*H/k0 (convention of the former fields_tm.m) |

### 2.2 Core data structures

**YAML structure file** (`read_yaml`): top-level keys are structure names plus `predefined`
(alias `predefiniti`). A structure is a dict of integer layer ids:
```yaml
predefined:
  prepath: data            # csv folder (also prepath_csv / csv_prefix / prepath_qe)
  SiC_lorentz: csv         # -> data/SiC_lorentz.csv ; 'qe' -> QE .dat ; {shelf,book,page} -> refractiveindex.info
  air: 1                   # constant (type 2)
MyStack:
  prepend: OtherStructure  # its interior layers become top_layers  (also include_ep)
  1: {eps: SiC_lorentz, d: 20}            # d = thickness [nm] (aliases thickness/spessore)
  2: {epsA: SiC_lorentz, epsB: air, fg: 0.5, d: 1000}   # grating layer (epsA/epsB: name or number)
  3: "air 50"              # shorthand 'material thickness' (predefined only)
  append: OtherStructure   # bottom_layers
```
`interior_layers` are repeated `periods` times by the engine.

**materials dict** (output of `load_structure_layers`, input of `prepare_epsilon`):
`{key: {'energy': array, 'epsx': complex array, 'epsz': complex array, 'type': 1|2, [shelf, book, page]}}`
type 1 = dispersive (tabulated), type 2 = constant.

**layer dict**: `{'epsA': key, 'epsB': key or '', 'thickness': nm, 'type': 1, 'fg': filling factor of A}`.
`fg == 1` and `epsB == ''` -> homogeneous layer.

**materials_data** (output of `prepare_epsilon`): same keys, every material resolved on the
requested energy grid (`energy`, `epsx`, `epsz` all of length Nw). This is exactly what the
MATLAB engine receives (`materials.(key).epsx(j)` = value at `energy(j)`, see `lookup_epsilon.m`).

---

## 3. Workflows

### 3.1 Far-field spectra vs energy — ACTIVE
`Multilayer(file, name).rta_energy(energy, params, theta | kx, emt)`
-> `prepare_epsilon` -> [`emt`] -> `eng.RTA` -> dict (R, T, A, rAll, rp/rs).
Used by: `examples/tutorial1.ipynb`, `tutorial2.ipynb`, `tut6.ipynb`.

### 3.2 Far-field spectra vs angle — ACTIVE
`Multilayer.rta_angles(angles, energy, params, emt)` -> `eng.RTA` with a constant energy array.
Used by: `tutorial1.ipynb`.

### 3.3 Ellipsometry — ACTIVE (recent, no example notebook yet)
`Multilayer.ellipsometry(energy, params, theta | kx)` -> `eng.SpecularAmplitudes` -> Psi, Delta,
pseudo-dielectric function (post-processing in Python). Non-grating stacks only.

### 3.4 Field maps — ACTIVE
`Multilayer.fields(energy, theta | kx, nx, nz, params)` -> `engine.stackFieldsTM` (MATLAB or engine_py)
(-> `stackFieldsCore`), symmetrized with the -kx solution by default, optional
`get_bloch_k`, `plot_field`. Used by: `tutorial1.ipynb`, `tutorial2.ipynb`.
TE maps exist in the engine (`stackFieldsTE.m`) but are not exposed in Python.

### 3.5 Near-field radiative heat transfer — not included in this version

### 3.6 EMT analysis — ACTIVE
`Multilayer.emt_epsilon` (effective epsx/epsz), `emt_type` (regime per energy), `emt_bar`
(colored regime bar on a plot), `emt` (homogenized layer, also `emt=True` in rta_energy /
rta_angles / fields). Used by: `block2_figures.ipynb`.

### 3.7 Band structures — ACTIVE (ported 2026-12-02)
- `Multilayer.bands2D(energy, kx, params)`: complex Bloch k_z(E, kx) of the periodic cell (interior_layers).
  `method='corrected'` (default): `engine_py.bands.bloch_bands` (TM or TE, N uniaxial layers, exact Fourier
  coefficients, Li rules, Bloch mode = forward, first Brillouin zone, least decaying; converges to
  `bloch.bloch_kz`), `n_jobs`. `method='literal'`: `engine.bands2D_main` (bands2D_main.m or its Python port,
  `params['backend']`), with the original behaviour and bugs (tests/README.md issue 11).
  Returns kz (Nk, Nw), kz_norm, atl (Nw, Nk, the layout of bandplot.py / tutorial2), [field], [G].
- `Multilayer.bands1D(P, Q, path, eps1, eps2, backend)`: real bands along a k-path (bands1D.m or port).
- `Multilayer.bands2Dz`: alias of bands2D(method='literal') returning (atl, field, G) (it used to call the
  missing bands2Dbis.m).
- `Multilayer.bands2D_remote` (tutorial2): `bands2D_prepare` saves the inputs (`eng.bands2D_prepare`, layers
  with epsB filled for bands2D_main), then scp + sbatch to an HPC host (default `ly2`) of
  `emerald/templates/job.txt`, `emerald/templates/script.m` (in the repo since 2026-12-02; the old copies used the
  Italian variable names dati_epsilon/strati and no longer matched bands2D_prepare) and `bandplot.py`.
  Not needed any more for typical grids: bands2D runs locally (100 x 100, Q = 80, TM: ~4 min with n_jobs = 6).
- `bandplot.py`: script run on the remote host to plot `out.mat`.

---

## 4. Python reference

### 4.1 `emerald/functions.py` and the modules it re-exports

Since 2026-12-02 the functions below live in separate modules (module in brackets in the section
titles); `functions.py` only re-exports them (plus numpy / pandas / matplotlib aliases and
`conversion_factor`, `nm`, `deg`) for old notebooks and scripts. Package code imports the modules
directly (multilayer.py no longer uses `import *`).

**Import-time side effects**: `config.py` loads `config.yml` (or `config.default.yml`), imports `psycopg2`
and connects to PostgreSQL only if `use_database: true` (`config.conn`, else None); `matlab_bridge.py`
creates `eng = _LazyMatlabEngine()`, which starts MATLAB (~8 s) and adds `matlab_engine/` to its path on
the first `eng.*` call; `plotting.py` sets the colour cycle (`plt.rcParams`) and `formatter`.
`remote.debug_query` used an undefined `sql_repr` (insert_row always failed): defined in remote.py.

#### Input parsing and material resolution (materials.py; helpers in utils.py)

| function | status | inputs -> outputs | calls | called by | notes |
|---|---|---|---|---|---|
| `read_yaml(filepath)` | ACTIVE | path -> `{'structures', 'data', 'defaults'}` | yaml.load, get_alias | Multilayer.__init__, tutorial2 | structures = keys starting with struttura/structure (legacy), `data` = whole YAML |
| `load_structure_layers(data, structure, predefined_inserted, materials, nested)` | ACTIVE | YAML dict + structure name -> `{'materials', 'predefined_inserted', 'interior_layers', 'top_layers', 'bottom_layers'}` | load_predefined, get_epsilon_from_csv/dat/number, resolve_grating_component, update_layers, itself (prepend/append/include_ep) | Multilayer.__init__ | handles shorthand `"mat 50"`, grating layers, `eps: def` (csv by name), QE folders |
| `load_predefined(data)` | ACTIVE | `predefined` section -> `{name: material dict}` | get_epsilon_from_csv/dat/number, add_bar, get_alias | load_structure_layers, Multilayer.load_predefined | values: `csv`/`def`, filename, `qe`, `{shelf,book,page}`, `{snapshots...}` (not supported in this version: ValueError), `{folder...}`, `{prefix}`, `{eps|epsx,epsz}`, number |
| `resolve_grating_component(key, eps_val, fallback_key, ...)` | INTERNAL | epsA/epsB (name or number) -> material key | get_epsilon_from_number | load_structure_layers | numbers become materials `a<id>`/`b<id>` |
| `update_layers(materials, epsilon_data, layer_dict, layers, predefined, predefined_inserted, predefined_used)` | INTERNAL | appends a layer dict, registers its material | get_alias | load_structure_layers | non-predefined layers get key = `name` or `m<id>` |
| `get_epsilon_from_csv(filepath)` | ACTIVE | CSV (`energy,eps` or `energy,epsx,epsz`, complex as `(a+bj)`) -> material dict type 1 | pandas, vector | load_predefined, load_structure_layers | |
| `get_epsilon_from_number(layer)` | ACTIVE | number or `{eps}`/`{epsx,epsz}` -> material dict type 2 | complex_cast, vector | load_predefined, load_structure_layers, resolve_grating_component | |
| `get_epsilon_from_dat(layer)` | OPTIONAL | QE epsilon.x output folder(s) -> material dict (epsx, epsz) | epsilon_parser, add_bar, get_alias, vector | load_predefined, load_structure_layers | Quantum ESPRESSO input path |
| `epsilon_parser(params)` | OPTIONAL | folders/prefix -> DataFrame energy, eps_x/y/z (averaged over folders) | parse_epsilon_lines, numeric_dataframe, ensure_list | get_epsilon_from_dat | |
| `parse_epsilon_lines(file_name)` | OPTIONAL | QE file -> list of split lines | add_space_9digit | epsilon_parser | |
| `add_space_9digit(text)` | OPTIONAL | fixes glued numeric columns in QE output | re | parse_epsilon_lines | |
| `numeric_dataframe(data, columns)` | OPTIONAL | string rows -> numeric DataFrame | pandas | epsilon_parser | |
| `get_epsilon_from_db(data)` | OPTIONAL | `{shelf,book,page}` -> `RefractiveIndexMaterial` handle | refractiveindex | prepare_epsilon | |
| `prepare_epsilon(materials, energy)` | ACTIVE | materials dict + grid -> materials_data on the grid | _interp_complex, get_epsilon_from_db | Multilayer.rta_energy/ellipsometry/rta_angles/fields/emt_epsilon/bands2D_prepare, thermo._cell_permittivities, block2 notebook | db materials: range check + direct evaluation; tabulated: linear interp (extrapolates!); constants: broadcast |
| `_interp_complex(e_src, v_src, e_tgt)` | INTERNAL | linear interp of Re and Im separately, with extrapolation | scipy interp1d | prepare_epsilon | mirrors MATLAB interp1 'linear','extrap' |
| `to_matlab_polarization(polarization)` | ACTIVE | str / number / list -> str or `matlab.double` | matlab.double | rta_energy, rta_angles | numeric scalar angle (int, numpy integer, 0-d array) cast to float, as RTA.m requires a double (fixed 2026-12-02, tests/README.md issue 5) |

#### Generic helpers

| function | status | what it does | used by |
|---|---|---|---|
| `get_alias(d, *keys, default)` | ACTIVE | first present key (English/Italian aliases) | everywhere |
| `vector(x)` | INTERNAL | cast to complex ndarray | get_epsilon_from_* |
| `complex_cast(inp)` | INTERNAL | str/number -> complex, accepts `i` suffix | get_epsilon_from_number |
| `ensure_list(value)` / `ensure_array(x)` | INTERNAL | wrap scalars | epsilon_parser / Multilayer (emt*, fields) |
| `add_bar(path)` | INTERNAL | ensure trailing `/` | loaders |
| `run_length_encode(values)` | INTERNAL | [count, value, start] runs | Multilayer.emt_bar |
| `find_peaks(x, y, mode)`, `find_maxima`, `find_minima` | ACTIVE (minor) | local extrema as DataFrame | get_bloch_k (maxima); tutorial2 (minima) |
| `planewave(x, k, a, phi0)` | INTERNAL | fit model | get_bloch_k |
| `get_bloch_k(fields, nxc, extlayer, full_output, plot)` | ACTIVE (option) | fits a plane wave to Hy maxima -> Bloch k | Multilayer.fields with `params['kb']` |
| `plot_field(fields, key, absolute, xp, filename, params)` | ACTIVE | plots Hy/Ex/Ez/Sz along z with shaded layers | Multilayer.fields with `params['plot']` |
| `my_formatter(x, pos)` / module `formatter` | ACTIVE (plots) | tick formatter | rta_energy plot option `'f'` |

#### Database / remote-job helpers (band workflow)

| function | status | what it does | used by |
|---|---|---|---|
| `insert_row(data)` | OPTIONAL | INSERT into `jobs` table, returns id | bands2D_remote (if use_database) |
| `debug_query(query, params)` | INTERNAL | query string for logging | insert_row |
| `remote_job_id(host)` | OPTIONAL (bands) | ssh: read/increment `id.txt` counter on the remote host | bands2D_remote |

#### LEGACY / unused
Removed 2026-12-02 (en2wl, generate_points, epsilon_dbmat, determine_type, get_epsilon_value, load_layers): see git history.

### 4.2 `emerald/multilayer.py` — `class Multilayer`

Constructor `Multilayer(filepath, structure_name=None, parameters=None)` — ACTIVE.
Reads the YAML, resolves layers (`load_structure_layers`), sets attributes:
`data, layers_config, epsilon_data (= materials), interior_layers, top_layers, bottom_layers,
period_thickness (nm), predefined, predefined_list, filepath, system_name`; `parameters`
(default `{'Lambda': 1e-6, 'periods': 1, 'epssup': 1, 'epssub': 1, 'epsA_coeff': 1, 'halfnpw': 0}`)
become attributes (`Lambda` is used as default lateral period). The `energy_index` argument of rta_energy /
ellipsometry is kept for positional compatibility and raises ValueError (its energy table was removed 2026-12-02).

Common `params` keys: `periods` (alias `periodi`), `eps_in`, `eps_out` (required for RTA),
`halfnpw` (default 0), `Lambda`, `polarization` (alias `polarizzazione`: 'TM'/'p', 'TE'/'s',
'unpolarized', angle in degrees (float!), Jones `[px, py]`), plot options (`plot`/`grafico`,
`file`, `fontsize`, `xlim`, `not_close_plot`, `plot_title`, ...).

| method | status | inputs | outputs | calls | used by |
|---|---|---|---|---|---|
| `rta_energy(energy, energy_index, params, theta=0, kx=0, emt=False)` | ACTIVE | energy [eV] array; fixed `theta` [deg] (kpar = k0 sqrt(eps_in) sin theta) or fixed `kx` [1/m] | dict: `R`, `T` (Nw), `Al` (Nw x Nlayers, only last column = 1-R-T), `A`=`Atot`, `s` (sign of prod Re epsz of interior B materials), `energy`, `rAll` {rx, ry, rz: Nw x Nh [x Npol], kx}, `rp` and/or `rs` (complex specular r) | prepare_epsilon, emt, to_matlab_polarization, **eng.RTA** (nargout 6) | tutorials, thermo.reflection_coefficients |
| `rta_angles(angles, energy, params, emt=False)` | ACTIVE | angles [deg], single energy | dict: `R`, `T`, `A` (Nangles x Nlayers), `Atot`, `angles`, `s` | prepare_epsilon, emt, **eng.RTA** (nargout 4) | tutorial1 |
| `ellipsometry(energy, energy_index, params, theta=0, kx=0)` | ACTIVE | as rta_energy; non-grating stacks only; exp(-i w t): rho = r_p/r_s from engine.to_fresnel_convention, <eps> with eps2 > 0 for absorbing samples (fixed 2026-12-03) | dict: `Psi_deg`, `Delta_deg`, `rho`, `eps1`, `eps2`, `eps_pseudo`, `theta0_deg`, `energy` | prepare_epsilon, **eng.SpecularAmplitudes** | — (new) |
| `fields(energy, theta=0, nx=80, nz=80, kx=None, params, absolute=False, symmetry=True, emt=False)` | ACTIVE | single energy; `kx` overrides `theta`; `extL_coeff`/`extL_dist` set the half-space thickness shown | dict: `x`, `z`, `Hy`, `Ex`, `Ez` (nx x nz), `Sz` (nz), `layers` {thicknesses, types (0/1/2/3=grating), eps}, [`kb`] | prepare_epsilon, emt, **engine.stackFieldsTM**, itself (with -kx, symmetry), get_bloch_k, plot_field | tutorial1, tutorial2 |
| `emt_epsilon(energy)` | ACTIVE | energy | DataFrame energy, epsx (arithmetic mean), epsz (harmonic mean) of the interior cell | prepare_epsilon, get_thicknesses | emt, emt_type, block2 |
| `emt_type(energy)` | ACTIVE | energy | (types array 0 ordinary / 1 type I / 2 type II / 3 metallic, eps_eff DataFrame) | emt_epsilon | emt_bar |
| `emt_bar(energy, ax, ymin, height, colors, labels, legend, legend_kw, alpha)` | ACTIVE | matplotlib axis | (ax, types) | emt_type, run_length_encode | emt(bar=True) |
| `emt(energy_array, bar=False, ax=None, **bar_kw)` | ACTIVE | energy grid | (emt_key, emt_material, emt_layer list) to replace the interior stack | emt_epsilon, emt_bar | rta_energy/rta_angles/fields with emt=True, block2 |
| `load_predefined(predefined)` | ACTIVE | predefined section | self (caches `predefined`, `predefined_list`) | functions.load_predefined | __init__ |
| `get_thicknesses()` | INTERNAL | — | array of interior thicknesses [nm] | — | emt_epsilon, epsilon |
| `update_thickness(d)` | LEGACY | d [nm] | sets every interior layer thickness and `period_thickness = d * n_layers` | — | unused |
| `delete_im()` | ACTIVE (fixed 2026-12-02) | — | self; sets `real_only` on every material, so prepare_epsilon returns Re(eps_x), Re(eps_z) (any source) | — | lossless comparisons |
| `bands1D(P, Q, path, eps1, eps2, backend=None)` | ACTIVE (bands) | k-path (steps, 2) in units of 2pi/period | {'energy' (steps, 3N) eV, 'pbn' (0-based)} | engine.bands1D | — |
| `bands2D(energy, kx, params)` | ACTIVE (bands) | params Q, pol, method ('corrected'/'literal'), field, n_jobs, [P, Lambda, f, backend] | dict kz (Nk, Nw), kz_norm, atl (Nw, Nk), energy, kx, Lz, [field, G, Gz] | prepare_epsilon, engine_py.bands.bloch_bands or engine.bands2D_main | bands2Dz |
| `bands2Dz(energy, kx, params, only_save, file)` | ACTIVE (alias) | as bands2D literal | (atl, field, G) | bands2D | — |
| `bands2D_prepare(energy, kx, params, file)` | ACTIVE (bands) | energy, kx, params (f, Lambda, P, Q, jobid) | path of saved .mat | prepare_epsilon, _literal_band_layers, eng.bands2D_prepare | bands2D_remote |
| `bands2D_remote(energy, kx, params)` | OPTIONAL (bands, HPC; templates in emerald/templates) | params host (default `ly2`), partition, ... | jobid | remote_job_id, bands2D_prepare, ssh/scp/sbatch, insert_row | tutorial2 |
| commented `emt3`, `emt_energy`, `emt_angle`, `emt_bars` | LEGACY | dead code in comments | | | |

### 4.3 `emerald/bloch.py`

bloch_half_trace(eps_x, eps_z, thicknesses_nm, energy, kx, pol) -> cos(k_zB Lambda) (Nk, Nw); bloch_kz (Im >= 0);
bloch_kz_map(file, m, ...); hyperbolic_bands (EMT bands 0/1/2, emt.effective_permittivity); _cell_permittivities(file, m,
energy) -> eps_x, eps_z, thicknesses [nm] of the interior cell; mode_masks / cell_mode_masks (Bloch p/s, hyperbolic,
band; lossless by default). Lengths in nm, values < 1e-3 nm rejected (`_nm_to_m`). Tests: tests/python/test_bloch.py.

### 4.4 Other Python files
| file | status | notes |
|---|---|---|
| `emerald/__init__.py` | ACTIVE | `from .multilayer import Multilayer`; `__version__ = "1.3.0"` (same as pyproject.toml) |
| `emerald/bandplot.py` | OPTIONAL (remote band workflow) | scripts: load `out.mat` (atl, kx, energy, Lx, jobid) and plot |

## 5. MATLAB engine reference (`emerald/matlab_engine`)

Entry points called from Python: `RTA`, `SpecularAmplitudes`, `stackFieldsTM`
(+ band functions). Everything else is internal.

### 5.1 Current engine (ACTIVE)

| file | inputs -> outputs | calls | called by | what it does |
|---|---|---|---|---|
| `RTA.m` | `(Lambda, periods, materials, top_layers, interior_layers, bottom_layers, energy, kpar, eps_in, eps_out, halfnpw, pol)` -> `[R, T, A, signs, SGlobal, rAll]` | lookup_epsilon, SMatrix, boundarySMatrix, joinMatrix4, star2, splitMatrix4, local `resolve_polarization` | Multilayer.rta_energy / rta_angles | loop over energy points: builds layer data (conj eps - 1i*1e-3), total S-matrix, half-space S-matrices (eps_in/eps_out without eps_reg), global S; solves each polarization state; R, T power sums over orders, A(:,end) = 1-R-T; `rAll` complex r per order. kpar = 0 is offset to 1e-9 k0. R/T normalized by the incident flux (local `incident_flux`, fixed 2026-10-19; NaN for evanescent incidence) |
| `SpecularAmplitudes.m` | same first 11 args -> `[rp0, rs0, Kxn0]` (Nw) | same as RTA | Multilayer.ellipsometry | raw complex zero-order r for p and s |
| `SMatrix.m` | `(data struct array [D (m), fg, epsA, epsB], Lx, Lz, halfnpw, k0, kx)` -> `[Stot, comp.Kx]` | precompute_indices, getf, fourier1D_multi (400 pts), get_epsconv, layerMatrix, star2 | RTA, SpecularAmplitudes | per layer: convolution matrix (Laurent rule; homogeneous -> eps*I), eigenmodes, S-matrix in the gap (Wg, Vg) reference, star-product chain. Note: `expm` of the diagonal Lambda matrix (= elementwise exp) |
| `precompute_indices.m` | `(P, Q, Lx, Lz, kx, k0)` -> `[Cp, Cq, Pn, Qn, G, Wg, Vg]` | getG, layerMatrix | SMatrix, stackFieldsCore | harmonic index differences, reciprocal vectors, gap eigenmodes |
| `layerMatrix.m` | `(epsconv, Kxn, mu[, epszconv])` -> `[W, V, Lambda]` | eig | SMatrix, boundarySMatrix, precompute_indices | P/Q matrices (`epszconv`, default epsconv, in P: TM block), `eig(P*Q)`, Lambda = sqrt (branch choice matters) |
| `boundarySMatrix.m` | `(epsilon, Kxn, 'R'|'T')` -> struct S (S11..S22, W) | layerMatrix | RTA, SpecularAmplitudes | half-space S-matrix vs the gap reference |
| `star2.m` | `(SA, SB)` [N x N x pages] -> star product | pageinv, pagemtimes | SMatrix, RTA, SpecularAmplitudes, stackFieldsCore, periodMultiplyer | vectorized Redheffer star product |
| `fourier1D_multi.m` | `(eps1, eps2, f, periods, Lambda, halfnpw, steps)` -> Fourier coefficients (Nw x 2*halfnpw+1) | `square` (Signal Processing Toolbox), trapz | SMatrix, bands2D_main, bands2D_v2 | numerical Fourier series of a binary grating |
| `get_epsconv.m` | `(epsTrasf, Cp, Cq)` -> Toeplitz convolution matrix | — | SMatrix, stackFieldsCore | indexes only the first page of epsTrasf |
| `lookup_epsilon.m` | `(materials, epsA_keys, epsB_keys, j)` -> eps x/z of A and B per layer at grid point j | — | RTA, SpecularAmplitudes, stackFieldsCore, fields_tm | no interpolation (Python already resolved the grid) |
| `getG.m`, `getf.m`, `joinMatrix4.m`, `splitMatrix4.m` | small helpers | — | as listed above | reciprocal vectors / optional field / block join / block split |
| `stackFieldsTM.m`, `stackFieldsTE.m` | `(Lambda, periods, materials, top, interior, bottom, energy, kpar, eps_in, eps_out, halfnpw, nx, nzTot, extL)` -> `[x, z, U, V, W, Sz, er]` | stackFieldsCore | Multilayer.fields (TM only) | field maps; TM rescales Hy to the fields_tm.m convention |
| `stackFieldsCore.m` | `(pol, ...same...)` | precompute_indices, get_epsconv, lookup_epsilon, star2, splitMatrix4, local regionModes, stepConvolution, forwardRoot, slabS, interfaceS, portWaves | stackFieldsTM/TE | independent solver: Li inverse rule for epsx, Laurent for epsz (correct for hyperbolic layers), eps used as stored, Sz normalized to incident flux (Inf/NaN for evanescent incidence) |

### 5.2 Band structure engine (reference for the port; see 3.7)

| file | status | notes |
|---|---|---|
| `bands2D_prepare.m` | ACTIVE (bands) | `save(file)` of the inputs; called by Multilayer.bands2D_prepare |
| `bands2D_main.m` | ACTIVE (literal reference) | `(energy, kx, epsilon_data, layers, fillingFactor, Lx, Lz, P, Q)` -> `[atl, field, G]`; `parfor` over kx, `eig(matD(...))` per energy; profile = epsB.z of the first two layers (fourier1D_multi, 4000 samples), k0 = E * 5067730; atl = sort_vector's pick (tests/README.md issue 11: may be an unphysical TE mode) |
| `matD.m` | ACTIVE (literal reference) | 4N x 4N eigenproblem [Ex; Ey; Hx; Hy]; TM block correct (Laurent inv([[eps]]) for eps_z), TE block wrong (`1j*eps - Kx^2`) |
| `sort_vector.m` | ACTIVE (literal reference) | sorts by real part, returns the upper half and the index of its first element |
| `get_epsilon.m` | ACTIVE (literal reference) | interp1 linear with extrapolation (nearest for one energy); key '0' = vacuum |
| `bands1D.m` | ACTIVE (literal reference) | real bands along a k-path, eig(Kb^2, blkdiag(eps x3)), fraction 0.5, k0 = E * 5067730 |
| `fourier1D.m` | ACTIVE (literal reference) | single-energy fourier1D_multi; used by bands1D |

### 5.3 Unused / debug
Removed 2026-12-02 (git history): fields_tm.m / fields_tm.p (old TM field solver), correction.m, saveInputArgs.m,
bands2D_v2.m, periodMultiplyer.m (its period-doubling logic lives in engine_py/fast.py), emerald/test1.m.

---

### 5.4 Python engine (`emerald/engine_py`) and adapter

| file | status | notes |
|---|---|---|
| `engine_py/<name>.py` | ACTIVE (backend 'python') | one function per MATLAB file, same name and argument order: getG, getf, joinMatrix4, splitMatrix4, star2, layerMatrix, precompute_indices, fourier1D_multi, get_epsconv, lookup_epsilon (j 0-based), boundarySMatrix, SMatrix, RTA (+ resolve_polarization), SpecularAmplitudes, stackFieldsCore (+ local regionModes, stepConvolution, forwardRoot, slabS, interfaceS, portWaves), stackFieldsTM, stackFieldsTE. Literal port of the current MATLAB behaviour (quirks listed in tests/python/README.md); validated vs tests/reference to <= 2e-12 |
| `engine_py/fast.py` | ACTIVE (default `method='fast'`) | vectorized engine: all points at once, closed-form diagonal S-matrices for homogeneous layers and half spaces (W = I), batched eig/solve for gratings, period doubling (periodMultiplyer logic). Agrees with the literal port to <= 3e-12; `method='literal'` keeps the line-by-line port as reference |
| `engine_py/parallel.py` | ACTIVE | `n_jobs` keyword of RTA / SpecularAmplitudes: chunks of energy points on a persistent process pool, BLAS 1 thread per worker, bit-identical results |
| `engine_py/grid.py` | ACTIVE | `rta_grid(..., energy, kx, ...)`: (Nk, Nw) grid in one RTA call (near-field-like workload) |
| `emerald/engine.py` | ACTIVE | adapter `RTA(..., nargout, backend, n_jobs)`, `SpecularAmplitudes(...)`, `stackFieldsTM(..., backend)`, `stackFieldsTE(...)`: backend from argument / `EMERALD_BACKEND` / config `backend` / 'matlab'; Python results shaped like matlab.engine output. Called by Multilayer.rta_energy, rta_angles, ellipsometry (params['backend'], params['n_jobs']) and Multilayer.fields (params['backend']) |

`Multilayer.rta_grid(energy, kx, params, emt)`: whole (kx, energy) grid through engine_py.rta_grid
(Python backend), the (kx, energy) workload of near-field reflection coefficients.

Field solver ported in phase 3 (2026-11-06): stackFields* vs tests/reference <= 1.2e-12.
Band code ported 2026-12-02 (phase 7):

| file | status | notes |
|---|---|---|
| `engine_py/matD.py`, `sort_vector.py` (index 0-based), `get_epsilon.py`, `fourier1D.py`, `bands2D_main.py` (serial), `bands1D.py` (pbn 0-based; eigh when MATLAB takes the Cholesky path) | ACTIVE (literal) | vs tests/reference <= 3e-14 (atl, G, bands1D energies; Hy eigenvectors phase-aligned where the picked mode is TM) |
| `engine_py/bands.py` | ACTIVE (corrected) | `bloch_bands(energy, kx, eps_x, eps_z, thicknesses, Q, pol, field, n_jobs)` -> kz (Nk, Nw) [1/m], kz_norm, Lz, Gz, [field]; `fourier_coefficients`. TE vs thermo.bloch_kz <= 1e-8 (Q = 20), TM 6e-4 (Q = 20) / 3e-5 (Q = 60) for metal/SiC up to 80 k0 (Laurent as matD: 2e-2 / 6e-3) |
| `engine.bands2D_main`, `engine.bands1D` | ACTIVE | adapters (backend); bands1D pbn 0-based for both |

## 6. Known issues (summary)

Details and evidence in `tests/README.md`.
1. (fixed 2026-10-19) RTA.m: R/T power was not normalized by the incident flux off normal incidence.
8. (fixed 2026-10-19) Front-end angle conversion now uses the incidence medium (`multilayer.kpar_from_angle`): eps_out for RTA/SpecularAmplitudes, eps_in for stackFields (which call the incidence half space eps_in). The naming mismatch between the two engines remains.
2. (fixed 2026-12-02) Integer polarization angle broke RTA.m (to_matlab_polarization now casts to float).
3. (removed 2026-12-02) `Multilayer.epsilon` / `get_epsilon` / `get_epsilon_value` used the old data layout and failed; (fixed 2026-12-02: `bands2Dz` is an alias of bands2D, the remote templates are in emerald/templates); `delete_im` (fixed 2026-12-02) used to corrupt the material dicts.
4. `examples/agsic/data/SiC_300K.csv` uses Im(eps) < 0.
5. (fixed in phase 2) `functions.py` used to start MATLAB and import psycopg2 at import time.
7. (fixed 2026-10-19) RTA.m / SpecularAmplitudes.m used only `epsx`; now eps_z enters the TM block (layerMatrix 4th argument `epszconv`, SMatrix data fields `epszA`/`epszB`).
6. (fixed 2026-12-02) Energy->k factor: one value e/(hbar c) (`emerald/constants.py`, same digits in the .m files); before, MATLAB/engine_py used 5067730.716, nearfield/thermo slightly different values (up to 6e-10 relative). Bands code (LEGACY) still uses 5067730.

## 7. Tests
- `tests/inputs`, `tests/reference`: engine-level (MATLAB) inputs/outputs, incl. unit cases for SMatrix, star2, layerMatrix, ... (`tests/matlab/*.m` to regenerate).
- `tests/emerald_cases`: same cases in EMERALD YAML/CSV format, run through the Python API (`run_cases.py`), cross-checked with the engine references (`compare_with_engine_refs.py`).
- Bands: tests/inputs bands2D_* / bands1D_* / unit_matD / unit_sort_vector (MATLAB references), tests/python/test_bands.py.
