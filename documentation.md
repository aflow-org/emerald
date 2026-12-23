# AFLOW-EMERALD — Software Documentation

**ElectroMagnetic modes EngineeRing in Advanced LayereD materials**

Document version: 2.0 —
Repository: https://github.com/aflow-org/emerald · License: GPL-3.0-or-later

---

## 1. Overview

AFLOW-EMERALD is a Python framework for simulating electromagnetic wave propagation in layered (multilayer) materials and periodically structured metamaterials. The code implements two complementary formalisms:

- **Scattering-Matrix Method (SMM)**, for finite stacks: computes optical spectra (reflectance, transmittance, absorbance) and electromagnetic field distributions.
- **Plane-Wave Expansion (PWE)**, for infinite periodic media: computes photonic bandstructures (Bloch modes), 
  including complex-*k* formulations for dispersive and absorbing materials.

Optical simulations are grounded on the electronic/optical properties of the constituent materials, which can come from experimental measurements, literature data, or *ab initio* calculations (e.g. Quantum ESPRESSO output).

The entire Python application logic lives in a single module, `multilayer.py`, which defines the `Multilayer` class together with a set of supporting auxiliary functions (in `functions.py`). Computationally intensive tasks run in the package's own vectorized NumPy/SciPy engine (`emerald/enginepy`).

### 1.1 Requirements

| Component | Version |
|---|---|
| Python | ≥ 3.10 |
| numpy | ≥ 2.1 |
| scipy | ≥ 1.14 |
| matplotlib | ≥ 3.9 |
| pandas, PyYAML, mplcursors, refractiveindex | any recent version |
| jupyterlab | any recent version (for the tutorial notebooks) |

Install the package, with its dependencies, from a clone of the repository:

```bash
git clone https://github.com/aflow-org/emerald.git
cd emerald
pip install .
```

The tutorials are Jupyter notebooks in `examples/` (`cd examples && jupyter lab`). The examples below use
`examples/systems.yml` and are meant to be run from the `examples/` folder, since the material data files in it are
given relative to that folder (see section 3).

### 1.2 Package layout

```
emerald/
├── __init__.py          # exposes the Multilayer class
├── multilayer.py         # Multilayer class (main API)
├── materials.py          # YAML / CSV / QE / refractiveindex.info parsing, materials on a grid
├── plotting.py, utils.py # field plots, small helpers
├── functions.py          # compatibility module: re-exports the helpers above (`from emerald.functions import *`)
├── bloch.py, emt.py      # periodic-cell optics (Bloch k_z, EMT)
├── engine.py, enginepy/ # engine adapter and the numerical engine (RCWA / S-matrix, fields, bands)
└── <name>.yaml            # user-provided multilayer structure configuration file
```

---

## 2. Quick start

```python
from emerald import Multilayer

filepath = "systems.yml"
structure = "sys1"

mat = Multilayer(filepath, structure)

result = mat.rta_energy(energy=np.linspace(0.5, 4.5, 400),
                         params={"eps_in": 1, "eps_out": 1, "plot": "RTA"})
```

Every simulation requires only three steps: import the class, instantiate it pointing to a YAML file that describes the system geometry, and call one of the calculation functionalities (`rta_energy`, `rta_angles`, `fields`, `bands2D`, ...).

---

## 3. YAML configuration file

The YAML file is organized into two main sections: **predefined materials** and **multilayer structures**. A single file can describe multiple systems, each identified by a unique key.

### 3.1 Materials section (`predefined`)

Each material can be defined in these ways:

- **numerical dielectric constant** (real or complex): `Ag: -14.4204+1.064j`
- **CSV file** with columns `energy, eps` (or `energy, epsx, epsz` for anisotropic materials): `Au: gold.csv` or `SiO2: csv` (shortcut → `SiO2.csv`)
- **refractiveindex.info material file** (the `.yml` file of a page of the refractiveindex.info database, downloaded and put in the data folder; works offline): `Ag2: Ag_Johnson.yml`. Tabulated n, k and the dispersion formulas 1-9 are supported; energies outside the range of the file raise an error
- **Quantum ESPRESSO output** (`epsilon.x`): `GaAs: qe` (shortcut) or with explicit parameters:

```yaml
predefined:
  prepath_csv: dati
  air:
    eps: 1
  Ag:
    eps: -14.4204+1.064j
  Au: gold.csv
  SiO2: csv          # → SiO2.csv
  GaAs: qe            # → GaAs.dat
  InAs:
    prefix: InAs       # optional if it matches the material name
    folder: InAs-doped
  Ag1:
    shelf: main         # refractiveindex.info database
    book: Ag
    page: Johnson
  Ag2: Ag_Johnson.yml  # refractiveindex.info material file in the data folder
```

Useful keys:

- `prepath` / `prepath_csv` / `prepath_qe`: base path for the data files (backend-specific for CSV or QE).
- Path resolution conventions: an alphanumeric-initial path is relative to `prepath`; a `./`-prefixed path is resolved relative to the configuration file directory (ignoring `prepath`); a `/`-prefixed path is treated as absolute.

### 3.2 Structures section (multilayer)

Each system is an ordered sequence of layers, indexed by consecutive integers starting from `1`. The file describes **only the unit cell**: the number of periods is a parameter passed to the calculation functions, not to the YAML definition.

**Homogeneous layer** — defined by `eps` (or `epsA`) and `d` (alias: `thickness`, in nanometers):

```yaml
sys2:
  1:
    eps: 5           # numerical dielectric constant
    d: 20
  2:
    eps: GaAs         # predefined material
    d: 20
```
You can use both `d` and `thickness` interchangeably to specify the thickness of each layer.
Shorthand form (predefined materials only): `1: air 50` is equivalent to `eps: air, d: 50`.

**Laterally inhomogeneous / grating layer** — defined by `epsA`, `epsB` (optional, default equal to 1) and `fg` (horizontal *filling factor* of material A):

```yaml
grating:
  1:
    d: 10
    epsA: Ag
    epsB: air
    fg: 0.5
```

**Block inclusion** — the `prepend` and `append` keys allow importing layers from another structure:

- `prepend`: inserts layers *before* the unit cell (e.g. a surface grating).
- `append`: inserts layers *after* the unit cell.

Each of these keys also accepts a comma-separated list of multiple blocks. Important: imported blocks only contribute their own numbered layers — any nested `prepend`/`append` inside the imported block is **not** propagated.

```yaml
sys1:
  prepend: grating
  1:
    eps: Au
    d: 10
  2:
    eps: InAs
    d: 10

sys3:
  prepend: grating, sys2
  1:
    eps: 9
    d: 12
```

---

## 4. The `Multilayer` class

```python
Multilayer(filepath, structure_name=None, parameters=None)
```

Loads a multilayer structure definition from a YAML file and prepares it for RTA/field/bandstructure calculations.

**Constructor parameters**

| Name | Description | Default |
|---|---|---|
| `filepath` | path to the YAML configuration file | — |
| `structure_name` | key of the structure to load | `None` |
| `parameters` | dictionary overriding the default parameters (`Lambda`, `periods`, `epssup`, `epssub`, `epsA_coeff`, `halfnpw`) | see below |

Internal defaults: `Lambda=1e-6`, `periods=1`, `epssup=1`, `epssub=1`, `epsA_coeff=1`, `halfnpw=0`.

After initialization, the instance exposes, among others, the attributes: `layers_config`, `epsilon_data`, `interior_layers`, `top_layers`, `bottom_layers`, `period_thickness`, `defaults`, `defaults_list`.

### 4.1 Core functionalities

The class exposes four main calculation functionalities (plus several auxiliary and effective-medium-theory methods).

#### `rta_energy(energy=None, energy_index=None, params=None, theta=0, kx=0)`

(`energy_index` is no longer supported: pass `energy`.)

Computes the **reflectance / transmittance / absorbance (RTA)** optical spectra as a function of energy, at a fixed angle of incidence (or `kx`).

- `energy`: array (or single value) of energies in eV at which the spectrum is computed. If the points do not coincide with those of the dielectric-function dataset, the software performs polynomial interpolation.
- `theta`: angle of incidence relative to the optical axis *z* (default 0°).
- `params` (dictionary), relevant keys: `periods` (number of periods, required for a physical calculation), `Lambda` (in-plane cell width, default in nm), `halfnpw` (number of plane-wave half-harmonics), `eps_in`, `eps_out` (dielectric constants of the incidence medium, above the top layer, where `theta` is measured, and of the exit medium, below the bottom layer; default 1), `plot` (string combining `'R'`, `'T'`, `'A'`, `'f'` for axis formatting), `xlim`, `fontsize`, `file` (saves the figure), `not_close_plot`, `vertical_lines_off`.

Returns a dictionary: `{'R', 'T', 'Al' (per-layer absorbance), 'A'/'Atot', 's' (signs), 'energy'}`.

#### `rta_angles(angles, energy, params=None)`

Computes the RTA spectra as a function of the **angle of incidence**, at a fixed energy. Takes the same parameters as `rta_energy` (`periods`, `eps_in`, `eps_out`, ...). Returns `{'R', 'T', 'A', 'Atot', 'angles'}`.

#### `ellipsometry(energy, params=None, theta=0, kx=0)`

Computes what a spectroscopic **ellipsometer** measures on the stack (laterally homogeneous stacks only) vs. energy, at
a fixed angle of incidence `theta` (in the incidence medium `eps_in`, the ambient): the ellipsometric angles Psi and
Delta, rho = r_p / r_s = tan(Psi) e^{i Delta}, and the pseudo-dielectric function ⟨ε⟩ of the two-phase
(ambient/substrate) inversion. ⟨ε⟩ is the dielectric function of the sample only for a homogeneous half space; for a
multilayer it is a re-parametrization of Psi and Delta.

- `params`: as in `rta_energy` (`periods`, `eps_in`, `eps_out`, ...), plus `thickness_spread` (relative standard
  deviation σ of the stack thickness over the light spot, default 0) and `spread_nodes` (default 201). With
  σ > 0 all layer thicknesses are scaled by (1 + δ), δ ~ N(0, σ), and the reflected intensities |r_p|², |r_s|²,
  r_p r_s* are averaged over δ: tan Psi = (⟨|r_p|²⟩ / ⟨|r_s|²⟩)^½, Delta = arg ⟨r_p r_s*⟩. This damps the
  interference fringes of thick transparent stacks as in a measurement (2-3 % for a transparent stack ~2 µm
  thick) and depolarizes the reflected light.

Returns `{'Psi_deg', 'Delta_deg', 'rho', 'eps1', 'eps2', 'eps_pseudo', 'polarization_degree', 'rp', 'rs',
'theta0_deg', 'energy'}`; `polarization_degree` is that of the reflected light (1 without thickness spread), `rp`, `rs`
are the Fresnel coefficients of the nominal stack.

#### `fields(energy, theta=0, nx=80, nz=80, kx=None, params=None, absolute=False, symmetry=True)`

Reconstructs the **electromagnetic field profiles** (Hy, Ex, Ez, Poynting vector Sz) in real space along the stack, at a fixed energy and angle (or `kx`).

- `nx`, `nz`: spatial grid resolution (in-plane / along z).
- `kx`: if not specified, it is derived from `energy`, `theta` and `eps_in`.
- `symmetry`: if `True`, averages the result with the one computed at `-kx` (useful for normal/symmetric incidence).
- `params` further includes `extL_dist` / `extL_coeff` (extension of the calculation domain in the external media), `kb`/`kb_plot` (Bloch wavevector estimation via sinusoidal fit), `plot` (field key to plot, e.g. `'Hy'`, `'Ex'`), `xp` (x-index of the 1D cross-section to plot).

Returns a dictionary with `x`, `z`, `Hy`, `Ex`, `Ez`, `Sz`, `layers` (thicknesses/types/eps of each reconstructed layer), and optionally `kb`.

#### `bands2D(energy, kx, params=None)`

Computes the **complex band structure** k_z(E, kx) of the periodic cell (interior layers, homogeneous uniaxial
layers) by plane waves: TM and TE solved separately, forward Bloch mode in the first Brillouin zone.
`params`: `Q` (harmonics -Q..Q, default 20), `pol` (`'TM'`/`'TE'`), `field`, `n_jobs`. Returns a dict with `kz`
(Nk × Nw, 1/m), `kz_norm` = k_z/(2π/Lz), `atl` (Nw × Nk, energy along rows, as in the tutorial plots), `energy`, `kx`,
`Lz` (nm), and optionally `field` (H_y or E_y harmonics).

#### `bands1D(path, energy, pol='TM')`

Computes the **real bands** E(k) of the periodic cell along `path`, a list of points (k_x, k_z) in units of
2π/Lz (Lz = period of the cell), exactly from the transfer matrix of the cell: the band energies are the zeros of
cos(k_zB Lz) − cos(k_z Lz) on the `energy` grid (real parts of the permittivities). Returns a dict with `energy`
(steps × Nbands, eV, NaN where a band has no zero in the grid), `s` (path length) and `path`.


### 4.3 Auxiliary methods

| Method | Description |
|---|---|
| `delete_im()` | discards, in place, the imaginary part of ε for every material, any source (lossless comparisons; the engine still adds 1e-3 of loss to the layers of RTA) |
| `get_thicknesses()` | array of the interior layer thicknesses |
| `update_thickness(d)` | sets a uniform thickness `d` for all interior layers and updates the period thickness |

---

## 5. Simulation parameters (`params`)

Summary table of the calculation parameters shared by the core functionalities (✔ = applicable):

| Parameter | Description | RTA | EM fields | Bands | Mandatory | Default |
|---|---|:---:|:---:|:---:|:---:|---------|
| `periods` | number of periods | ✔ | ✔ | ✔ | Yes | 1       |
| `energy` | energy range | ✔ | ✔ | ✔ | Yes | —       |
| `Lambda` | in-plane cell width | ✔ | ✔ | ✔ | No | 100 nm  |
| `halfnpw` | (half) number of plane waves | ✔ | ✔ | ✔ | No | 0       |
| `eps_in` | dielectric constant of the incidence medium (above the top layer; `theta` is measured in it) | ✔ | ✔ | | No | 1       |
| `eps_out` | dielectric constant of the exit medium (below the bottom layer) | ✔ | ✔ | | No | 1       |
| `extL_dist` | external spatial extension for field calculation | | ✔ | | Yes | —       |
| `plot` | plot format | ✔ | ✔ | ✔ | No | no plot |
| `file` | picture saving path | ✔ | ✔ | ✔ | No | —       |
| `kx` | in-plane wavevector array | | | ✔ | Yes | —       |
| `lines` | resonance lines on the 2D map | | | ✔ | No | `True`  |
| `resonance` | resonances to plot | | | ✔ | No | all     |

---

## 6. Usage examples

### 6.1 RTA spectrum vs. energy (photonic crystal / hyperbolic metamaterial)

```python
from emerald import Multilayer
import numpy as np

mat = Multilayer("systems.yml", "sys2")
res = mat.rta_energy(
    energy=np.linspace(0.01, 4.5, 500),
    params={"periods": 5, "eps_in": 1, "eps_out": 1, "plot": "RTA"}
)
# res['R'], res['T'], res['A'], res['energy']
```

### 6.2 Angle-resolved spectrum (surface plasmon excitation)

```python
res = mat.rta_angles(
    angles=np.linspace(0, 90, 200),
    energy=2.5,
    params={"periods": 1, "eps_in": 1.47**2, "eps_out": 1, "plot": "R"}
)
```

### 6.3 Electromagnetic field profiles

```python
fields = mat.fields(
    energy=2.23, theta=0, nx=200, nz=400,
    params={"periods": 6, "eps_in": 1, "eps_out": 1,
            "extL_coeff": 0.3, "plot": "Hy"}
)
```

### 6.4 Photonic bandstructure (infinite medium)

```python
res = mat.bands2D(
    energy=np.linspace(0.1, 4.0, 400),
    kx=np.linspace(0, 2e7, 100),            # 1/m
    params={"Q": 40, "pol": "TM", "n_jobs": 6}
)
res["kz"]        # (Nk, Nw) complex Bloch k_z [1/m]; res["atl"] = k_z / (2 pi / Lz), (Nw, Nk)
```

---

## 7. Developer notes

- The numerical engine is `emerald/enginepy` (pure NumPy/SciPy): RTA / SpecularAmplitudes (vectorized, closed forms
  for homogeneous layers, period doubling), the field solver and the band solvers. It was ported from the former
  MATLAB engine (removed in December 2026) and validated against its outputs and against analytic results.
- `n_jobs` in `params` splits a calculation over worker processes (useful for gratings and band maps).

---

## 8. Reference

> S. Campanaro, L. Bursi, N. H. Anderson, S. Curtarolo, A. Calzolari,
> *AFLOW-EMERALD: ElectroMagnetic modes EngineeRing in Advanced LayereD materials*,
> Computational Materials Science **276**, 115104 (2027).
> [doi:10.1016/j.commatsci.2026.115104](https://doi.org/10.1016/j.commatsci.2026.115104)