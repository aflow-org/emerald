# EMERALD engine regression data

(Items below that mention thermo, nearfield or snapshots refer to near-field code that is not part of this version.)

Frozen inputs and reference outputs of the former MATLAB engine, against which the Python engine
(`../emerald/enginepy`) is tested, band-structure functions included (`bands2D_main`, `bands1D`, since 2026-12-02).
**The MATLAB engine was removed on 2026-12-03** (it is in earlier commits of this repository, with `tests/matlab/`
build_inputs.m and generate_references.m that produced these files): the references are frozen and must not be
regenerated or edited. Mentions of `.m` files below refer to that engine; enginepy has functions with the same
names.

```
tests/
  inputs/<case>.mat              fn, args, argnames, outnames, description, kind
  reference/<case>.mat           out (one field per output), elapsed [s], meta
  reference/engine_manifest.txt  git commit + SHA-256 of the engine files used
  emerald_cases/                 same cases in EMERALD format (YAML + CSV) run through the
                                 full Python front-end (see emerald_cases/README.md)
```

Generated (until 2026-12-03, in MATLAB, earlier commits of this repository): `cd tests/matlab; build_inputs; generate_references`.
Inputs are self-contained (materials already resolved on each case's energy grid,
exactly as `prepare_epsilon` hands them to the engine), so they do not depend on the
example CSVs once built. `elapsed` is the median MATLAB run time: use it as the
speed baseline for the Python port.

## Cases

| kind | case | function | what it exercises |
|---|---|---|---|
| system | rta_hmm_tacsic_RT_TM_normal | RTA | normal incidence (kpar=0 offset), TM |
| system | rta_hmm_tacsic_HT_unpol_45 | RTA | 'unpolarized' (two incoherent solves) |
| system | rta_hmm_sictac_RT_TE_30 | RTA | TE |
| system | rta_hmm_substrate_polangle30 | RTA | top/bottom layers, incidence medium 2.25 (eps_out of RTA.m), numeric pol angle |
| system | rta_hmm_jones | RTA | complex Jones vector [1, 1i] |
| system | rta_anisotropic_ag_sic300K | RTA | epsx != epsz material |
| system | rta_evanescent_kx_sweep | RTA | kpar 0.1..60 k0 at fixed E (Tpn use case) |
| system | rta_angle_sweep | RTA | 0..85 deg at fixed E |
| system | rta_grating_TM / _unpol | RTA | grating layer, halfnpw=5 (Fourier path) |
| system | rta_slab_analytic | RTA | single eps=4 slab vs Airy formula |
| system | spec_hmm_50deg, spec_hmm_substrate_70deg | SpecularAmplitudes | complex rp0, rs0 |
| system | fields_TM_hmm / _evanescent / _grating | stackFieldsTM | field maps |
| system | fields_TE_hmm | stackFieldsTE | field maps |
| system | fields_TM_aniso_slab / _agsic | stackFieldsTM | uniaxial layers (eps_x != eps_z), check of the eps_z handling of RTA |
| system | bands2D_hmm_P0 / _aniso_P1 | bands2D_main | complex k_z map (P = 0 and P = 1, epsB.z of the first two layers; 0.088 / 0.132 eV extrapolated by get_epsilon); MATLAB starts a parallel pool |
| system | bands1D_dielectric / _lossy | bands1D | real bands on a Gamma-X-M path (Cholesky and QZ paths of eig(A, B)) |
| unit | unit_matD, unit_sort_vector | matD, sort_vector | band eigenproblem matrix, mode selection |
| unit | unit_* | precompute_indices, fourier1D_multi, get_epsconv, layerMatrix, boundarySMatrix, star2, SMatrix | internal functions for a function-by-function port |

## Loading in Python

```python
from scipy.io import loadmat
inp = loadmat("tests/inputs/rta_grating_TM.mat", squeeze_me=True, struct_as_record=False)
ref = loadmat("tests/reference/rta_grating_TM.mat", squeeze_me=True, struct_as_record=False)
R_ref = ref["out"].R
```

## Comparison notes

* Compare physical observables (R, T, A, complex r, S-matrices, fields), not raw
  eigenvectors: `eig` output (order, phase, normalization) is not unique, so W/V from
  `layerMatrix` / `precompute_indices` will legitimately differ between LAPACK builds.
  For those unit cases check invariants (eigenvalues, W*Lambda^2/W = P*Q) instead.
* Suggested tolerance: rtol ~1e-8 for system cases (tighter where possible).
* `fields_TM_evanescent`: the incident flux is zero for kpar > k0, so the normalized
  `Sz` is Inf/NaN by construction. The Python port reproduces it; in the exit half space
  the numerator is round-off (no flux), so there only "non-finite" is reproducible, not
  the sign (Inf / -Inf / NaN), which depends on BLAS (tests/python/test_fields.py).
* `fourier1D_multi` uses `square()` (Signal Processing Toolbox) and a 400-point
  trapezoidal integral: the Python version must reproduce the same sampling to match
  to high precision (or replace it with the analytic sinc coefficients and accept a
  small, documented difference).
* `get_epsconv` indexes only the first page of `epsTrasf` (`epsTrasf(idx)` with a 2-D
  index); `unit_get_epsconv` freezes this current behavior.

## Known issues in the current engine (found while generating these references)

These references freeze the engine *as it is*, including the issues below. Fix them in
MATLAB first (and regenerate) or fix them in the port and document the difference.

1. **FIXED 2026-10-19 (references regenerated, old ones in `tests/reference_v0`,
   `emerald_cases/reference_v0`).** RTA.m and the Python engine now divide R and T by the
   incident flux `Re(kz)*(|px|^2 (1 + kx^2/|kz|^2) + |py|^2)` (kz in eps_out); R, T, A are NaN
   for an evanescent incident wave. Validated by tests/python/test_physics.py (Airy at oblique
   incidence with eps_in != eps_out, R+T=1 lossless, R=|r|^2, stackFieldsCore Sz to 1e-14).
   Unchanged: rAll, rp0/rs0, fields, Tpn (max change 4e-14). Original description:
   **R and T power normalization off normal incidence (RTA.m).** The source is a unit
   tangential field, but R and T are not divided by the incident power flux:
   reported `R_TM = |r|^2 / cos(theta)` and `R_TE = |r|^2 * cos(theta)` (exact to all
   digits in `rta_angle_sweep`, `rta_hmm_sictac_RT_TE_30`); with eps_out != 1 the factor
   also contains eps (R up to 1.38 in `rta_hmm_substrate_polangle30`). Normal incidence
   is correct (`rta_slab_analytic` matches Airy to ~1e-3, the eps_reg=1e-3 regularization).
   The complex coefficients in `rAll` / `SpecularAmplitudes` are not affected, and the
   independent solver `stackFieldsCore` gives Sz = 1 - |r|^2 and T consistent with the
   corrected values.
2. **Grating TM: RTA vs stackFieldsCore differ by ~3e-3** in 1-R (`fields_TM_grating`).
   Expected: RTA uses the Laurent rule for the full convolution matrix, stackFieldsCore
   the Li inverse rule for epsx; they converge differently with halfnpw.
3. **`examples/agsic/data/SiC_300K.csv`** has Im(eps) < 0 (opposite convention to the
   other CSVs) and no Reststrahlen band (Re eps ~ 8.7 at 0.1 eV).
4. (removed 2026-12-02: both files deleted) `emerald/matlab_engine` contained both `fields_tm.m` and an older `fields_tm.p`:
   MATLAB runs the .p file. Not used by the Python front-end (it calls stackFieldsTM).
6. **FIXED 2026-10-19.** `kpar_from_angle` in multilayer.py: rta_energy / rta_angles /
   ellipsometry use sqrt(eps_out) (incidence medium of RTA.m), fields() uses sqrt(eps_in)
   (incidence medium of stackFieldsCore.m; it used eps_in without the square root).
   Test: tests/python/test_frontend_angle.py. EMERALD reference rta_hmm_substrate_polangle30
   regenerated (old one in emerald_cases/reference_v0). The naming mismatch (incidence half
   space eps_out in RTA/SpecularAmplitudes, eps_in in stackFields*) was removed on 2026-12-07
   (item 13). Original description:
   **Front-end angle refers to the wrong medium when eps_in != eps_out.**
   `Multilayer.rta_energy` / `rta_angles` / `ellipsometry` compute
   `kpar = k0*sqrt(eps_in)*sin(theta)`, but the incidence medium of the engine is eps_out.
   Harmless for eps_in = eps_out (all current examples). Not fixed yet.
7. **FIXED 2026-10-19: eps_z ignored by RTA.m / SpecularAmplitudes.m.** Only eps_x entered the
   mode solver, so uniaxial layers (EMT layers, epsx != epsz CSV or QE materials) were treated
   as isotropic. Now eps_z enters P (Kx*inv(eps_z)*Kx, TM block) in layerMatrix/SMatrix (Laurent
   construction for gratings) in MATLAB and Python. Only rta_anisotropic_ag_sic300K changed
   (T by 3e-3). New field cases fields_TM_aniso_slab / fields_TM_aniso_agsic in build_inputs.m;
   tests/python/test_anisotropy.py (analytic uniaxial slab to 1e-10 incl. hyperbolic media,
   stackFieldsCore Sz to 1e-10, EMT limit).
5. **FIXED 2026-12-02** (`to_matlab_polarization` casts a numeric scalar angle, also numpy
   integers and 0-d arrays, to float; test_unit.py::test_to_matlab_polarization; int 30 through
   both backends matches rta_hmm_substrate_polangle30 to 3e-15). Original description:
   **Integer polarization angle fails** (`functions.to_matlab_polarization`): with
   `params['polarization'] = 30` (int) the value reaches MATLAB as int64 and
   `resolve_polarization` in RTA.m errors out ("Argument must be double or single");
   `30.0` works. `emerald_cases/run_cases.py` casts to float as a workaround.
8. **FIXED 2026-10-19: convention of the r used by thermo.Tpn.** The engine (RTA.m and its
   Python port) works with conj(eps), i.e. exp(+i w t), and returns r_TE(engine) = conj(r_TE),
   r_TM(engine) = -conj(r_TM) with respect to the exp(-i w t) Fresnel coefficients that eqs. 34/37
   of `thermo.transmission_from_r` assume (round-trip phase exp(+2 i kz d)). The evanescent term
   of two engine bodies was right (the conjugations cancel), but the propagating Fabry-Perot term
   had the wrong phase (Drude TaC half space: flux +15% at 50 nm, +37% at 200 nm, +31% at 500 nm)
   and engine r could not be combined with r from other sources (negative transmission).
   `thermo.reflection_coefficients` now converts with `_to_thermo_convention` for both backends,
   so `Tpn` / `RCoeffs` return exp(-i w t) coefficients. Test: tests/python/test_thermo_convention.py
   (1 um TaC film vs Fresnel half space). EMERALD reference tpn_tacsic_RT regenerated: only the
   kx = 0 (propagating) row of K changed, the evanescent rows are unchanged to 1e-8.
   Within a few % of the light line (and at sharp surface poles) the small loss the engine added
   to every medium, including the incidence vacuum (eps - 1e-3 i), shifted the poles: tiny
   negative K could appear there for mixed bodies. The half spaces no longer get it (item 9).
9. **(fixed 2026-11-06) eps_reg on the half spaces.** RTA.m / SpecularAmplitudes.m passed
   eps_in - 1e-3 i and eps_out - 1e-3 i to boundarySMatrix: a lossy incidence medium against the
   lossless incident-flux normalization. R vs Airy (200 nm slab, eps = 4 + 0.3i): 5e-3 at 60 deg,
   1e-2 at 80 deg, 0.3 at 89 deg, R > 1 near grazing (1.38 TM). Now eps_reg acts on the layers
   only: error ~2e-4 at every angle (tests/python/test_physics.py::test_default_eps_reg_large_angles).
   Both engines changed; tests/reference and tests/emerald_cases/reference regenerated. Changes:
   R up to 3.7e-2 (rta_angle_sweep, 85 deg), 2.5e-3 (gratings), <= 1e-4 elsewhere; field cases
   unchanged. Tpn (examples grids): K changes up to ~0.9 only within 1 % of the light line,
   < 3e-3 for kx < 0.9 k0 or kx > 1.1 k0; spectral flux H(w) up to 2-4.5 %, total 1e-4 - 2.4e-3.
10. **(2026-12-02) Energy -> k0 factor unified.** e/(hbar c) = 5067730.716156395 (CODATA, `emerald/constants.py`
   `EV_TO_K0`) in the front-end, thermo, nearfield, snapshots, enginepy and, with the same digits, in RTA.m,
   SpecularAmplitudes.m, stackFields*.m and build_inputs.m (was 5067730.716 in the engines; thermo and nearfield
   used values differing by up to 6e-10). Inputs and references regenerated on the Mac (R2025b): kpar of the inputs
   changed by 3.1e-11 relative (materials bit-identical, read now from tests/emerald_cases/data), engine outputs by
   <= 4.4e-10, EMERALD cases by <= 5e-9 (rta_angle_sweep, 85 deg). Front-end vs engine references now agree to 3e-14
   (2.3e-12 gratings). Old references: tests/reference_v1 (with inputs), tests/emerald_cases/reference_v1.
   The LEGACY band code (bands1D.m, bands2D_*.m) still uses 5067730.
11. **(2026-12-02) Band code (bands2D_main.m / matD.m), frozen by the literal port, fixed in enginepy/bands.py.**
   (a) The TE block of matD.m is `1j*epsconv - Kxn^2` instead of `1j*(epsconv - Kxn^2)`: its eigenvalues are
   sqrt(eps + 1i kx^2/k0^2) instead of sqrt(eps - kx^2/k0^2) (homogeneous medium, checked numerically). The TM block
   is right. (b) sort_vector picks the smallest of the upper half by real part, TM or TE: in bands2D_hmm_P0 the
   picked mode is TE (H_y = 0, so `field` is round-off) at 11 of 21 points, i.e. `atl` there is one of the
   unphysical TE eigenvalues. (c) Only epsB.z of the first two layers is used (isotropic, Laurent rule for eps_z;
   homogeneous layers with epsB = '' make get_epsilon fail: the front-end now fills epsB = epsA for this path).
   (d) k0 = E * 5067730. Multilayer.bands2D(method='corrected', default) solves TM and TE separately for N uniaxial
   layers with Li's rules and EV_TO_K0, and converges to thermo.bloch_kz (TE 1e-8 at Q = 20; TM metal/SiC up to
   80 k0: 6e-4 at Q = 20, 3e-5 at Q = 60, vs 2e-2 / 6e-3 with the Laurent rule of matD).
12. **(fixed 2026-12-03) Ellipsometry convention.** Multilayer.ellipsometry took rho = -rp0/rs0 from the engine
   coefficients, which are in the exp(+i w t) convention (r_TE(engine) = conj(r_TE), r_TM(engine) = -conj(r_TM)):
   rho was conj(rho), so Delta had the opposite sign and <eps> was conjugated (eps2 < 0 for an absorbing sample:
   thick eps = 4 + 1i layer at 65 deg gave 4 - 1.001i, Delta = +67.57 deg; Fresnel: 4 + 1i, -67.54 deg). Now
   engine.to_fresnel_convention (also used by thermo) is applied first. Psi unchanged. EMERALD references
   ellips_hmm_50deg / ellips_hmm_substrate_70deg regenerated (Delta -> -Delta, eps_pseudo -> conj, exactly).
   Test: tests/python/test_frontend_angle.py::test_ellipsometry_vs_fresnel_half_space (ambient 1 and 2.25).
13. **(2026-12-07) One name for the incidence half space.** Front-end `params['eps_in']` is the incidence
   medium (next to the top layers, angle measured in it) and `params['eps_out']` the exit medium in every
   method; before, rta_energy / rta_angles / rta_grid / ellipsometry took the incidence medium from eps_out
   (as RTA.m) and fields() from eps_in (as stackFieldsCore.m). The enginepy functions take `eps_inc, eps_exit`
   in this order. The frozen inputs keep the MATLAB names: `tests/python/refs.py` maps them (RTA /
   SpecularAmplitudes: eps_out -> eps_inc, eps_in -> eps_exit; stackFields*: eps_in -> eps_inc, eps_out ->
   eps_exit). EMERALD case rta_hmm_substrate_polangle30: eps_in / eps_out swapped in cases.yml (same physics,
   references unchanged). Test: test_frontend_angle.py::test_same_params_for_rta_and_fields.
