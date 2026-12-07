# Tests of the Python engine (`../../emerald/enginepy`)

```bash
pip install -e ".[test]"                                    # pytest, pyflakes, threadpoolctl
.venv/bin/python -m pytest tests/python                       # unit + system + parallel tests
.venv/bin/python tests/python/deviation_report.py [--matlab-local DIR]
.venv/bin/python tests/python/benchmark_engine.py [--scaling] [--matlab-local DIR]
EMERALD_BACKEND=python .venv/bin/python tests/emerald_cases/run_cases.py --out /tmp/py
.venv/bin/python tests/python/compare_emerald_cases.py /tmp/py   # vs tests/emerald_cases/reference
```

CI: `.github/workflows/tests.yml` runs pyflakes and these tests on every push. The MATLAB engine was removed
on 2026-12-03: `--matlab-local DIR` of the report / benchmark only reads outputs saved earlier.

| file | content |
|---|---|
| `refs.py` | loads `tests/inputs` + `tests/reference` .mat files as the Python structures the front-end hands to the engine (materials dict, layer lists of dicts); deviation metrics |
| `system_metrics.py` | runs a system case through `enginepy`, computes deviations (shared by tests, report, benchmark) |
| `test_unit.py` | one test per ported function vs `unit_*.mat` (+ small self-checks for getG, getf, join/split, lookup_epsilon, resolve_polarization) |
| `test_system.py` | every `rta_*` / `spec_*` case: R, T, A, signs, rAll (rx, ry, rz, kx), rp0, rs0, Kxn0; output shapes; slab vs Airy |
| `test_physics.py` | R/T normalization vs Airy (oblique, eps_inc != eps_exit), R+T=1 lossless, R=|r|^2, stackFieldsCore Sz, NaN for evanescent incidence |
| `test_fast.py` | fast engine (`method='fast'`, default) vs literal port on extra configurations (grating in the repeated cell / bottom, empty stacks, 37 periods, evanescent kpar); star product and period doubling; literal port still vs MATLAB |
| `test_frontend_angle.py` | front-end angle convention through Multilayer (python backend): rta_energy / rta_angles vs Airy with eps_in != eps_out, total internal reflection, ellipsometry theta0, same params for rta_angles and fields |
| `test_anisotropy.py` | uniaxial layers: analytic slab (dielectric, hyperbolic I/II, evanescent kx) to 1e-10, TE independent of eps_z, stackFieldsCore Sz (fields_TM_aniso_*) to 1e-10, EMT limit of thin multilayers |
| `test_bloch.py` | emerald/bloch.py: bloch_half_trace vs eq. 6 of Biehs 2013 (p, s), transfer-matrix invariants, EMT limit, bloch_kz branch, hyperbolic_bands vs Multilayer.emt_epsilon (moved from test_thermo_modes.py) |
| `test_fields.py` | field solver (stackFieldsCore / TM / TE): all 6 `fields_*` cases vs MATLAB (norm-relative and max pointwise, 1e-8), evanescent Sz Inf pattern, Sz = 1 - R and T vs RTA (also eps_inc != eps_exit), tangential continuity at interfaces, flux conservation in a lossless grating, local functions, adapter |
| `test_bands.py` | band code: literal port (matD, sort_vector incl. stable ties, get_epsilon interpolation / extrapolation, bands2D_main atl / G / phase-aligned H_y where the picked mode is TM, bands1D energies and pbn) vs MATLAB to 1e-8; corrected solver `enginepy/bands.py` vs `thermo.bloch_kz` (exact Fourier coefficients, TE, TM convergence with Q, uniaxial hyperbolic layer, 3-layer cell, branch Im >= 0 / first zone, field, n_jobs) |
| `test_parallel.py` | `n_jobs > 1` and `rta_grid` give bit-identical results to the serial calls |
| `deviation_report.py` | table case -> quantity -> deviation (optionally vs MATLAB run on this machine) |
| `benchmark_engine.py` | Python time per case (rta_, spec_, fields_; 1 BLAS thread / default) vs MATLAB `elapsed`; `--scaling`: n_jobs scaling |
| `compare_emerald_cases.py` | compares two directories written by `tests/emerald_cases/run_cases.py` |

## Tolerance and metrics

Target 1e-8 relative, never loosened. Metrics (see `system_metrics.METRIC`):
* spectra (R, T, A, signs, kx, rp0, rs0, Kxn0): elementwise relative deviation;
* per-order amplitudes rx, ry, rz (Nw x Nh [x Npol]): max |d| over orders divided by the largest
  |r| over orders at the same energy point and polarization. Weak diffraction orders (|r| ~ 1e-6
  of the specular one) carry an absolute round-off of ~1e-14 like every other order, which is
  up to 3e-8 *of their own value* (grating cases; reported as "elementwise" in the report);
* unit tests: max |d| / max |ref| over the array; eigen-decompositions (layerMatrix,
  precompute_indices) through invariants: eigenvalues, W Lam^2 W^-1 = P Q, W Lam W^-1 and V W^-1.

## MATLAB behaviour reproduced by the port

Numerics / language:
1. `eig` takes the Hermitian path when P*Q is exactly Hermitian (real diagonal gap matrix):
   ascending eigenvalues, permutation-matrix W. `layerMatrix` uses `numpy.linalg.eigh` then, so
   even the S-matrices (which live in the Wg basis) match MATLAB directly.
2. `sqrt` of a negative real gives `+i*sqrt(|x|)`: values are made complex (imag = +0) first
   (layerMatrix eigenvalues, Kzr / Kzt in RTA).
3. `expm` of the diagonal matrix `-Lambda*k0*D` is `diag(exp(diag))` (MATLAB special-cases diagonals).
4. `A\B`, `B/A` are solves (`numpy.linalg.solve`), never explicit inverses; `Q*W/Lambda` is a
   column division (a zero eigenvalue gives Inf/NaN as in MATLAB, not an exception); `star2`
   keeps MATLAB's `pageinv` (explicit inverse).
5. `linspace(0, L, 400)` = `(0:n1).*L./n1` (multiply, then divide; ends pinned) - numpy's
   `linspace` differs in the last bit.
6. `square(t, duty)` = `+1` where `mod(t, 2*pi) < 2*pi*duty/100`; the last sample (x = Lambda,
   t = 2*pi exactly) gives mod = 0, i.e. material A. 400 samples, both ends, `trapz`.
   Fourier coefficients use `exp(+i k p x)`.
7. `get_epsconv` reads only the first page of `epsTrasf` (2-D `sub2ind`).
8. Harmonic order `meshgrid(-P:P, -Q:Q)` flattened column-major; `Pn`, `Qn` stay 1-based.
9. `getf` tests for the field `'fg'` whatever field is requested.
10. Output shapes: R, T (Nw,1), A (Nw, max(N,1)) with only the last column filled, signs (1,Nw),
    rAll.rx/ry/rz (Nw,Nh,Npol) with the trailing singleton dropped, SGlobal of the last energy
    point only. Through `emerald/engine.py` 1x1 results become Python scalars, as with matlab.engine.
11. `lookup_epsilon` index `j` is 0-based in Python (1-based in MATLAB).

Physics / conventions (frozen, NOT fixed - see tests/README.md):
12. `conj(eps) - 1i*eps_reg` with `eps_reg = 1e-3` for the layers; `eps_inc/eps_exit - 1i*eps_reg`
    without `conj` for the half spaces.
13. `kpar == 0` replaced by `1e-9*k0`; `k0 = energy * 5067730.716156395` (e/(hbar c), hard-coded in MATLAB; `constants.EV_TO_K0` in Python; 5067730.716 before 2026-12-02).
14. Incidence side = "R" port, exit side = "T" port. RTA.m / SpecularAmplitudes.m call them `eps_out`, `eps_in`;
    enginepy takes `eps_inc, eps_exit` (since 2026-12-07; refs.py translates the frozen inputs).
15. (fixed in both engines, 2026-10-19) R/T normalized by the incident flux; NaN for evanescent
    incidence. `eps_reg` is a Python-only keyword of RTA (default 1e-3) for lossless tests.
16. (fixed in both engines, 2026-10-19) eps_z enters the TM block (was: only epsx used).
17. Grating layers: Laurent rule, 400-point numerical Fourier integral.

Python-only differences (deliberate): `n_jobs` keyword for process parallelism;
`rta_grid` helper for (kx, energy) grids.
