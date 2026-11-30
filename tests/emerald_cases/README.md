# EMERALD-level regression cases

Same physical cases as the engine-level tests (`tests/inputs`), written in EMERALD's
own input format and run through the public Python API, so they test the whole chain
YAML/CSV -> `load_structure_layers` -> `prepare_epsilon` -> engine -> result.

```
emerald_cases/
  systems_tests.yml              structures (predefined materials, prepend/append, grating)
  data/*.csv                     material files (copied from examples/tacsic, examples/agsic)
  cases.yml                      one entry per case: method, system, energy/angle/kx, params
  run_cases.py                   runs the cases -> reference/<name>.npz + run_info.json
  compare_with_engine_refs.py    cross-check against tests/reference (engine-level)
  reference/                     outputs of the current MATLAB-backed EMERALD
```

Run (Python env with matlab.engine, e.g. the `mp` conda env):

```bash
python tests/emerald_cases/run_cases.py                    # regenerate reference/
python tests/emerald_cases/run_cases.py --out /tmp/new     # run, e.g. with the Python backend, and compare
```

Methods covered: `Multilayer.rta_energy`, `rta_angles`, `ellipsometry`, `fields`
(TM only: TE fields are not exposed by the front-end). Band structures are tested at engine level (tests/reference bands*).

Each `.npz` holds every numeric entry of the returned result (nested keys joined with
`/`, e.g. `rAll/rx`, `r/0`) plus `_elapsed` (wall time in s, MATLAB engine already
running; engine start-up time is in `run_info.json`).

Cross-check with the engine-level references (regenerated 2026-12-02): max relative
difference <= 3e-14 (2.3e-12 for gratings), since the front-end and the engine share the
energy -> k0 factor e/(hbar c) (`emerald/constants.py`). Before (5067730.716 in the engine) up to 1e-8
at grazing angles. Previous references: `reference_v1` (2026-11-06); `reference_v0` is in the git history.
