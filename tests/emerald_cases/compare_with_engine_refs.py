"""Cross-check: EMERALD-level results (reference/*.npz) vs engine-level MATLAB
references (tests/reference/*.mat) for the cases that exist in both."""
from pathlib import Path
import numpy as np
from scipy.io import loadmat

HERE = Path(__file__).resolve().parent
ENG = HERE.parent / "reference"
pairs = {  # npz key -> engine output field
    "rta_hmm_tacsic_RT_TM_normal": [("R", "R"), ("T", "T")],
    "rta_hmm_tacsic_HT_unpol_45": [("R", "R"), ("T", "T")],
    "rta_hmm_sictac_RT_TE_30": [("R", "R"), ("T", "T")],
    "rta_hmm_substrate_polangle30": [("R", "R"), ("T", "T")],
    "rta_hmm_jones": [("R", "R"), ("T", "T")],
    "rta_anisotropic_ag_sic300K": [("R", "R"), ("T", "T")],
    "rta_angle_sweep": [("R", "R"), ("T", "T")],
    "rta_grating_TM": [("R", "R"), ("T", "T")],
    "rta_grating_unpol": [("R", "R"), ("T", "T")],
    "rta_slab_analytic": [("R", "R"), ("T", "T")],
    "fields_TM_hmm": [("Sz", "Sz")],
    "fields_TM_grating": [("Sz", "Sz")],
}
# Expected differences: the engine-level input of this case stores kpar = k0*sin(20 deg)
# (old front-end convention, angle in the exit medium = 1); since 2026-10-19 the front-end puts
# the angle in the incidence medium (2.25; params eps_in since 2026-12-07), so the two cases are
# different physics.
EXPECTED_DIFF = {"rta_hmm_substrate_polangle30": "different kpar (front-end angle fix)"}
for name, keys in pairs.items():
    a = np.load(HERE / "reference" / f"{name}.npz")
    b = loadmat(ENG / f"{name}.mat", squeeze_me=True, struct_as_record=False)["out"]
    errs = []
    for ka, kb in keys:
        x, y = np.ravel(a[ka]), np.ravel(getattr(b, kb))
        errs.append(f"{ka}: {np.max(np.abs(x - y)) / max(np.max(np.abs(y)), 1e-300):.1e}")
    note = f"  (expected: {EXPECTED_DIFF[name]})" if name in EXPECTED_DIFF else ""
    print(f"{name:32s} max rel diff  " + "  ".join(errs) + note)
