"""Run the EMERALD-level regression cases (cases.yml) through the public Python API.

Usage (from any directory):
    python tests/emerald_cases/run_cases.py                 # all cases -> reference/
    python tests/emerald_cases/run_cases.py --out /tmp/new  # write elsewhere (to compare)
    python tests/emerald_cases/run_cases.py --only rta_grating_TM fields_TM_hmm

Each case is saved as <out>/<name>.npz: every numeric entry of the returned result
(nested dicts/tuples flattened with '/' in the key) plus '_elapsed' [s].
A summary with versions and timings is written to <out>/run_info.json.
"""
import argparse
import json
import os
import platform
import sys
import time
import types
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
sys.modules.setdefault("psycopg2", types.ModuleType("psycopg2"))   # DB not needed

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import yaml


def axis(spec):
    """number | list | {linspace: [a, b, n]} -> numpy array (or float for scalars)."""
    if isinstance(spec, dict) and "linspace" in spec:
        a, b, n = spec["linspace"]
        return np.linspace(float(a), float(b), int(n))
    if isinstance(spec, (list, tuple)):
        return np.array(spec, dtype=float)
    return float(spec)


def polarization(v):
    """'TM'/'TE'/... stay strings; a list is a Jones vector whose entries may be complex
    strings ("1j"). A plain number (angle in degrees) is cast to float (to_matlab_polarization also does it
    since 2026-12-02; an int used to break RTA.m, tests/README.md issue 5)."""
    if isinstance(v, list):
        return [complex(x) if isinstance(x, str) else x for x in v]
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    return v


def flatten(obj, prefix=""):
    """Collect numeric arrays from nested dicts/tuples/lists into a flat dict."""
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten(v, f"{prefix}{k}/"))
    elif isinstance(obj, (tuple, list)) and not (
            len(obj) > 0 and all(isinstance(x, (int, float, complex, np.number)) for x in obj)):
        for i, v in enumerate(obj):
            out.update(flatten(v, f"{prefix}{i}/"))
    else:
        try:
            a = np.asarray(obj)
        except Exception:
            return out
        if a.dtype.kind in "biufc":
            out[prefix.rstrip("/") or "value"] = a
    return out


def run_case(c, file):
    from emerald.multilayer import Multilayer

    method = c["method"]
    params = dict(c.get("params", {}))
    if "polarization" in params:
        params["polarization"] = polarization(params["polarization"])

    ml = Multilayer(file, c["system"])
    if method == "rta_energy":
        return ml.rta_energy(energy=axis(c["energy"]), params=params,
                             theta=float(c.get("theta", 0)), kx=float(c.get("kx", 0)))
    if method == "rta_angles":
        return ml.rta_angles(axis(c["angles"]), axis(c["energy"]), params=params)
    if method == "ellipsometry":
        return ml.ellipsometry(energy=axis(c["energy"]), params=params,
                               theta=float(c.get("theta", 0)), kx=float(c.get("kx", 0)))
    if method == "fields":
        kx = c.get("kx")
        return ml.fields(axis(c["energy"]), theta=float(c.get("theta", 0)), nx=int(c["nx"]),
                         nz=int(c["nz"]), kx=None if kx is None else float(kx), params=params)
    raise ValueError(f"unknown method {method}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "reference"))
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()

    cfg = yaml.safe_load((HERE / "cases.yml").read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(HERE)                       # 'prepath: data' in the YAML is relative to here

    t0 = time.time()
    import emerald.functions  # noqa: F401  (starts the MATLAB engine once)
    startup = time.time() - t0

    info = {"python": sys.version.split()[0], "numpy": np.__version__,
            "platform": platform.platform(), "engine_startup_s": round(startup, 2), "cases": {}}
    for c in cfg["cases"]:
        if args.only and c["name"] not in args.only:
            continue
        t = time.time()
        try:
            res = run_case(c, cfg["file"])
            el = time.time() - t
            data = flatten(res)
            data["_elapsed"] = np.array(el)
            np.savez(out / f"{c['name']}.npz", **data)
            status = "ok"
        except Exception as e:  # keep going, report at the end
            el, status = time.time() - t, f"ERROR: {type(e).__name__}: {e}"
        info["cases"][c["name"]] = {"status": status, "elapsed_s": round(el, 4)}
        print(f"{c['name']:34s} {c['method']:13s} {el:8.3f} s  {status}", flush=True)

    (out / "run_info.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
