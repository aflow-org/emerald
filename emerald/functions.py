# Copyright (C) 2026 AFLOW-EMERALD group
# This file is distributed under the terms of the
# GNU General Public License v3.0 or later. See the file `LICENSE`
# in the root directory of this repository or,
# http://github.com/aflow-org/emerald/LICENCE.
#
# Written by Stefano Campanaro <stefano@campanaro.net>, 2026
# functions.py -- compatibility facade (since 2026-12-02 the code lives in separate modules):
#   config.py         configuration file, optional database connection
#   utils.py          generic helpers (get_alias, casts, run-length encoding, extrema)
#   materials.py      YAML / CSV / QE / refractiveindex.info loaders, layers, prepare_epsilon
#   matlab_bridge.py  lazy MATLAB engine `eng`, to_matlab_polarization
#   plotting.py       plot_field, get_bloch_k, colour cycle, tick formatter
#   remote.py         remote band-job helpers (job id over ssh, database log)
#   constants.py      physical constants (conversion_factor = EV_TO_K0)
# `from emerald.functions import *` (used by notebooks and scripts) keeps giving every name it gave
# before, including numpy / pandas / matplotlib aliases. New code should import from the modules.
import json
import numbers
import os
import re
import subprocess
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import mplcursors
import numpy as np
import pandas as pd
import scipy.constants as cn
import yaml
from matplotlib.ticker import FormatStrFormatter, FuncFormatter
from refractiveindex import RefractiveIndexMaterial
from scipy.interpolate import interp1d
from scipy.io import savemat
from scipy.optimize import curve_fit
from scipy.signal import argrelextrema

from .config import base_dir, config_file, config, USE_DATABASE, conn
from .constants import EV_TO_K0 as conversion_factor, NM as nm, DEG as deg
from .utils import *            # noqa: F401,F403
from .materials import *        # noqa: F401,F403
from .materials import _interp_complex  # noqa: F401
from .matlab_bridge import _LazyMatlabEngine, eng, to_matlab_polarization  # noqa: F401
from .plotting import *         # noqa: F401,F403
from .remote import *           # noqa: F401,F403
