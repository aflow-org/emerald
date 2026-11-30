# Copyright (C) 2026 AFLOW-EMERALD group
# This file is distributed under the terms of the
# GNU General Public License v3.0 or later. See the file `LICENSE`
# in the root directory of this repository or,
# http://github.com/aflow-org/emerald/LICENCE.
#
# Written by Stefano Campanaro <stefano@campanaro.net>, 2026
# utils.py -- small generic helpers: casts, key aliases (English / original Italian YAML keywords),
# run-length encoding, local extrema.
import numpy as np
import pandas as pd
from scipy.signal import argrelextrema


def vector(x):
    """Cast x to a complex numpy array."""
    return np.array(x).astype(complex)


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
