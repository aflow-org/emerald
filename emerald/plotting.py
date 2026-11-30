# Copyright (C) 2026 AFLOW-EMERALD group
# This file is distributed under the terms of the
# GNU General Public License v3.0 or later. See the file `LICENSE`
# in the root directory of this repository or,
# http://github.com/aflow-org/emerald/LICENCE.
#
# Written by Stefano Campanaro <stefano@campanaro.net>, 2026
# plotting.py -- plots of field maps and spectra, the colour cycle set at import (as before), and the
# plane-wave fit of field maps (get_bloch_k).
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from matplotlib.ticker import FormatStrFormatter, FuncFormatter
from scipy.optimize import curve_fit

from .utils import find_maxima

colors = [
    "#1f77b4",  # blue
    "#d62728",  # red
    "#2ca02c",  # green
    "#9467bd",  # purple
    "#ff7f0e",  # orange
    "#17becf"  # cyan
]
plt.rcParams['axes.prop_cycle'] = plt.cycler(color=colors)


def my_formatter(x, pos=1):
    """Format tick values as '0' or a fixed one-decimal string, for matplotlib axis formatters."""
    if x == 0:
        return str(0)
    else:
        return str(f"{x:.1f}")


def planewave(x, k, a, phi0):
    """Sinusoidal plane-wave model a*sin(k*x + phi0), used to fit the Bloch wavevector."""
    return a * np.sin(k * x + phi0)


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


formatter = FuncFormatter(my_formatter)
