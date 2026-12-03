"""Port of fourier1D_multi.m: numerical Fourier coefficients of a binary grating."""
import numpy as np


def _matlab_linspace(d1, d2, n):
    """MATLAB linspace(d1, d2, n) for d1 != -d2: d1 + (0:n1).*(d2-d1)./n1, ends pinned.

    (numpy.linspace multiplies by a precomputed step instead, which differs in the last bit.)
    """
    n = int(np.floor(n))
    n1 = n - 1
    y = d1 + (np.arange(n) * (d2 - d1)) / n1
    y[0] = d1
    y[-1] = d2
    return y


def _matlab_mod(x, y):
    """MATLAB mod(x, y) for y > 0: x - floor(x./y).*y, snapping x./y to the nearest integer
    when it is within round-off of it (MATLAB documents this compensation)."""
    q = x / y
    n = np.floor(q)
    r = np.round(q)
    near = np.abs(q - r) <= np.spacing(np.abs(r)) 
    n = np.where(near, r, n)
    m = x - n * y
    m = np.where(near, 0.0, m)
    return m


def _square(t, duty):
    """Signal Processing Toolbox square(t, duty): +1 where mod(t, 2*pi) < 2*pi*duty/100, else -1."""
    tmp = _matlab_mod(t, 2 * np.pi)
    w0 = 2 * np.pi * duty / 100
    nodd = tmp < w0
    return 2 * nodd.astype(float) - 1


def fourier1D_multi(eps1, eps2, f, periods, Lambda, halfnpw, steps_fourier):
    """Fourier coefficients c_p = (1/(N*Lambda)) * integral eps(x) exp(+i k p x) dx, p = -P..P.

    eps1 (material A, fraction f), eps2: (steps,) arrays. Returns (steps, 2P+1) complex.
    Reproduces MATLAB exactly: square() sampled on linspace(0, N*Lambda, steps_fourier)
    and integrated with trapz (both ends included, last sample is eps1).
    """
    eps1 = np.atleast_1d(np.asarray(eps1, dtype=complex))
    eps2 = np.atleast_1d(np.asarray(eps2, dtype=complex))
    N = periods
    P = int(halfnpw)
    dutyCycle = f * 100
    k = 2 * np.pi / Lambda
    nl = N * Lambda
    steps = eps1.shape[0]
    result = np.zeros((steps, 2 * P + 1), dtype=complex)
    x = _matlab_linspace(0.0, nl, steps_fourier)
    epsilon_square = _square(2 * np.pi * x / Lambda, dutyCycle)
    dx = np.diff(x)
    for n in range(steps):
        epsilon = eps1[n] + (eps2[n] - eps1[n]) * (epsilon_square + 1) / 2
        integral_values = np.zeros(2 * P + 1, dtype=complex)
        for p in range(-P, P + 1):
            exponential_term = np.exp(1j * float(k) * float(p) * x)
            product_function = epsilon * exponential_term
            # MATLAB trapz(x, y) = diff(x) * (y(1:end-1) + y(2:end)) / 2
            integral_value = dx @ (product_function[:-1] + product_function[1:]) / 2
            integral_values[P + p] = integral_value
        result[n, :] = integral_values / nl
    return result
