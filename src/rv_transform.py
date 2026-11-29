"""Sampling and theoretical densities for a Laplacian input
passed through the piecewise transform Y = g(X)."""

import numpy as np


def laplacian_inverse_cdf(u):
    """Map Uniform(0,1) samples to Laplacian samples, f_X(x) = (1/2) exp(-|x|).

    The Laplacian CDF is
        F_X(x) = (1/2) e^x          for x <  0
               = 1 - (1/2) e^(-x)   for x >= 0
    Solving u = F_X(x) for x gives
        x =  ln(2u)          if u <  0.5
        x = -ln(2(1 - u))    if u >= 0.5
    """
    u = np.asarray(u, dtype=float)
    x = np.empty_like(u)
    low = u < 0.5
    x[low] = np.log(2 * u[low])
    x[~low] = -np.log(2 * (1 - u[~low]))
    return x


def piecewise_transform(x):
    """Apply Y = g(X): Y = X for X >= 0, Y = 2X^2 for X < 0. Y is always >= 0."""
    x = np.asarray(x, dtype=float)
    return np.where(x >= 0, x, 2 * x**2)


def pdf_x(x):
    """Laplacian density f_X(x) = (1/2) exp(-|x|)."""
    return 0.5 * np.exp(-np.abs(x))


def pdf_y(y):
    """Theoretical density of Y = g(X).

    For each y > 0 there are two roots of g(x) = y:
      Region 1 (x >= 0): x1 = y,            |dx1/dy| = 1
          contribution: (1/2) e^(-y)
      Region 2 (x <  0): x2 = -sqrt(y/2),   |dx2/dy| = 1 / (2 sqrt(2y))
          contribution: e^(-sqrt(y/2)) / (4 sqrt(2y))

    f_Y(y) = (1/2) e^(-y) + e^(-sqrt(y/2)) / (4 sqrt(2y))  for y > 0, else 0.
    Each region carries probability 1/2, so f_Y integrates to 1.
    """
    y = np.asarray(y, dtype=float)
    f = np.zeros_like(y)
    pos = y > 0
    yp = y[pos]
    f[pos] = 0.5 * np.exp(-yp) + np.exp(-np.sqrt(yp / 2)) / (4 * np.sqrt(2 * yp))
    return f
