"""Function of a random variable: Laplacian input, piecewise transform.

CISE 5210 - Probability, Statistics and Risk Analysis
Tennessee State University, Spring 2026
Author: Rand Alsilaykhee

Monte Carlo check of the analytical results for
    X ~ Laplacian, f_X(x) = (1/2) exp(-|x|)
    Y = g(X) = X for X >= 0, 2X^2 for X < 0

Pipeline: U ~ Uniform(0,1) -> X (inverse CDF) -> Y = g(X)
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad

from src.rv_transform import laplacian_inverse_cdf, pdf_x, pdf_y, piecewise_transform

N = 1_000_000   # number of samples
SEED = 42       # fixed seed so results are reproducible
FIG_PATH = Path("figures") / "simulation_results.png"


def simulate(n, seed):
    rng = np.random.default_rng(seed)
    u = rng.random(n)
    x = laplacian_inverse_cdf(u)
    y = piecewise_transform(x)
    return u, x, y


def print_statistics(u, x, y):
    theory = {"U": (0.5, 1 / 12), "X": (0.0, 2.0), "Y": (2.5, 42.75)}
    samples = {"U": u, "X": x, "Y": y}

    print(f"{'Var':<4}{'Mean theory':>13}{'Mean sim':>11}{'Var theory':>13}{'Var sim':>11}")
    for name, (m_th, v_th) in theory.items():
        s = samples[name]
        print(f"{name:<4}{m_th:>13.4f}{s.mean():>11.4f}{v_th:>13.4f}{s.var(ddof=1):>11.4f}")


def plot_results(u, x, y, n, path):
    hist_style = dict(histtype="step", color="0.25", linewidth=0.8, label="Simulated")
    curve_style = dict(color="#b31b1b", linewidth=2, label="Theory")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))

    ax = axes[0]
    ax.hist(u, bins=80, density=True, **hist_style)
    ax.plot([0, 1], [1, 1], **curve_style)
    ax.set_ylim(0, 1.3)
    ax.set_title(r"$U \sim \mathrm{Uniform}(0,1)$")
    ax.set_xlabel("u")

    ax = axes[1]
    xs = np.linspace(-6, 6, 1000)
    # Normalize by the full sample size so the clipped range keeps the true density.
    ax.hist(x, bins=np.linspace(-6, 6, 121), weights=np.full(n, 1 / (n * 0.1)), **hist_style)
    ax.plot(xs, pdf_x(xs), **curve_style)
    ax.set_xlim(-6, 6)
    ax.set_title(r"$X \sim$ Laplacian, $f_X(x) = \frac{1}{2}e^{-|x|}$")
    ax.set_xlabel("x")

    ax = axes[2]
    ys = np.linspace(0.005, 8, 2000)   # f_Y is unbounded at y = 0
    ax.hist(y, bins=np.linspace(0, 8, 161), weights=np.full(n, 1 / (n * 0.05)), **hist_style)
    ax.plot(ys, pdf_y(ys), **curve_style)
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 1.5)   # the density spikes near y = 0; cap the axis for readability
    ax.set_title(r"$Y = g(X)$")
    ax.set_xlabel("y")

    for ax in axes:
        ax.set_ylabel("Probability density")
        ax.grid(alpha=0.3)
        ax.legend(frameon=False)

    fig.suptitle(f"Simulation vs. theoretical PDFs (N = {n:,})")
    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150)
    print(f"\nFigure saved to {path}")


def main():
    u, x, y = simulate(N, SEED)

    area, _ = quad(lambda t: pdf_y(np.array([t]))[0], 0, np.inf)
    print(f"Integral of theoretical f_Y(y) over [0, inf): {area:.6f}\n")

    print_statistics(u, x, y)
    plot_results(u, x, y, N, FIG_PATH)


if __name__ == "__main__":
    main()
