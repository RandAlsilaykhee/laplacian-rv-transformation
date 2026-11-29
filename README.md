# Function of a Random Variable: Laplacian Input with a Piecewise Transform

Course project for CISE 5210 (Probability, Statistics and Risk Analysis) at Tennessee State University, Spring 2026. The original course version was written in MATLAB; this repository is a Python version of the same work.

The project derives the distribution of the output of a nonlinear system when the input is random, then checks every result with a one-million-sample Monte Carlo simulation in Python.

## Problem

The input $X$ follows the Laplacian (double-exponential) distribution:

$$f_X(x) = \tfrac{1}{2}e^{-|x|}, \quad -\infty < x < \infty$$

It passes through a piecewise function:

$$
Y = g(X) =
\begin{cases}
X, & X \ge 0 \\
2X^2, & X < 0
\end{cases}
$$

Goals:

1. Generate Laplacian samples from uniform random numbers using the inverse-CDF method.
2. Derive the PDF of $Y$ analytically.
3. Derive $E[Y]$ and $\mathrm{Var}(Y)$.
4. Confirm all three with simulation.

## Method

**Inverse-CDF sampling.** Inverting the Laplacian CDF gives

$$
X =
\begin{cases}
\ln(2U), & U < 0.5 \\
-\ln\big(2(1-U)\big), & U \ge 0.5
\end{cases}
\qquad U \sim \mathrm{Uniform}(0,1)
$$

**PDF of Y.** For each $y > 0$, two values of $x$ map to it: $x_1 = y$ from the linear branch and $x_2 = -\sqrt{y/2}$ from the quadratic branch. Summing $f_X(x_i)\,|dx_i/dy|$ over both roots:

$$f_Y(y) = \tfrac{1}{2}e^{-y} + \frac{e^{-\sqrt{y/2}}}{4\sqrt{2y}}, \quad y > 0$$

and $f_Y(y) = 0$ for $y \le 0$. Each term carries probability 1/2, so the density integrates to 1. The second term grows without bound as $y \to 0^+$, but the area under it stays finite.

**Mean and variance.** Using the law of the unconscious statistician (LOTUS) and gamma integrals:

$$E[Y] = \tfrac{1}{2} + 2 = 2.5, \qquad E[Y^2] = 1 + 48 = 49, \qquad \mathrm{Var}(Y) = 49 - 2.5^2 = 42.75$$

## Results

Output of `python main.py` with $N = 10^6$ samples and seed 42:

| Variable | Mean (theory) | Mean (sim) | Variance (theory) | Variance (sim) |
|---|---|---|---|---|
| U | 0.5000 | 0.5000 | 0.0833 | 0.0833 |
| X | 0.0000 | 0.0004 | 2.0000 | 2.0006 |
| Y | 2.5000 | 2.4991 | 42.7500 | 42.9007 |

Numerical integration of $f_Y$ over $[0, \infty)$ gives 1.000000.

The variance of $Y$ converges more slowly than the others because the quadratic branch produces rare, very large values. Its run-to-run spread at this sample size is roughly ±0.6.

![Simulation vs. theory](figures/simulation_results.png)

## How to run

Requirements: Python 3.9 or newer.

```bash
git clone https://github.com/RandAlsilaykhee/laplacian-rv-transformation.git
cd laplacian-rv-transformation
pip install -r requirements.txt
python main.py
```

The script prints simulated vs. theoretical statistics, checks that $f_Y$ integrates to 1, and saves the figure to `figures/simulation_results.png`. The random seed is fixed, so results are reproducible.

## Repository structure

```
.
├── main.py                 Runs the simulation, prints statistics, saves the figure
├── src/
│   └── rv_transform.py     Inverse-CDF sampler, transform, and theoretical PDFs
├── figures/
│   └── simulation_results.png
└── requirements.txt
```

## References

1. H. Stark and J. W. Woods, *Probability, Statistics, and Random Processes for Engineers*, 4th ed. Pearson, 2012.
2. A. Papoulis and S. U. Pillai, *Probability, Random Variables, and Stochastic Processes*, 4th ed. McGraw-Hill, 2002.
