# optim

Univariate and multivariate unconstrained optimization in JAX. Gradients and Hessians come from `jax.grad` and `jax.hessian`.

## Algorithms

### Univariate (`src/univariate.py`)

The bracketing methods start from a bracket $(a, b, c)$ with $a < c < b$, $f(c) \le f(a)$ and $f(c) \le f(b)$.

| Function | Step | Note |
|---|---|---|
| `golden_section_search` | new point $c \pm w\,\ell$ in the larger part $\ell$ of the bracket, $w = (3 - \sqrt5)/2$ | bracket shrinks by $\varphi \approx 0.618$ each step; always converges |
| `quadratic_interpolation_method` | vertex of the parabola through the last three points: $x = c + \dfrac{(b-c)^2(f_a-f_c) - (a-c)^2(f_b-f_c)}{2\,[(b-c)(f_a-f_c) - (a-c)(f_b-f_c)]}$ | fast, but keeps no bracket, so it can diverge |
| `newton_method` | $x_{k+1} = x_k - \alpha_k\, f'(x_k) / f''(x_k)$, $\alpha_k = 0.9^k$ | needs no bracket; finds any stationary point |
| `brent` | parabola vertex $z$ through the best three points $x, w, v$ if $a < z < b$ and $\lvert z - x\rvert < \lvert w - v\rvert$, else a golden section step; golden section is forced after two steps that do not shrink the bracket by $\varphi$ | fast like interpolation, safe like golden section |
| `newton_raphson` | $x_{k+1} = x_k - f(x_k) / f'(x_k)$ | root finding, not minimisation |

### Multivariate (`src/multivariate.py`)

Every method steps $x_{k+1} = x_k + \alpha_k s_k$ and stops when $\lVert x_{k+1} - x_k \rVert < \text{tol}$.
The step $\alpha_k$ is the first of $1, \tfrac12, \tfrac14, \dots$ that meets the Armijo condition
$f(x_k + \alpha s_k) \le f(x_k) + 10^{-4}\,\alpha\,\nabla f(x_k)^\top s_k$.

| Function | Search direction $s_k$ |
|---|---|
| `steepest_descent` | $-g_k$, with $g_k = \nabla f(x_k)$ |
| `newton_method` | $-H_k^{-1} g_k$, with $H_k = \nabla^2 f(x_k)$; reset to $-g_k$ if not a descent direction ($H_k$ not positive definite) |
| `conjugate_gradient_PR` | $-g_k + \beta_k s_{k-1}$, $\beta_k = \dfrac{(g_k - g_{k-1})^\top g_k}{g_{k-1}^\top g_{k-1}}$ (Polak–Ribière); reset to $-g_k$ if not a descent direction |
| `quasi_newton_r1` | $-Q_k g_k$, with the rank-one (SR1) update $Q_{k+1} = Q_k + \dfrac{(\delta_k - Q_k\gamma_k)(\delta_k - Q_k\gamma_k)^\top}{(\delta_k - Q_k\gamma_k)^\top \gamma_k}$, $\delta_k = x_{k+1} - x_k$, $\gamma_k = g_{k+1} - g_k$; reset to $Q = I$ if not a descent direction |

### Recording the steps: `callback`

An optimizer returns only the final point.
To keep the history of states, the path the optimizer took, pass a `callback`.
The optimizer calls it with every point $x_0, x_1, \dots, x_k$ it visits, starting with the start point.
The callback does not change the result.

```python
import jax.numpy as jnp
from multivariate import quasi_newton_r1
from tools import rosenbrock

path = []
x = quasi_newton_r1(rosenbrock, jnp.array([-1.2, 1.0]), callback=path.append)
# x    = the minimiser found, about (1, 1)
# path = [x_0, x_1, ..., x], every step on the way
```

The tests use this to draw each optimizer's path in the plots below.
They also turn on 64-bit floats with `jax.config.update("jax_enable_x64", True)`.

## Results

Univariate: five functions, one bracket each.

![univariate](results/univariate.png)

Multivariate: Rosenbrock, Himmelblau, Beale, a 3D Rosenbrock variant and a quartic, $N = 20$ iterations.

![multivariate](results/multivariate.png)

## Install

The library needs Python 3.12 or later and `jax`.
The tests draw their plots with [fplot](https://github.com/tom-bakker-stack/fplot).
`requirements.txt` installs it from GitHub.

```bash
python3.14 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The tests find the code in `src/` by themselves (`tests/__init__.py` adds it to the import path).
To import optim from your own script, run it with `PYTHONPATH=src`, for example `PYTHONPATH=src .venv/bin/python my_script.py`.

## Run the tests

Run the tests as modules from this folder (`-m`). With a plain `python tests/univariate.py`, the script imports itself instead of `src/univariate.py`.

```bash
.venv/bin/python -m tests.univariate                 # open the figures
.venv/bin/python -m tests.univariate --save          # write results/univariate.png
.venv/bin/python -m tests.multivariate --save        # write results/multivariate.png
.venv/bin/python -m tests.multivariate --problems himmel --optimizers newton quasi --save out/h.png
```

`--problems` and `--optimizers` take case-insensitive parts of the names. `-h` lists all names.
