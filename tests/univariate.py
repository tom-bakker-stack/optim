import jax
# Optimization algorithms require 64bit floating point precision
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp

from tools import poly
from univariate import golden_section_search, newton_method, quadratic_interpolation_method, brent
from .validation import Problem, cli

# Start is a bracket (a, b, c): a < c < b, f(c) < f(a), f(c) < f(b); Newton starts from c
OPTIMIZERS = {
    "Golden section search": lambda f, B, cb: golden_section_search(f, *B, callback=cb),
    "Newton method": lambda f, B, cb: newton_method(f, B[2], callback=cb),
    "Quadratic interpolation": lambda f, B, cb: quadratic_interpolation_method(f, *B, callback=cb),
    "Brent": lambda f, B, cb: brent(f, *B, callback=cb),
}

# Minima: the minimiser inside each bracket, from a 2e6-point grid
# Brackets span most of the basin of x*, with c on the far side where f''(c) > 0, so Newton starts away from x*
PROBLEMS = [
    Problem("f1", r"$f_1(x) = x^5 - 4x^4 + 2x^3 + 7x^2 - 6x$", poly([1, -4, 2, 7, -6, 0]),
            [(-0.7, 1.35, -0.1)], [0.427627], (-1, 3)),
    Problem("f2", r"$f_2(x) = x^5 - 4x^4 + x^3 + 6x^2 + 2x$", poly([1, -4, 1, 6, 2, 0]),
            [(1.55, 2.95, 2.15)], [2.585946], (-1, 3)),
    Problem("f3", r"$f_3(x) = \dfrac{11x^2 - 10x + 21}{x^2 + 1}$", lambda x: (11 * x**2 - 10 * x + 21) / (x**2 + 1),
            [(0.0, 9.0, 3.7)], [2.414212], (-10, 10)),
    Problem("f4", r"$f_4(x) = e^x \sin(2\pi x) + x$", lambda x: jnp.exp(x) * jnp.sin(2 * jnp.pi * x) + x,
            [(0.35, 0.97, 0.56)], [0.763451], (-1, 1)),
    Problem("f5", r"$f_5(x) = \dfrac{2}{x + 1} + e^x + \sin(2\pi x)$",
            lambda x: 2 / (x + 1) + jnp.exp(x) + jnp.sin(2 * jnp.pi * x), [(0.3, 1.25, 1.0)], [0.715155], (0, 2)),
]

if __name__ == "__main__":
    cli(OPTIMIZERS, PROBLEMS, "univariate")
