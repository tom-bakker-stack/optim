import jax
# Optimization algorithms require 64bit floating point precision
jax.config.update("jax_enable_x64", True)

from functools import partial

from tools import rosenbrock
from multivariate import steepest_descent, newton_method, conjugate_gradient_PR, quasi_newton_r1
from .validation import Problem, cli

N = 20

OPTIMIZERS = {
    "Steepest descent": lambda f, x0, cb: steepest_descent(f, x0, N=N, callback=cb),
    "Newton method": lambda f, x0, cb: newton_method(f, x0, N=N, callback=cb),
    "Conjugate gradient": lambda f, x0, cb: conjugate_gradient_PR(f, x0, N=N, callback=cb),
    "Quasi Newton": lambda f, x0, cb: quasi_newton_r1(f, x0, N=N, callback=cb),
}

himmelblau = lambda x: (x[0]**2 + x[1] - 11)**2 + (x[0] + x[1]**2 - 7)**2
beale = lambda x: (1.5 - x[0]*(1 - x[1]))**2 + (2.25 - x[0]*(1 - x[1]**2))**2 + (2.625 - x[0]*(1 - x[1]**3))**2
rosenbrock3 = lambda x: 100*(x[1] - x[0]**2)**2 + 10*(x[2] - x[1]**2)**2 + (1 - x[0])**2 + (1 - x[1])**2
quartic = lambda x: 0.5*x[0]**4 - 3*x[0]**3 + x[0]*x[1] + 1.5*x[1]**2 - x[1]

PROBLEMS = [
    Problem("Rosenbrock, a = 1", r"$f(x) = (x_2 - x_1^2)^2 + (1 - x_1)^2$", partial(rosenbrock, a=1),
            [(3.0, 2.0)], [(1.0, 1.0)], ((-1.5, 3.5), (-1.0, 10.0))),
    Problem("Rosenbrock, a = 100", r"$f(x) = 100(x_2 - x_1^2)^2 + (1 - x_1)^2$", rosenbrock,
            [(3.0, 2.0)], [(1.0, 1.0)], ((-1.5, 3.5), (-1.0, 10.0))),
    Problem("Himmelblau", r"$f(x) = (x_1^2 + x_2 - 11)^2 + (x_1 + x_2^2 - 7)^2$", himmelblau,
            [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)],
            [(3.0, 2.0), (-2.805118, 3.131312), (-3.779310, -3.283186), (3.584428, -1.848126)], ((-5.0, 5.0), (-5.0, 5.0))),
    Problem("Beale", r"$f(x) = \sum_{i=1}^{3} (c_i - x_1(1 - x_2^i))^2,\ c = (1.5, 2.25, 2.625)$", beale,
            [(0.0, 0.0), (1.0, 1.0), (0.0, 2.0)], [(3.0, 0.5)], ((-1.0, 4.5), (-1.5, 2.5))),
    Problem("Rosenbrock-3", r"$f(x) = 100(x_2 - x_1^2)^2 + 10(x_3 - x_2^2)^2 + (1 - x_1)^2 + (1 - x_2)^2$", rosenbrock3,
            [(1.1, 1.2, 1.3)], [(1.0, 1.0, 1.0)]),
    Problem("Quartic", r"$f(x) = \frac{1}{2}x_1^4 - 3x_1^3 + x_1x_2 + \frac{3}{2}x_2^2 - x_2$", quartic,
            [(1.0, -1.0)], [(4.528676, -1.176225), (-0.206713, 0.402238)], ((-1.5, 5.5), (-2.5, 1.5))),
]

if __name__ == "__main__":
    cli(OPTIMIZERS, PROBLEMS, "multivariate")
