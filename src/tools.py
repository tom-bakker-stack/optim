import jax
from typing import Callable, Iterable

type Univariate = Callable[[jax.Array], jax.Array]


def poly(coeffs: Iterable[float]) -> Univariate:
    # Transformation according to horner's rule - O(n)
    # Parse to list - O(n)
    coeffs = list(coeffs)
    # Input validation
    n = len(coeffs)
    assert n >= 1, "Poly is expected to have at least a single coefficient"
    # Creating the function - O(n)
    str_func = "lambda x:" + "("*(max(0, n-2)) + f"{coeffs[0]}" + ")".join([f"*x+{a}" for a in coeffs[1:]])
    # Compile function
    f = compile(str_func, "<string>", "eval")
    # Allowing for python to use the function as an evaluation
    return eval(f)


# Rosenbrock test function; axis 0 holds coordinates, minimum 0 at (1, ..., 1).
def rosenbrock(x: jax.Array, a: float = 100) -> jax.Array:
    return (a * (x[1:] - x[:-1]**2)**2 + (1 - x[:-1])**2).sum(axis=0)


def is_bracket(a: jax.Array, b: jax.Array, c: jax.Array, fa: jax.Array, fb: jax.Array, fc: jax.Array) -> bool:
    # a < c < b with the middle point no worse than both end points
    return bool(a < c < b and fa >= fc and fb >= fc)
