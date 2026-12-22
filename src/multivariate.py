import jax
import jax.numpy as jnp

from univariate import Callback, _ignore
from jax import grad, hessian
from typing import Callable, NamedTuple

# Function mapping: R^M > R^1
FMx1 = Callable[[jax.Array], jax.Array]
# Function mapping R^M > R ^ MxN
FMxN = Callable[[jax.Array], jax.Array]
# Solver step type
type Solver[S] = Callable[[FMx1, jax.Array, S], tuple[jax.Array, S]]


def solve[S](f: FMx1, x0: jax.Array, step: Solver[S], state: S, tol: float = 1e-5, N: int = 100, callback: Callback = _ignore) -> jax.Array:
    assert N > 0 and tol > 0
    # Seeding x
    x = x0; callback(x)
    # Upper bound on iterations
    for _ in range(N):
        # Taking optimization step
        xn, state = step(f, x, state)
        callback(xn)
        # If tolerence exceeded we return
        if jnp.linalg.norm(xn - x) < tol:
            return xn
        # Update state
        x = xn
    # Return latest found
    return x

def line_search_subproblem(f: FMx1, x: jax.Array, s: jax.Array, c: float = 1e-4, rho: float = 0.5, N: int = 50) -> jax.Array:
    # Backtracking line search: halve alpha until the Armijo sufficient-decrease condition holds
    fx = f(x); slope = grad(f)(x) @ s
    alpha = 1.0
    for _ in range(N):
        # Armijo: f(x + a s) <= f(x) + c a grad f(x)^T s
        if f(x + alpha * s) <= fx + c * alpha * slope: break
        alpha *= rho
    return jnp.asarray(alpha)

def line_search_method(f: FMx1, x: jax.Array, s: jax.Array) -> jax.Array:
    # Default form for a line search method
    return x + line_search_subproblem(f, x, s) * s

# 1. Steepest descent
def steepest_descent(f: FMx1, x0: jax.Array, tol: float = 1e-5, N: int = 100, callback: Callback = _ignore) -> jax.Array:
    # Autodiff the gradient for function f
    g: FMxN = grad(f)
    # The step function for steepest descent
    step: Solver[None] = lambda f, x, _: (line_search_method(f, x, -g(x)), None)
    # Solve problem
    return solve(f, x0, step, None, tol=tol, N=N, callback=callback)

# 2. Newton method
def newton_method(f: FMx1, x0: jax.Array, tol: float = 1e-5, N: int = 100, callback: Callback = _ignore) -> jax.Array:
    # Gradient and hessian
    g: FMxN = grad(f); H: FMxN = hessian(f)
    # Newton step, reset to -g_k when -H^-1 g_k is not a descent direction (H not positive definite)
    def step(f: FMx1, x: jax.Array, _: None) -> tuple[jax.Array, None]:
        gk = g(x)
        sk = -jnp.linalg.inv(H(x)) @ gk
        sk = -gk if sk @ gk >= 0 else sk
        return line_search_method(f, x, sk), None
    # Solve problem
    return solve(f, x0, step, None, tol=tol, N=N, callback=callback)

# 3. Conjugate gradient
class CGState(NamedTuple):
    g: jax.Array # Gradient at k = k-1
    s: jax.Array # Search direction at k = k-1

def conjugate_gradient_PR(f: FMx1, x0: jax.Array, tol: float = 1e-5, N: int = 100, callback: Callback = _ignore) -> jax.Array:
    # Implementation of the conjugate gradient method as proposed by Polak-Ribiere
    g: FMxN = grad(f); g0 = g(x0);     
    # Step for conjugate gradient
    def step(f: FMx1, x: jax.Array, state: CGState) -> tuple[jax.Array, CGState]:
        gkm1, skm1 = state
        # Computing gradient of current direction
        gk = g(x)
        # Beta coefficient
        B = ((gk - gkm1).T @ gk) / (gkm1.T @ gkm1)
        # The search direction is then
        sk = -gk + B * skm1
        # Ensuring we take a descent step - sk should be bounded away from gk
        sk = -gk if sk @ gk >= 0 else sk
        # Return new state
        return line_search_method(f, x, sk), CGState(gk, sk)
    return solve(f, x0, step, CGState(g0, -g0), tol, N, callback)


# 4. Quasi Newton Rank one
class QNState(NamedTuple):
    g: jax.Array
    Q: jax.Array
   
def quasi_newton_r1(f: FMx1, x0: jax.Array, tol: float = 1e-5, N: int = 100, callback: Callback = _ignore) -> jax.Array:
    # Initialise gradient and hessian 
    g: FMxN = grad(f); g0 = g(x0); Q0 = jnp.eye(len(x0)) 
    # Step for rank 1 quasi newton
    def step(f: FMx1, x: jax.Array, state: QNState) -> tuple[jax.Array, QNState]:
        # Computing new gradient
        gk, Qk = state
        # Search direction
        sk = -Qk @ gk
        # Rank one Q can lose positive definiteness, restart from steepest descent
        if sk @ gk >= 0:
            Qk = jnp.eye(len(x)); sk = -gk
        # Computing new x
        xkp1 = line_search_method(f, x, sk)
        # Computing gradient new x
        gkp1 = g(xkp1)
        # We can compute the Hessian update
        delta_k = xkp1 - x; gamma_k = gkp1 - gk;
        # Common factor
        dqy = (delta_k - Qk @ gamma_k)
        # Denominator of the update, skipped when near zero relative to its factors
        denom = dqy @ gamma_k
        skip = abs(denom) <= 1e-8 * jnp.linalg.norm(dqy) * jnp.linalg.norm(gamma_k)
        # Computing new Q, outer product as dqy is 1-D
        Qkp1 = Qk if skip else Qk + jnp.outer(dqy, dqy) / denom
        return xkp1, QNState(gkp1, Qkp1)
    return solve(f, x0, step, QNState(g0, Q0), tol, N, callback)

