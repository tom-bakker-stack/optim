from typing import Callable, NamedTuple
import math
import jax 
import jax.numpy as jnp
from jax.typing import ArrayLike
from optim.tools import Univariate, is_bracket

# Called with every iterate x_k, including the start; the default does nothing
type Callback = Callable[[jax.Array], None]
_ignore: Callback = lambda x: None


# Golden ratio
w = (3 - math.sqrt(5))/2
phi = float(1 - w)

# Used in quadratic interpolation and golden section search
class _Triplet(NamedTuple):
    a: jax.Array; b: jax.Array; c: jax.Array
    fa: jax.Array; fb: jax.Array; fc: jax.Array

# Used for Brent method
class _Quintuplet(NamedTuple):
    a: jax.Array; b: jax.Array; x: jax.Array; w: jax.Array; v: jax.Array;
    fa: jax.Array; fb: jax.Array; fx: jax.Array; fw: jax.Array; fv: jax.Array

def _is_resolved(a: jax.Array, b: jax.Array, tol: float) -> bool:
    # [a, b] is narrower than tol, or only a few floating-point numbers wide, so no new point fits strictly inside
    return bool((b - a) < tol or (b - a) < 10 * jnp.spacing(jnp.maximum(abs(a), abs(b))))

def golden_section_search_step(f: Univariate, B: _Triplet) -> _Triplet:
    a, b, c, fa, fb, fc = B
    # Ensuring we have a bracket
    assert is_bracket(*B), f"Seed [{a}, {c}, {b}] [{fa}, {fc}, {fb}], must be a bracket!"
    # The point of x we are evaluating
    x = c - w * (c - a) if c >= (a + b)/2 else c + w * (b - c)
    # Rounding can put x on c (or an end point) when [a, b] is a few ulps wide; the callers stop before this happens
    assert a < x < b and x != c, f"[{a}, {b}] is too narrow to place a new point in floating point"
    # Function evaluation
    fx = f(x)
    # Creating new bracket
    if x < c:
        if fx < fc: return _Triplet(a, c, x, fa, fc, fx)
        if fx > fc: return _Triplet(x, b, c, fx, fb, fc)
    elif c < x:
        if fx < fc: return _Triplet(c, b, x, fc, fb, fx)
        if fx > fc: return _Triplet(a, x, c, fa, fx, fc)
    # The edge case where fx = fc, we return bracket (a, x, b)
    # Since is_bracket accepts f(a), f(b) >= f(c), x can become the end point on its side instead
    return _Triplet(x, b, c, fx, fb, fc) if x < c else _Triplet(a, x, c, fa, fx, fc)

def _parabola_vertex(a: jax.Array, b: jax.Array, c: jax.Array, fa: jax.Array, fb: jax.Array, fc: jax.Array) -> jax.Array:
    # Quadratic interpolation computing x
    denom = 2 * ( (b - c) * (fa - fc) - (a - c) * (fb - fc) )
    # If we have a degenerate set of points return inf
    if denom == 0: return jnp.array(jnp.inf)
    # Compute nominator
    nom = ( (b - c)**2 * (fa - fc) - (a - c)**2 * (fb - fc) )
    # Return new x
    return c + nom / denom

def quadratic_interpolation_step(f: Univariate, B: _Triplet) -> _Triplet:
    a, b, c, fa, fb, fc = B
    # Interpolation rule
    x = _parabola_vertex(a, b, c, fa, fb, fc)
    # Push f(x) to inf if x is infinite
    fx = f(x) if x != jnp.inf else jnp.array(jnp.inf)
    return _Triplet(b, c, x, fb, fc, fx)

def golden_section_search(f: Univariate, a: ArrayLike, b: ArrayLike, c: ArrayLike, tol: float = 1e-5, N: int = 100, callback: Callback = _ignore) -> jax.Array:
    # Seeds as jax floats
    a, b, c = (jnp.asarray(v, dtype=float) for v in (a, b, c))
    # Constructing a bracket
    bracket = _Triplet(a, b, c, f(a), f(b), f(c))
    assert is_bracket(*bracket), "Golden section search requires a < c < b, f(a), f(b) >= f(c)"
    callback(bracket.c)
    # Running the algorithm
    for _ in range(N):
        # The golden section search step
        bracket = golden_section_search_step(f, bracket)
        callback(bracket.c)
        # Stopping condition (also stops at floating-point resolution, so the next step never builds a non-bracket)
        if _is_resolved(bracket.a, bracket.b, tol): break
    # Taking best function value found
    return bracket[min([0, 1, 2], key=lambda x: bracket[x + 3])]

def quadratic_interpolation_method(f: Univariate, a: ArrayLike, b: ArrayLike, c: ArrayLike, tol: float = 1e-5, N: int = 1000, callback: Callback = _ignore) -> jax.Array:
    # Seeds as jax floats
    a, b, c = (jnp.asarray(v, dtype=float) for v in (a, b, c))
    # Constructing pair
    assert a < c < b, "Interpolation method requires a < c < b"
    # State we carry through out the interpolation method
    triplet = _Triplet(a, b, c, f(a), f(b), f(c))
    callback(triplet.c)
    # Running the algorithm
    for _ in range(N):
        # The quadratic interpolation step
        triplet = quadratic_interpolation_step(f, triplet)
        callback(triplet.c)
        # Stopping condition
        if abs(triplet.b - triplet.c) < tol: break
    return triplet.c

def newton_method(f: Univariate, x0: ArrayLike, alpha: float = 1, phi: float = 0.9, tol: float = 1e-10, N: int = 1000, callback: Callback = _ignore) -> jax.Array:
    assert N > 0
    assert alpha > 0, "Alpha is required (0, infinite]"
    assert 0 < phi <= 1, "Decay rate must be (0, 1]"
    # First and Second order derivative
    df: Univariate = jax.grad(f); ddf: Univariate = jax.grad(df)
    # Step as per Newton method
    step: Callable[[jax.Array, float], jax.Array] = lambda x, alpha: x - alpha * (df(x)/ddf(x))
    # Initialise variables, x0 as jax float so grad accepts it
    x0 = jnp.asarray(x0, dtype=float); xk, xkp1 = x0, step(x0, alpha)
    callback(xk); callback(xkp1)
    # Running Newton's method
    for _ in range(N):
        # Stopping condition
        if abs(xkp1 - xk) < tol: break
        # Advancing state: the previous xkp1 becomes the current point
        xk = xkp1
        # Reducing step size
        alpha *= phi
        # Newton method step, taken from the now-current xk
        xkp1 = step(xk, alpha)
        callback(xkp1)
    return xkp1

def brent_step(f: Univariate, B: _Quintuplet, force_golden: bool = False) -> _Quintuplet:
    a, b, x, w, v, fa, fb, fx, fw, fv = B
    # Generating trial point z using quadratic interpolation step
    # Only the vertex here; f(z) is evaluated after acceptance, so one evaluation per step
    z = _parabola_vertex(x, w, v, fx, fw, fv)
    # Old values x
    x_old, fx_old = x, fx
    # Testing if z is valid point
    if not force_golden and a < z < b and abs(z - x) < abs(w - v) and z != x:
        fz = f(z)
        # Building new bracket
        if z < x:
            if fz < fx: a, b, x, fa, fb, fx = a, x, z, fa, fx, fz
            else: a, b, x, fa, fb, fx = z, b, x, fz, fb, fx
        elif z > x:
            if fz < fx: a, b, x, fa, fb, fx = x, b, z, fx, fb, fz
            else: a, b, x, fa, fb, fx = a, z, x, fa, fz, fx
    else:
        # New bracket through golden section search step
        a, b, x, fa, fb, fx = golden_section_search_step(f, _Triplet(a, b, x, fa, fb, fx))
    # Updating w and v
    samples = [(a, fa), (b, fb), (x_old, fx_old), (w, fw), (v, fv)]; samples = [i for i in samples if i != (x, fx)]
    w, fw = min(samples, key=lambda xfx: xfx[1]); samples = [i for i in samples if i != (w, fw)]
    v, fv = min(samples, key=lambda xfx: abs(x - xfx[0]))
    # New Quintuplet
    return _Quintuplet(a, b, x, w, v, fa, fb, fx, fw, fv)


def brent(f: Univariate, a: ArrayLike, b: ArrayLike, c: ArrayLike, tol: float = 1e-5, N: int = 1000, callback: Callback = _ignore) -> jax.Array:
    # Seeds as jax floats
    a, b, c = (jnp.asarray(v, dtype=float) for v in (a, b, c))
    # Evaluating functions
    fa = f(a); fb = f(b); fc = f(c);
    # Constructing a bracket
    bracket = _Triplet(a, b, c, fa, fb, fc)
    assert is_bracket(*bracket), "Brent's method requires a < c < b, f(a), f(b) >= f(c)"
    # w is the better end point, v the other one
    (w0, fw0), (v0, fv0) = sorted([(a, fa), (b, fb)], key=lambda p: p[1])
    quintuplet = _Quintuplet(a, b, c, w0, v0, fa, fb, fc, fw0, fv0)
    # bracket widths, for the safeguard
    widths: list[jax.Array] = [b - a]
    callback(quintuplet.x)
    # Running the algorithm
    for _ in range(N):
        # if both of the last two steps failed to shrink [a, b] by a factor phi, force golden section
        force_golden = bool(len(widths) >= 3 and widths[-1] > phi * widths[-2] and widths[-2] > phi * widths[-3])
        # The Brent search step
        quintuplet = brent_step(f, quintuplet, force_golden)
        callback(quintuplet.x)
        # Update widths with bracketing width
        widths.append(quintuplet.b - quintuplet.a)
        # Stopping condition (also stops at floating-point resolution, so a golden step never builds a non-bracket)
        if _is_resolved(quintuplet.a, quintuplet.b, tol): break
    return quintuplet.x


def newton_raphson(f: Univariate, x0: ArrayLike, tol: float = 1e-5, N: int = 1000) -> jax.Array:
    # Gradient initialisation and seeding
    df: Univariate = jax.grad(f); x = jnp.asarray(x0, dtype=float)
    # Step of newton raphson
    step: Univariate = lambda x: x - f(x) / df(x)
    # Solving using newton raphson
    for _ in range(N):
        # Compute step of N.R.
        dx = step(x)
        # Tolerance check
        if abs(dx - x) < tol:
            return dx
        # Update state
        x = dx
    return x
