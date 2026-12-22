import argparse
import math
import re
import tempfile
import time
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from fplot import figure, palette, plot
import matplotlib.pyplot as plt
from matplotlib.image import imread, imsave
from matplotlib.lines import Line2D
from tqdm import tqdm

from univariate import Callback

# An optimizer takes (f, start, callback) and returns x̂; start is x0, or a bracket (a, b, c) in 1D
type Optimizer = Callable[[Callable[[jax.Array], jax.Array], Any, Callback], jax.Array]

COLORS = [palette["vermillion"], palette["sky"], palette["purple"], palette["orange"]]
MARKERS = [
    dict(marker="o", s=45, facecolors="none", linewidths=1.2),
    dict(marker="x", s=35),
    dict(marker="+", s=60),
    dict(marker="s", s=80, facecolors="none", linewidths=1.0),
]


def _style(i: int) -> tuple[str, dict]:
    # Color and final-point marker of the i-th optimizer; hollow markers take the color on their edge
    c, m = COLORS[i % 4], MARKERS[i % 4]
    return c, m | ({"edgecolors": c} if m.get("facecolors") == "none" else {"color": c})


# A test objective with what the plot and the score need
@dataclass(frozen=True)
class Problem:
    name: str
    tex: str
    f: Callable[[jax.Array], jax.Array]
    starts: list                # x0 per run, or a bracket (a, b, c) for univariate methods
    minima: list                # known minimisers: stars on the plot, and f_min for the score
    window: tuple | None = None  # plot domain; None means a convergence panel instead

    @property
    def f_min(self) -> float:
        return min(float(self.f(jnp.asarray(m, dtype=float))) for m in self.minima)

    @property
    def x_star(self):
        # Global minimiser: the known minimum with the lowest f, the first one on ties
        return min(self.minima, key=lambda m: float(self.f(jnp.asarray(m, dtype=float))))


# One optimizer on one problem from one start
@dataclass(frozen=True)
class Run:
    problem: Problem
    start: Any
    optimizer: str
    path: np.ndarray  # iterates x_0 .. x_K: shape (K+1,) in 1D, (K+1, n) otherwise
    x: np.ndarray
    error: float      # |f(x̂) - f_min|
    seconds: float


# Run one optimizer from one start, recording its iterates through the callback
def evaluate(name: str, optimizer: Optimizer, problem: Problem, start) -> Run:
    path = []
    t = time.perf_counter()
    x = optimizer(problem.f, jnp.asarray(start, dtype=float), lambda xk: path.append(np.asarray(xk)))
    seconds = time.perf_counter() - t
    error = abs(float(problem.f(x)) - problem.f_min)
    return Run(problem, start, name, np.array(path), np.asarray(x), error, seconds)


# Every optimizer on every problem and start, in order
def benchmark(optimizers: dict[str, Optimizer], problems: list[Problem]) -> list[Run]:
    jobs = [(p, start, name, opt) for p in problems for start in p.starts for name, opt in optimizers.items()]
    runs = []
    for p, start, name, opt in (bar := tqdm(jobs, unit="run")):
        bar.set_description(f"{p.name} {start} | {name}")
        r = evaluate(name, opt, p, start)
        bar.write(f"{p.name:<20s} {str(start):<16s} {name:<24s} iters={len(r.path) - 1:4d}  "
                  f"|f - f_min|={r.error:11.4e}  {r.seconds:6.2f}s")
        runs.append(r)
    return runs


# f on its window, with each optimizer's iterates (x_k, f(x_k)) on the curve; axes stay on the window, so a diverging run leaves it
def univariate_panel(problem: Problem, runs: list[Run]):
    fw = np.asarray(problem.f(jnp.linspace(*problem.window, 2000)))
    pad = 0.05 * (fw.max() - fw.min())
    p = plot(problem.f, problem.window).grid()
    p = p.scatter(list(problem.minima), [float(problem.f(jnp.asarray(m))) for m in problem.minima],
                  color=palette["green"], marker="*", s=90, edgecolors="w", linewidths=0.6, zorder=4, label=r"$x^*$")
    for i, r in enumerate(runs):
        c, style = _style(i)
        xs = r.path[np.isfinite(r.path)]
        p = p.line(xs, np.asarray(problem.f(jnp.asarray(xs))), color=c, lw=1.0, marker=".", ms=3, zorder=3)
        inside = bool(np.isfinite(r.x) and problem.window[0] <= r.x <= problem.window[1])
        p = (p.scatter([r.x], [float(problem.f(jnp.asarray(r.x)))], label=r.optimizer, zorder=5, **style) if inside
             else p.line([], [], color=c, label=f"{r.optimizer} (left window)"))
    return p.labels(x=r"$x$", y=r"$f(x)$").xlim(*problem.window).ylim(fw.min() - pad, fw.max() + pad)


# Contours of log(1 + f - f_min) with each optimizer's path; the window grows to the iterates, at most one width each side
def contour_panel(problem: Problem, runs: list[Run]):
    (a, b), (c, d) = problem.window
    pts = np.vstack([r.path for r in runs])
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    lo = np.clip(pts.min(axis=0), [a - (b - a), c - (d - c)], [a, c])
    hi = np.clip(pts.max(axis=0), [b, d], [b + (b - a), d + (d - c)])
    pad = 0.05 * (hi - lo)
    D = ((lo[0] - pad[0], hi[0] + pad[0]), (lo[1] - pad[1], hi[1] + pad[1]))

    f2 = lambda x1, x2: problem.f(jnp.stack([x1, x2]))
    X, Y = np.meshgrid(np.linspace(*D[0], 200), np.linspace(*D[1], 200))
    Z = np.asarray(f2(X, Y)); zmin, zmax = Z.min(), Z.max()
    levels = zmin + np.geomspace(1e-3 * (zmax - zmin), zmax - zmin, 15)

    x0 = runs[0].start
    p = (plot()
        .heatmap(lambda x1, x2: jnp.log1p(f2(x1, x2) - zmin), D, cmap="viridis", cbar_label=r"$\log(1 + f - f_{\min})$")
        .contour(f2, D, levels=levels, colors="w", linewidths=0.6, alpha=0.6)
        .scatter([x0[0]], [x0[1]], color="k", marker="^", s=35, zorder=4, label=r"$x_0$")
        .scatter([m[0] for m in problem.minima], [m[1] for m in problem.minima], color=palette["green"], marker="*",
                 s=90, edgecolors="w", linewidths=0.6, zorder=4, label=r"$x^*$"))
    for i, r in enumerate(runs):
        c, style = _style(i)
        path = r.path[np.all(np.isfinite(r.path), axis=1)]
        converged = bool(np.all(np.isfinite(r.x)))
        p = p.line(path[:, 0], path[:, 1], color=c, lw=1.0, marker=".", ms=3, zorder=3,
                   label=None if converged else f"{r.optimizer} (diverged)")
        if converged:
            p = p.scatter([r.x[0]], [r.x[1]], label=r.optimizer, zorder=5, **style)
    return p.labels(x=r"$x_1$", y=r"$x_2$").xlim(*D[0]).ylim(*D[1])


# Above two dimensions there is no contour, so f(x_k) - f_min per iteration instead
def convergence_panel(problem: Problem, runs: list[Run]):
    p = plot()
    for i, r in enumerate(runs):
        fk = np.array([float(problem.f(jnp.asarray(x))) for x in r.path]) - problem.f_min
        k = np.isfinite(fk)  # a diverged run leaves nan/inf, and values near 1e308 overflow the log axis
        label = r.optimizer if np.all(np.isfinite(r.x)) else f"{r.optimizer} (diverged)"
        p = p.line(np.arange(len(fk))[k], np.clip(fk[k], 1e-20, 1e100), color=_style(i)[0], lw=1.2, marker=".", ms=3,
                   label=label)
    return p.logy().grid().labels(x=r"iteration $k$", y=r"$f(x_k) - f_{\min}$")


def _vec(v, fmt: str = ".4f") -> str:
    # Plain-text vector (a, b), a scalar as is
    v = np.atleast_1d(np.asarray(v, dtype=float))
    s = ", ".join(("nan" if not np.isfinite(x) else f"{x:.3e}" if abs(x) >= 1e4 else f"{x:{fmt}}") for x in v)
    return s if len(v) == 1 else f"({s})"


def _start(start) -> str:
    return ", ".join(f"{float(v):g}" for v in np.atleast_1d(start))


# Runs in blocks of one (problem, start), each block holding every optimizer in order
def group(runs: list[Run]) -> list[list[Run]]:
    k = len({r.optimizer for r in runs})
    return [runs[i:i + k] for i in range(0, len(runs), k)]


# One panel per (problem, start)
def report(groups: list[list[Run]], cols: int = 4, dpi: int = 200):
    panels = []
    for g in groups:
        p = g[0].problem
        if g[0].path.ndim == 1:
            chart = univariate_panel(p, g)
        elif p.window:
            chart = contour_panel(p, g)
        else:
            chart = convergence_panel(p, g)
        title = p.tex + "\n" + rf"{p.name}, start $= ({_start(g[0].start)})$"
        panels.append(chart.title(title).legend(len(panels) == 0))
    rows = math.ceil(len(panels) / cols)
    return figure(*panels).shape(rows, cols).size(6.5 * cols, 6 * rows).dpi(dpi)


# Booktabs-style table, one row per (problem, start): Function | x0 | x* | f* | x̂ and |f(x̂) - f*| per optimizer
def table(groups: list[list[Run]], fs: float = 11):
    names = [r.optimizer for r in groups[0]]
    start = "bracket $(a, b, c)$" if groups[0][0].path.ndim == 1 else "$x_0$"
    head = ["Function", start, "$x^*$", "$f^*$"] + [r"$\hat{x}$", r"$|f(\hat{x}) - f^*|$"] * len(names)
    body = [[g[0].problem.name, _vec(g[0].start, "g"), _vec(g[0].problem.x_star), f"{g[0].problem.f_min:.4g}"]
            + [c for r in g for c in (_vec(r.x), f"{r.error:.2e}")] for g in groups]

    # Column widths in characters; a header counts its visible symbols only, not its LaTeX source
    shown = lambda h: len(re.sub(r"\\hat|[\\${}]", "", h))
    width = [max([shown(head[j])] + [len(row[j]) for row in body]) + 3 for j in range(len(head))]
    for i, n in enumerate(names):  # an optimizer's name spans its two columns, so widen them if it is longer
        j = 4 + 2 * i
        width[j + 1] = max(width[j + 1], len(n) + 3 - width[j])

    cw, rh, margin = 0.6 * fs / 72, 1.9 * fs / 72, 0.3  # char width, row height, margin (inches)
    x = np.concatenate([[margin], margin + np.cumsum(width) * cw])
    W, H = x[-1] + margin, (len(body) + 2) * rh + 2 * margin
    fig = plt.figure(figsize=(W, H))
    put = lambda col, row, t, **kw: fig.text(((x[col] + x[col + 1]) / 2 if col >= 1 else x[0]) / W,
                                            1 - (margin + (row + 0.5) * rh) / H, t, fontsize=fs, va="center",
                                            ha="center" if col >= 1 else "left", **kw)
    rule = lambda row, x0, x1, lw: fig.add_artist(Line2D([x0 / W, x1 / W], [1 - (margin + row * rh) / H] * 2,
                                                         transform=fig.transFigure, color="k", lw=lw))

    for i, n in enumerate(names):
        j = 4 + 2 * i
        fig.text((x[j] + x[j + 2]) / 2 / W, 1 - (margin + 0.5 * rh) / H, n, fontsize=fs, va="center", ha="center",
                 weight="bold")
        rule(1, x[j] + cw, x[j + 2] - cw, 0.6)  # cmidrule under the name
    for j, h in enumerate(head):
        put(j, 1, h, weight="bold")
    for i, row in enumerate(body):
        for j, c in enumerate(row):
            put(j, i + 2, c)
    rule(0, x[0], x[-1], 1.2)
    rule(2, x[0], x[-1], 0.8)
    rule(len(body) + 2, x[0], x[-1], 1.2)
    return fig


# Save the plot grid with the table under it as one image; fplot cannot span a cell, so the pixels are stacked
def save(fig, groups: list[list[Run]], path: str, dpi: int = 200) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        t = table(groups)
        t.savefig(f"{tmp}/table.png", dpi=dpi)
        plt.close(t)
        imgs = [imread(fig.save(f"{tmp}/plots.png")), imread(f"{tmp}/table.png")]
    # Both as RGBA in [0, 1], padded with white to a common width, centred
    imgs = [im if im.shape[2] == 4 else np.dstack([im, np.ones(im.shape[:2])]) for im in imgs]
    w = max(im.shape[1] for im in imgs)
    pad = lambda im: np.pad(im, ((0, 0), ((w - im.shape[1]) // 2, w - im.shape[1] - (w - im.shape[1]) // 2), (0, 0)),
                            constant_values=1.0)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    imsave(path, np.vstack([pad(im) for im in imgs]))
    return path


# CLI shared by the benchmark scripts: pick problems and optimizers by name, then show or save
def cli(optimizers: dict[str, Optimizer], problems: list[Problem], name: str) -> None:
    ap = argparse.ArgumentParser(epilog="problems: " + "; ".join(p.name for p in problems)
                                 + " | optimizers: " + "; ".join(optimizers))
    ap.add_argument("--problems", nargs="*", help="case-insensitive substrings of problem names (default: all)")
    ap.add_argument("--optimizers", nargs="*", help="case-insensitive substrings of optimizer names (default: all)")
    ap.add_argument("--save", nargs="?", const=f"results/{name}.png", metavar="PATH",
                    help=f"save plots and table as one image instead of showing them (default: results/{name}.png)")
    args = ap.parse_args()

    pick = lambda names, keys: [n for n in names if not keys or any(k.lower() in n.lower() for k in keys)]
    chosen = [p for p in problems if p.name in pick([p.name for p in problems], args.problems)]
    opts = {n: optimizers[n] for n in pick(list(optimizers), args.optimizers)}
    assert chosen and opts, "no problem or optimizer matches"

    groups = group(benchmark(opts, chosen))
    if args.save:
        print(save(report(groups), groups, args.save))
    else:
        report(groups).show()
        table(groups)
        plt.show()
