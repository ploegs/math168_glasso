"""
Timing benchmarks for Witten, Friedman & Simon (2011), "New Insights and Faster
Computations for the Graphical Lasso".

Three studies (all on synthetic data, all methods give the same Theta):

  1. PAPER  -- reproduces the paper's timing study (Section 4, Tables 1-3):
               the three simulations, n = 20, sparsity levels 20/50/90%, and four methods:
               full glasso (no screening), Algorithm 1, Algorithm 2, Meinshausen-Buhlmann.
  2. SWEEP  -- one p, lam swept from "nothing unconnected" to "95% unconnected":
               how the speedup grows with sparsity, next to the paper's predicted
               speedup (p / (p - q))^3.                                   (not in the paper)
  3. SCALING -- time vs p in the worst case (nothing unconnected) and a best case
               (90% unconnected): screening never improves the worst case.  (not in the paper)

Each study runs with both versions of the reference solver in glasso_reference.py (by default):
  method="paper" -- Friedman et al.'s algorithm as written. Its cost per sweep barely
                    depends on how sparse the answer is, like the paper's baseline.
  method="fast"  -- same answer, but skips zero coefficients, so the full solve itself gets
                    cheap when the answer is sparse. Comparing the two shows how much of the
                    paper's speedup depends on the baseline solver.

Paper's setup, followed in study 1:
  * X: n = 20 rows from N(0, Sigma); S = X^T X / n, with Sigma one of
      Simulation 1: Sigma = I
      Simulation 2: one (p/2) x (p/2) block with off-diagonals 0.5, diagonal 1, rest 0
      Simulation 3: all off-diagonals 0.5, diagonal 1
  * p = 500, 1000, 2000 and 20 replicates with --paper (many hours); smaller by default.
  * lam chosen so a given fraction of nodes is completely unconnected. By Corollary 1,
    node i is unconnected iff lam >= max_{i' != i} |S_ii'|, so lam is read off directly.
  * Results reported as mean (standard error) in seconds.

Note on standardizing: the paper writes S = X^T X / n without saying whether X's columns
were standardized. Its results only come out with standardized columns: with raw X^T X / n
and n = 20, the connected nodes merge into one giant block and Algorithm 2 can never beat
Algorithm 1, unlike the paper's Tables 1-2. So columns are standardized by default (S is
the sample correlation matrix); --raw uses X^T X / n on the raw draws.

--method team times the team's original glasso (glasso.py) instead, once it is filled in. The
solver-effect comparison needs the two reference versions, so it is only drawn with --method both.

Usage (needs the other files of this folder alongside it, and numba):
    python bench_glasso.py --quick                 # everything, small sizes, ~30 s
    python bench_glasso.py                         # everything, default sizes, ~2-3 min
    python bench_glasso.py --study paper           # only the paper's tables
    python bench_glasso.py --study sweep --method fast
    python bench_glasso.py --paper --study paper   # the paper's sizes (many hours)

    from bench_glasso import time_on
    time_on(S)                                     # four-way comparison on your own S
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd

try:                                         # imported as part of the glasso_implementation package
    from .glasso_alg1 import algorithm1, glasso_solve
    from .glasso_alg2 import algorithm2, components
    from .glasso_reference import mb_approx, HAVE_NUMBA
except ImportError:                          # run as a script from this folder
    from glasso_alg1 import algorithm1, glasso_solve
    from glasso_alg2 import algorithm2, components
    from glasso_reference import mb_approx, HAVE_NUMBA

SIMS = {1: "Simulation 1", 2: "Simulation 2", 3: "Simulation 3"}
METHODS = ["full", "alg1", "alg2", "MB"]          # the four methods in the paper's tables
LABELS = {
    "full": "Full glasso, no screening (paper: v1.4)",
    "alg1": "Algorithm 1 (paper: v1.6)",
    "alg2": "Algorithm 2 (paper: v1.7)",
    "MB": "MB approximation",
}


# =========================================================================== #
# Data, as in the paper's Section 4
# =========================================================================== #
def simulate_X(n, p, sim, rng, rho=0.5):
    """
    n rows from N(0, Sigma) for the paper's Simulation 1, 2 or 3.
    A shared N(0,1) factor with loading sqrt(rho), plus independent noise with variance
    1 - rho, gives exactly Sigma_ii = 1 and Sigma_ij = rho inside the correlated block.
    """
    Z = rng.standard_normal((n, p))                   # independent N(0,1) noise
    if sim == 1:                                      # Simulation 1: Sigma = I
        return Z
    m = p // 2 if sim == 2 else p                     # Sim 2: first p/2 variables; Sim 3: all
    f = rng.standard_normal((n, 1))                   # the shared factor
    Z[:, :m] = np.sqrt(rho) * f + np.sqrt(1 - rho) * Z[:, :m]
    return Z


def paper_S(X, standardize=True):
    """S = X^T X / n (the paper's definition), optionally on standardized columns (see docstring)."""
    if standardize:
        X = (X - X.mean(0)) / X.std(0)                # center and scale each column
    return X.T @ X / X.shape[0]


def lam_for_level(S, level):
    """
    Smallest lam at which a fraction >= level of nodes is completely unconnected.
    level = 0: just below every node's threshold, so nothing is unconnected (the worst case).
    """
    A = np.abs(S)
    np.fill_diagonal(A, 0.0)
    m = np.sort(A.max(axis=1))                        # node i's threshold: max_{i'!=i} |S_ii'|
    if level <= 0:
        return 0.999 * m[0]
    return float(m[int(np.ceil(level * len(m))) - 1])


def structure(S, lam):
    """q = number of unconnected nodes, and the sizes of the other blocks (largest first)."""
    _, labels = components(S, lam)
    sizes = np.bincount(labels)
    return int((sizes == 1).sum()), sorted(sizes[sizes > 1].tolist(), reverse=True)


# =========================================================================== #
# Timing helpers
# =========================================================================== #
def _timed(f, *a, **kw):
    """Run f once; return (seconds, result)."""
    t = time.perf_counter()
    out = f(*a, **kw)
    return time.perf_counter() - t, out


def time_methods(S, lam, method="paper", with_mb=True):
    """
    Seconds for each method at this lam, plus the largest |Theta difference| vs the full solve.
    method = which original glasso: "paper"/"fast" (glasso_reference.py) or "team" (glasso.py).
    """
    t_full, T_full = _timed(glasso_solve, S, lam, solver=method)
    t_a1, (T_a1, _) = _timed(algorithm1, S, lam, solver=method)
    t_a2, (T_a2, _) = _timed(algorithm2, S, lam, solver=method)
    times = {"full": t_full, "alg1": t_a1, "alg2": t_a2}
    if with_mb:                                       # MB comes from the reference file
        mb_version = method if method in ("paper", "fast") else "paper"
        times["MB"], _ = _timed(mb_approx, S, lam, method=mb_version)
    diff = max(np.abs(T_a1 - T_full).max(), np.abs(T_a2 - T_full).max())   # should be ~0
    return times, diff


# =========================================================================== #
# Study 1: the paper's Tables 1-3
# =========================================================================== #
def run_paper(sizes=(250, 500), levels=(0.2, 0.5, 0.9), sims=(1, 2, 3), replicates=3, n=20,
              method="paper", seed=0, standardize=True, verbose=True):
    """One row per (p, level, simulation, replicate, method), with the time in seconds."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in sizes:
        for level in levels:
            for sim in sims:
                for r in range(replicates):           # fresh data for every replicate
                    S = paper_S(simulate_X(n, p, sim, rng), standardize)
                    lam = lam_for_level(S, level)
                    times, diff = time_methods(S, lam, method)
                    for m in METHODS:
                        rows.append(dict(p=p, level=level, sim=sim, rep=r, method=m,
                                         seconds=times[m], lam=lam, max_diff=diff))
                if verbose:                           # progress line: mean time per method
                    d = pd.DataFrame(rows)
                    d = d[(d.p == p) & (d.level == level) & (d.sim == sim)].groupby("method").seconds.mean()
                    print(f"  [{method}] p={p:5d}  {level:4.0%} unconnected  sim {sim}:  "
                          + "  ".join(f"{m} {d[m]:8.3f}s" for m in METHODS), flush=True)
    return pd.DataFrame(rows)


def tables(raw: pd.DataFrame) -> dict:
    """Paper-style tables: one per sparsity level; rows (p, method), columns Simulation 1-3."""
    g = raw.groupby(["level", "p", "method", "sim"]).seconds
    mean, se = g.mean(), g.std(ddof=1) / np.sqrt(g.count())     # mean (standard error)
    sims = sorted(raw.sim.unique())
    out = {}
    for level in sorted(raw.level.unique()):
        idx = pd.MultiIndex.from_product([sorted(raw.p.unique()), METHODS], names=["p", "method"])
        T = pd.DataFrame(index=idx, columns=[SIMS[s] for s in sims], dtype=object)
        for p, m in idx:
            for s in sims:
                mu, e = mean[(level, p, m, s)], se[(level, p, m, s)]
                T.loc[(p, m), SIMS[s]] = f"{mu:.3f} ({e:.3f})" if np.isfinite(e) else f"{mu:.3f}"
        out[level] = T.rename(index=LABELS, level="method")
    return out


# =========================================================================== #
# Study 2: sweep over sparsity at one p (not in the paper)
# =========================================================================== #
def sweep(S, levels=(0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.95), method="paper", verbose=True):
    """
    Times full / Alg 1 / Alg 2 at lam values that leave each fraction of nodes unconnected,
    with the speedups the paper's cost argument predicts:
        Alg 1: p^3 / (p - q)^3          Alg 2: p^3 / sum_k |C_k|^3
    """
    p = S.shape[0]
    rows = []
    for level in levels:
        lam = lam_for_level(S, level)
        q, blocks = structure(S, lam)
        times, diff = time_methods(S, lam, method, with_mb=False)
        rows.append(dict(
            frac_unconnected=q / p, lam=lam, q=q, largest_block=blocks[0] if blocks else 1,
            t_full=times["full"], t_alg1=times["alg1"], t_alg2=times["alg2"],
            speedup_alg1=times["full"] / times["alg1"], speedup_alg2=times["full"] / times["alg2"],
            predicted_alg1=(p / max(p - q, 1)) ** 3,
            predicted_alg2=p ** 3 / max(sum(c ** 3 for c in blocks), 1),
            max_diff=diff))
        if verbose:
            r = rows[-1]
            print(f"  [{method}] p={p}  {q/p:4.0%} unconnected: full {r['t_full']:7.3f}s  "
                  f"alg1 {r['t_alg1']:7.3f}s ({r['speedup_alg1']:6.1f}x, predicted {r['predicted_alg1']:7.1f}x)  "
                  f"alg2 {r['t_alg2']:7.3f}s ({r['speedup_alg2']:6.1f}x)", flush=True)
    return pd.DataFrame(rows)


# =========================================================================== #
# Study 3: worst case vs best case as p grows (not in the paper)
# =========================================================================== #
def scaling(sizes=(100, 200, 400), levels=(0.0, 0.9), sim=3, n=20, method="paper", seed=0,
            standardize=True, verbose=True):
    """Time each method as p grows, at a worst-case level (0) and a best-case level (0.9)."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in sizes:
        S = paper_S(simulate_X(n, p, sim, rng), standardize)
        for level in levels:
            lam = lam_for_level(S, level)
            times, _ = time_methods(S, lam, method, with_mb=False)
            rows.append(dict(p=p, level=level, **{f"t_{k}": v for k, v in times.items()}))
            if verbose:
                print(f"  [{method}] p={p:5d}  {level:4.0%} unconnected: full {times['full']:7.3f}s  "
                      f"alg1 {times['alg1']:7.3f}s  alg2 {times['alg2']:7.3f}s", flush=True)
    return pd.DataFrame(rows)


# =========================================================================== #
# Plots
# =========================================================================== #
COLORS = {"full": "#898781", "alg1": "#2a78d6", "alg2": "#eb6834", "MB": "#1baf7a"}
STYLES = {"full": "-", "alg1": "-", "alg2": (0, (4, 2)), "MB": (0, (1, 1.5))}
MARKERS = {"full": "o", "alg1": "o", "alg2": "s", "MB": "^"}
SOLVER_COLORS = {"paper": "#2a78d6", "fast": "#eb6834"}
GRID = "#e1e0d9"


def _plt():
    """matplotlib, styled like glasso_plots.py if that file is available."""
    import matplotlib.pyplot as plt
    try:
        import glasso_plots  # noqa: F401  (importing it applies its style)
    except Exception:
        plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    return plt


def _log_axes(ax, xs=None):
    """Log-log axes with plain tick labels at the given x values and a light grid."""
    ax.set_xscale("log")
    ax.set_yscale("log")
    if xs is not None:
        ax.set_xticks(xs, [str(v) for v in xs])
        ax.minorticks_off()
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def plot_tables(raw: pd.DataFrame, title=None):
    """Study 1 as a grid: rows = sparsity level, columns = simulation; time vs p, log-log."""
    plt = _plt()
    levels, sims, ps = sorted(raw.level.unique()), sorted(raw.sim.unique()), sorted(raw.p.unique())
    agg = raw.groupby(["level", "sim", "p", "method"]).seconds.mean().reset_index()
    fig, axes = plt.subplots(len(levels), len(sims), figsize=(4.6 * len(sims), 3.4 * len(levels)),
                             sharex=True, sharey=True, squeeze=False)
    for i, lv in enumerate(levels):
        for j, s in enumerate(sims):
            ax = axes[i, j]
            for m in METHODS:
                d = agg[(agg.level == lv) & (agg.sim == s) & (agg.method == m)].sort_values("p")
                ax.plot(d.p, d.seconds, color=COLORS[m], ls=STYLES[m], marker=MARKERS[m], ms=5, lw=2,
                        label=LABELS[m])
            _log_axes(ax, ps)
            if i == 0:
                ax.set_title(SIMS[s])
            if j == 0:
                ax.set_ylabel(f"{lv:.0%} unconnected\nseconds (log)")
            if i == len(levels) - 1:
                ax.set_xlabel("p")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(title or "Timing study (paper's Tables 1-3)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_sweep(results: dict, title=None):
    """
    Study 2 for one solver. results = {"panel label": sweep DataFrame}.
    Top row: runtimes. Bottom row: speedup over the full solve, with the predicted
    (p / (p - q))^3 as a dotted line. Both log scale.
    """
    plt = _plt()
    k = len(results)
    fig, axes = plt.subplots(2, k, figsize=(5.6 * k, 8), squeeze=False, sharex=True)
    for j, (lab, df) in enumerate(results.items()):
        x = 100 * df.frac_unconnected
        ax = axes[0, j]                                         # runtimes
        for m, col in [("full", "t_full"), ("alg1", "t_alg1"), ("alg2", "t_alg2")]:
            ax.plot(x, df[col], color=COLORS[m], ls=STYLES[m], marker=MARKERS[m], ms=5, lw=2,
                    label=LABELS[m].split(" (")[0])
        ax.set_yscale("log")
        ax.set_title(lab)
        ax.set_ylabel("seconds (log scale)")
        ax = axes[1, j]                                         # speedups
        ax.plot(x, df.speedup_alg1, color=COLORS["alg1"], marker="o", ms=5, lw=2, label="Algorithm 1, measured")
        ax.plot(x, df.speedup_alg2, color=COLORS["alg2"], ls=STYLES["alg2"], marker="s", ms=5, lw=2,
                label="Algorithm 2, measured")
        ax.plot(x, df.predicted_alg1, color=COLORS["alg1"], lw=1.2, ls=":", label="(p / (p−q))³, predicted")
        ax.axhline(1, color="#0b0b0b", lw=0.8)
        ax.text(x.iloc[-1], 1, "no gain ", va="bottom", ha="right", fontsize=8, color="#52514e")
        ax.set_yscale("log")
        ax.set_xlabel("% of nodes unconnected (set by λ)")
        ax.set_ylabel("speedup vs. full solve (log scale)")
        for a in axes[:, j]:
            a.yaxis.grid(True, color=GRID, lw=0.6)
            a.set_axisbelow(True)
    axes[0, 0].legend(frameon=False, fontsize=9)
    axes[1, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(title or "Speedup vs. sparsity", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_scaling(df, title=None):
    """Study 3 for one solver: time vs p, worst case on the left, best case on the right."""
    plt = _plt()
    levels = sorted(df.level.unique())
    fig, axes = plt.subplots(1, len(levels), figsize=(5.6 * len(levels), 4.6), squeeze=False, sharey=True)
    for ax, lv in zip(axes[0], levels):
        d = df[df.level == lv]
        for m in ["full", "alg1", "alg2"]:
            ax.plot(d.p, d[f"t_{m}"], color=COLORS[m], ls=STYLES[m], marker=MARKERS[m], lw=2,
                    label=LABELS[m].split(" (")[0])
        pp = np.array([d.p.min(), d.p.max()])                   # slope-3 reference line
        ax.plot(pp, d.t_full.iloc[0] * (pp / pp[0]) ** 3, color="#c3c2b7", lw=1, ls=":", label="∝ p³ reference")
        _log_axes(ax, list(d.p))
        ax.set_xlabel("p (number of variables)")
        ax.set_title("worst case: nothing unconnected" if lv == 0 else f"best case: {lv:.0%} unconnected")
    axes[0, 0].set_ylabel("seconds (log scale)")
    axes[0, 0].legend(frameon=False, fontsize=9)
    fig.suptitle(title or "Worst case vs. best case as p grows", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_solver_effect(sweeps: dict, title=None):
    """
    Study 2 for both solvers on one chart: Algorithm 1's speedup with the paper's solver vs
    the fast solver, next to the prediction. sweeps = {method: {"panel label": sweep DataFrame}}.
    """
    plt = _plt()
    labels = list(next(iter(sweeps.values())).keys())
    fig, axes = plt.subplots(1, len(labels), figsize=(5.6 * len(labels), 4.6), squeeze=False, sharey=True)
    for ax, lab in zip(axes[0], labels):
        for method, res in sweeps.items():
            df = res[lab]
            ax.plot(100 * df.frac_unconnected, df.speedup_alg1, color=SOLVER_COLORS[method], marker="o",
                    ms=5, lw=2, label=f"Algorithm 1, {method} solver")
        df = next(iter(sweeps.values()))[lab]
        ax.plot(100 * df.frac_unconnected, df.predicted_alg1, color="#0b0b0b", lw=1.2, ls=":",
                label="(p / (p−q))³, predicted")
        ax.axhline(1, color="#0b0b0b", lw=0.8)
        ax.set_yscale("log")
        ax.yaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_title(lab)
        ax.set_xlabel("% of nodes unconnected (set by λ)")
    axes[0, 0].set_ylabel("speedup vs. full solve (log scale)")
    axes[0, 0].legend(frameon=False, fontsize=9)
    fig.suptitle(title or "How much of the speedup depends on the baseline solver", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    return fig


# =========================================================================== #
# Takeaways and your own data
# =========================================================================== #
def takeaways(sweeps: dict, scalings: dict):
    """Print the headline numbers from studies 2 and 3 for each solver."""
    print("\n=== Key takeaways ===")
    for method in sweeps or scalings:
        print(f"\nSolver: {method}")
        if method in scalings:
            sc = scalings[method]
            pmax = sc.p.max()
            w = sc[(sc.p == pmax) & (sc.level == 0)].iloc[0]
            b = sc[(sc.p == pmax) & (sc.level > 0)].iloc[0]
            print(f"  Worst case (nothing unconnected), p={pmax}: full {w.t_full:.3f}s, "
                  f"Alg 1 {w.t_alg1:.3f}s, Alg 2 {w.t_alg2:.3f}s  -> no gain ({w.t_full / w.t_alg1:.2f}x)")
            print(f"  Best case ({b.level:.0%} unconnected), p={pmax}: Alg 1 is "
                  f"{b.t_full / b.t_alg1:.0f}x faster than the full solve")
        if method in sweeps:
            for lab, df in sweeps[method].items():
                r = df.iloc[(df.frac_unconnected - 0.9).abs().argmin()]
                print(f"  {lab}, {r.frac_unconnected:.0%} unconnected: Alg 1 measured {r.speedup_alg1:.0f}x "
                      f"vs predicted {r.predicted_alg1:.0f}x")


def time_on(S, levels=(0.2, 0.5, 0.9), method="paper"):
    """The four-way comparison on a covariance matrix you supply (one run per level)."""
    rows = []
    for level in levels:
        lam = lam_for_level(S, level)
        times, diff = time_methods(S, lam, method)
        rows.append(dict(level=level, lam=lam, **times, max_diff=diff))
    return pd.DataFrame(rows)


# =========================================================================== #
# Command line
# =========================================================================== #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study", choices=["all", "paper", "sweep", "scaling"], default="all")
    ap.add_argument("--method", choices=["both", "paper", "fast", "team"], default="both",
                    help="original glasso: both reference versions (default), one of them, or team (glasso.py)")
    ap.add_argument("--sizes", type=int, nargs="+", default=[250, 500], help="p values for the paper study")
    ap.add_argument("--levels", type=float, nargs="+", default=[0.2, 0.5, 0.9], help="paper study levels")
    ap.add_argument("--sims", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--replicates", type=int, default=3)
    ap.add_argument("--sweep-p", type=int, default=300, help="p for the sweep study")
    ap.add_argument("--scaling-sizes", type=int, nargs="+", default=[100, 200, 400])
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--raw", action="store_true", help="S = X^T X / n without standardizing columns")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="small sizes for a fast check")
    ap.add_argument("--paper", action="store_true", help="paper's sizes (p = 500, 1000, 2000; 20 replicates)")
    ap.add_argument("--outdir", default=".")
    a = ap.parse_args()

    # size presets
    if a.paper:
        a.sizes, a.replicates = [500, 1000, 2000], 20
    if a.quick:
        a.sizes, a.replicates, a.sweep_p, a.scaling_sizes = [100, 250], 2, 150, [50, 100, 200]
    if not HAVE_NUMBA:
        print("numba not installed: plain Python is far too slow here, using tiny sizes. pip install numba")
        a.sizes, a.replicates, a.sweep_p, a.scaling_sizes = [50, 100], 1, 60, [30, 60]
    methods = ["paper", "fast"] if a.method == "both" else [a.method]
    std = not a.raw
    os.makedirs(a.outdir, exist_ok=True)
    out = lambda name: os.path.join(a.outdir, name)
    print(f"n={a.n}, S from {'standardized' if std else 'raw'} X, solver(s): {methods}")

    # ---- study 1: the paper's tables ----
    if a.study in ("all", "paper"):
        for method in methods:
            print(f"\n--- Paper study, solver={method}: p={a.sizes}, levels={a.levels}, "
                  f"{a.replicates} replicates ---")
            raw = run_paper(a.sizes, a.levels, a.sims, a.replicates, a.n, method, a.seed, std)
            with open(out(f"bench_tables_{method}.txt"), "w") as fh:
                for level, T in tables(raw).items():
                    head = f"lam chosen so that {level:.0%} of nodes are unconnected; mean (se), seconds"
                    print(f"\n[{method}] {head}\n{T.to_string()}")
                    fh.write(head + "\n" + T.to_string() + "\n\n")
            print(f"Largest |Theta difference| vs the full solve: {raw.max_diff.max():.1e} "
                  f"(all stop at tolerance t = 0.001)")
            raw.to_csv(out(f"bench_raw_{method}.csv"), index=False)
            plot_tables(raw, f"Paper's timing study (Tables 1-3), {method} solver").savefig(
                out(f"bench_tables_{method}.png"), dpi=150, bbox_inches="tight")

    # ---- study 2: sweep over sparsity ----
    sweeps = {}
    if a.study in ("all", "sweep"):
        rng = np.random.default_rng(a.seed)
        S_sweep = {"Independent variables (Sim 1)": paper_S(simulate_X(a.n, a.sweep_p, 1, rng), std),
                   "One common factor (Sim 3, like the market)": paper_S(simulate_X(a.n, a.sweep_p, 3, rng), std)}
        for method in methods:
            print(f"\n--- Sweep study, solver={method}, p={a.sweep_p} ---")
            sweeps[method] = {lab: sweep(S, method=method) for lab, S in S_sweep.items()}
            pd.concat(sweeps[method], names=["setting"]).to_csv(out(f"bench_sweep_{method}.csv"))
            plot_sweep(sweeps[method], f"Speedup vs. sparsity, p={a.sweep_p}, {method} solver").savefig(
                out(f"bench_sweep_{method}.png"), dpi=150, bbox_inches="tight")
        if len(methods) == 2:
            plot_solver_effect(sweeps).savefig(out("bench_solver_effect.png"), dpi=150, bbox_inches="tight")

    # ---- study 3: worst vs best case as p grows ----
    scalings = {}
    if a.study in ("all", "scaling"):
        for method in methods:
            print(f"\n--- Scaling study, solver={method}, p={a.scaling_sizes}, one common factor (Sim 3) ---")
            scalings[method] = scaling(a.scaling_sizes, method=method, n=a.n, seed=a.seed, standardize=std)
            scalings[method].to_csv(out(f"bench_scaling_{method}.csv"), index=False)
            plot_scaling(scalings[method], f"Worst case vs. best case as p grows, {method} solver").savefig(
                out(f"bench_scaling_{method}.png"), dpi=150, bbox_inches="tight")

    if sweeps or scalings:
        takeaways(sweeps, scalings)
    print(f"\nSaved results to {os.path.abspath(a.outdir)}")


if __name__ == "__main__":
    main()
