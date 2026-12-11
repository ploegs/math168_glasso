"""
Algorithm 1 from Witten, Friedman & Simon (2011), "New Insights and Faster
Computations for the Graphical Lasso", JCGS 20(4), applied to Yahoo Finance data.

Problem (1.2) in the paper, with S = X^T X / n (diagonal of Theta penalized):
    max_{Theta}  log det Theta - tr(S Theta) - lam * ||Theta||_1

Algorithm 1 (as in the paper):
  1. Identify the fully unconnected nodes {i : |S_ii'| <= lam for all i' != i}; q of them.
  2. Order the features so the q unconnected features come first.
  3. The solution is (2.5): diag(1/(S_11 + lam), ..., 1/(S_qq + lam), Theta_{q+1}), where
     Theta_{q+1} solves the graphical lasso on the (p-q) x (p-q) submatrix of the rest.
  (The result is put back in the original feature order before it is returned.)

Cost: O(p^2) for step 1, plus O((p-q)^3) for the glasso in step 3 (versus O(p^3) without
screening). p = number of variables, q = number of fully unconnected nodes.

The original graphical lasso used in step 3 is chosen with solver=:
  "team"  (default) -- glasso.py, the team's original-glasso implementation (a placeholder
                       until the team's code is pasted in)
  "paper" / "fast"  -- glasso_reference.py, a from-scratch reference implementation of
                       Friedman, Hastie & Tibshirani (2007/2008): "paper" as written, "fast"
                       skipping zero coefficients. Same answer either way.

Data preprocessing (not part of either paper): returns are centered and standardized before
forming S = X^T X / n, so lam is in correlation units. Turn off with --no-center/--no-standardize.

Usage:
    pip install yfinance pandas numpy numba
    python glasso_alg1.py --lam 0.3
    python glasso_alg1.py --tickers AAPL MSFT JPM XOM --start 2022-01-01 --lam 0.4
    python glasso_alg1.py --lam 0.15 --remove-market      # strip the common factor first
    python glasso_alg1.py --solver paper --lam 0.3        # reference solver (until glasso.py is filled in)
    python glasso_alg1.py --csv prices.csv --lam 0.3      # your own price file
    python glasso_alg1.py --returns returns.csv --lam 0.3  # the repo's returns file (e.g. weekly 2005-2026)
    python glasso_alg1.py --demo                          # synthetic data, no download

See glasso_alg2.py for Algorithm 2, and bench_glasso.py for the paper's timing study.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

try:                                         # imported as part of the glasso_implementation package
    from . import glasso as team_glasso
    from . import glasso_reference
except ImportError:                          # run as a script from this folder
    import glasso as team_glasso
    import glasso_reference

DEFAULT_TICKERS = [
    # tech
    "AAPL", "MSFT", "NVDA", "GOOGL", "META", "ORCL",
    # financials
    "JPM", "BAC", "GS", "MS", "WFC", "BLK",
    # energy
    "XOM", "CVX", "COP", "SLB",
    # health care
    "JNJ", "PFE", "MRK", "UNH", "ABBV",
    # consumer staples
    "PG", "KO", "PEP", "WMT", "COST",
    # utilities
    "NEE", "DUK", "SO",
    # industrials
    "CAT", "DE", "HON", "GE",
]


# --------------------------------------------------------------------------- #
# Core algorithm
# --------------------------------------------------------------------------- #
def unconnected_nodes(S: np.ndarray, lam: float) -> np.ndarray:
    """Step 1 / Corollary 1: boolean mask of nodes with |S_ij| <= lam for all j != i. O(p^2)."""
    A = np.abs(S)
    np.fill_diagonal(A, 0.0)  # ignore the diagonal
    return A.max(axis=1) <= lam


# --------------------------------------------------------------------------- #
# Which original-glasso implementation to use
# --------------------------------------------------------------------------- #
SOLVERS = ("team", "paper", "fast")


def get_solver(solver: str = "team"):
    """
    The original-glasso function to call: f(S, lam, penalize_diagonal, **kw) -> Theta.
      "team"           glasso.py (the team's implementation)
      "paper", "fast"  glasso_reference.py (Friedman et al. as written / skipping zeros)
    """
    if solver == "team":
        return team_glasso.glasso_solve
    if solver in ("paper", "fast"):
        return lambda S, lam, penalize_diagonal=True, **kw: glasso_reference.glasso_solve(
            S, lam, penalize_diagonal, method=solver, **kw)
    raise ValueError(f"solver must be one of {SOLVERS}")


def glasso_solve(S: np.ndarray, lam: float, penalize_diagonal: bool = True, solver: str = "team",
                 **kw) -> np.ndarray:
    """The original glasso on all of S, no screening (the "full solve"), with the chosen solver."""
    return get_solver(solver)(S, lam, penalize_diagonal, **kw)


def algorithm1(S: np.ndarray, lam: float, penalize_diagonal: bool = True, solver: str = "team", **kw):
    """
    Witten-Friedman-Simon Algorithm 1, step by step.

    Returns
    -------
    Theta    : (p, p) estimated precision matrix, in the original feature order
    isolated : (p,) boolean mask, True for fully unconnected nodes

    solver: which original glasso to use for step 3 ("team", "paper" or "fast"; see get_solver).
    Extra keyword arguments (e.g. tol) go to that solver.
    """
    S = np.asarray(S, dtype=float)
    p = S.shape[0]

    # Step 1: the fully unconnected nodes; q of them.  Cost O(p^2): one pass over S.
    isolated = unconnected_nodes(S, lam)
    q = int(isolated.sum())

    # Step 2: order the features so the q unconnected features precede the p - q others.
    perm = np.r_[np.flatnonzero(isolated), np.flatnonzero(~isolated)]
    Sp = S[np.ix_(perm, perm)]

    # Step 3: the solution has the form (2.5).  Cost O((p-q)^3): only the leftover block needs the glasso.
    Tp = np.zeros((p, p))
    for i in range(q):
        Tp[i, i] = 1.0 / (Sp[i, i] + lam) if penalize_diagonal else 1.0 / Sp[i, i]
    if q < p:                       # Theta_{q+1}: glasso on the (p-q) x (p-q) submatrix
        Tp[q:, q:] = glasso_solve(Sp[q:, q:], lam, penalize_diagonal, solver, **kw)

    # Put rows/columns back in the input order.
    inv = np.argsort(perm)
    return Tp[np.ix_(inv, inv)], isolated


def isolated_path(S: np.ndarray, lams) -> pd.DataFrame:
    """How many nodes are isolated at each lam. Thresholding only, so it costs almost nothing."""
    A = np.abs(S)
    np.fill_diagonal(A, 0.0)
    m = A.max(axis=1)  # node i is isolated iff lam >= m[i]  (Corollary 1)
    return pd.DataFrame({"lam": lams, "n_isolated": [(m <= l).sum() for l in lams]})


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def download_returns(tickers, start, end=None) -> pd.DataFrame:
    """Daily log returns for the tickers from Yahoo Finance (prices adjusted for splits/dividends)."""
    import yfinance as yf                   # imported here so the rest works without yfinance

    px = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)["Close"]
    if isinstance(px, pd.Series):           # a single ticker comes back as a Series
        px = px.to_frame()
    px = px.dropna(axis=1, how="all")       # tickers that failed entirely
    if px.shape[1] < 2:
        raise SystemExit("Download returned fewer than 2 tickers with data (network blocked or bad tickers?).")
    return prices_to_returns(px, tickers)


def load_returns(path) -> pd.DataFrame:
    """
    Returns CSV written by the repo's data pipeline (e.g. data/1wk_2005_2026/returns.csv):
    a Date column, then one column of returns per ticker. The returns are used as they are
    (not recomputed), so the glasso sees the same data as the data review.
    """
    R = pd.read_csv(path, index_col=0, parse_dates=True)
    R = R.apply(pd.to_numeric, errors="coerce")          # anything non-numeric becomes missing
    n0 = len(R)
    R = R.dropna(how="any")                              # keep weeks where every ticker has a return
    if len(R) < n0:
        print(f"Dropped {n0 - len(R)} rows with missing values")
    return R


def load_csv(path) -> pd.DataFrame:
    """Prices CSV: first column = date, one column per ticker."""
    px = pd.read_csv(path, index_col=0, parse_dates=True)
    return prices_to_returns(px, list(px.columns))


def prices_to_returns(px: pd.DataFrame, tickers) -> pd.DataFrame:
    """Log returns log(P_t / P_{t-1}); keep only days on which every ticker has a price."""
    rets = np.log(px).diff().dropna(how="any")
    missing = sorted(set(tickers) - set(rets.columns))
    if missing:
        print(f"Dropped (no data): {missing}")
    return rets


def remove_first_pc(X: np.ndarray) -> np.ndarray:
    """Project out the first principal component (roughly the 'market'), then re-standardize."""
    U, s, Vt = np.linalg.svd(X, full_matrices=False)    # X = U diag(s) Vt
    R = X - s[0] * np.outer(U[:, 0], Vt[0])              # subtract the rank-1 part from the top PC
    return (R - R.mean(0)) / R.std(0)


def empirical_cov(R: pd.DataFrame | np.ndarray, center: bool = True, standardize: bool = True,
                  market: bool = False) -> np.ndarray:
    """
    S = X^T X / n, the paper's definition (1/n, not 1/(n-1)).
    Preprocessing of X before that (not from the papers, whose simulated data already have
    mean 0 and unit variances): center each column; standardize it (then S is the correlation
    matrix and lam is in correlation units); optionally remove the first principal component.
    """
    X = np.asarray(R, dtype=float)          # rows = days, columns = tickers
    if center:
        X = X - X.mean(0)                   # subtract each ticker's mean return
    if standardize:
        X = X / X.std(0)                    # unit variance per ticker
    if market:
        X = remove_first_pc(X)
    return X.T @ X / X.shape[0]             # S = X^T X / n


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def edges(Theta: np.ndarray, names, tol: float = 1e-8):
    """Nonzero off-diagonal entries, as partial correlations, strongest first."""
    d = np.sqrt(np.diag(Theta))
    P = -Theta / np.outer(d, d)  # partial correlation: -Theta_ij / sqrt(Theta_ii * Theta_jj)
    out = [                      # one entry per nonzero pair (i < j)
        (names[i], names[j], P[i, j])
        for i in range(len(names))
        for j in range(i + 1, len(names))
        if abs(Theta[i, j]) > tol
    ]
    return sorted(out, key=lambda e: -abs(e[2]))


def report(S, lam, names, penalize_diagonal=True, check=True, solver="team", **kw):
    """Run Algorithm 1, print the isolated stocks and strongest edges, and check vs the full solve."""
    t0 = time.perf_counter()
    Theta, iso = algorithm1(S, lam, penalize_diagonal, solver, **kw)
    t1 = time.perf_counter() - t0

    p, q = len(names), int(iso.sum())
    print(f"\nlam = {lam}:  p = {p},  isolated q = {q},  glasso solved on {p - q} nodes  ({1000*t1:.1f} ms)")
    if q:
        print("Isolated:", ", ".join(np.asarray(names)[iso]))

    E = edges(Theta, names)                 # print the 25 strongest edges
    print(f"{len(E)} edges (partial correlations):")
    for a, b, r in E[:25]:
        print(f"  {a:>6} -- {b:<6} {r:+.3f}")
    if len(E) > 25:
        print(f"  ... {len(E) - 25} more")

    if check:                               # same problem without screening: should agree
        t0 = time.perf_counter()
        Theta_full = glasso_solve(S, lam, penalize_diagonal, solver, **kw)
        t2 = time.perf_counter() - t0
        err = np.abs(Theta - Theta_full).max()
        print(f"Check vs full glasso ({1000*t2:.1f} ms): max |diff| = {err:.2e}  "
              f"(both stop at tolerance t, so expect small differences, not exact zeros)")
    return Theta, iso


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    ap.add_argument("--start", default="2023-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--csv", help="use a prices CSV (date index, one column per ticker) instead of downloading")
    ap.add_argument("--returns", help="use a returns CSV from the data pipeline (e.g. data/1wk_2005_2026/returns.csv)")
    ap.add_argument("--lam", type=float, default=0.3)
    ap.add_argument("--remove-market", action="store_true", help="project out the first PC before fitting")
    ap.add_argument("--no-diag-penalty", action="store_true", help="leave the diagonal unpenalized")
    ap.add_argument("--solver", choices=list(SOLVERS), default="team",
                    help="original glasso: team (glasso.py) or the reference paper/fast versions")
    ap.add_argument("--tol", type=float, default=1e-3, help="convergence threshold passed to the solver (paper: 0.001)")
    ap.add_argument("--no-center", action="store_true", help="do not center returns before forming S")
    ap.add_argument("--no-standardize", action="store_true", help="do not standardize returns (lam then in return-covariance units)")
    ap.add_argument("--no-check", action="store_true", help="skip the comparison with the full solve")
    ap.add_argument("--demo", action="store_true", help="synthetic data instead of Yahoo Finance")
    a = ap.parse_args()

    # Build S: synthetic demo data, or returns from a CSV / Yahoo Finance.
    if a.demo:
        rng = np.random.default_rng(0)
        n, p = 60, 40
        # 4 blocks of 5 correlated variables, plus 20 independent ones
        Sigma = np.eye(p)
        for b in range(4):
            idx = slice(5 * b, 5 * b + 5)
            Sigma[idx, idx] = 0.6
        np.fill_diagonal(Sigma, 1.0)
        X = rng.multivariate_normal(np.zeros(p), Sigma, size=n)
        names = [f"X{i}" for i in range(p)]
        S = empirical_cov(X)
    else:
        if a.returns:                       # repo's returns file
            R = load_returns(a.returns)
        elif a.csv:                         # a prices file
            R = load_csv(a.csv)
        else:                               # download from Yahoo Finance
            R = download_returns(a.tickers, a.start, a.end)
        names = list(R.columns)
        print(f"{R.shape[0]} returns x {R.shape[1]} tickers, {R.index[0].date()} to {R.index[-1].date()}")
        S = empirical_cov(R, center=not a.no_center, standardize=not a.no_standardize, market=a.remove_market)

    # How many stocks each lam would isolate (cheap: thresholding only), then the full report.
    print("\nIsolated nodes along a lam path (thresholding only):")
    print(isolated_path(S, np.round(np.arange(0.05, 0.95, 0.05), 2)).to_string(index=False))

    print(f"\nSolver: {a.solver}, tol={a.tol}")
    report(S, a.lam, names, penalize_diagonal=not a.no_diag_penalty, check=not a.no_check,
           solver=a.solver, tol=a.tol)


if __name__ == "__main__":
    main()
