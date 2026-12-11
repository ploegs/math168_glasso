"""
Algorithm 2 from Witten, Friedman & Simon (2011), "New Insights and Faster
Computations for the Graphical Lasso", JCGS 20(4), applied to Yahoo Finance data.

Same problem as glasso_alg1.py: (1.2) with S = X^T X / n, diagonal of Theta penalized.

Algorithm 2 (as in the paper):
  1. A = p x p matrix with A_ii' = 1{|S_ii'| > lam} off the diagonal and ones on the diagonal.
  2. Identify the K >= 1 connected components C_1, ..., C_K of the graph with adjacency matrix A.
  3. Order the features so that if i in C_k, i' in C_k', and k < k', then i < i'.
  4. The solution is (3.1): block diagonal with blocks Theta_1, ..., Theta_K, where Theta_k solves
     the graphical lasso on the submatrix of S for C_k; a single-node block is 1 / (S_ii + lam).
  (The result is put back in the original feature order before it is returned.)

Cost: O(p^2) for steps 1-2, plus O(sum_k |C_k|^3) for step 4.

Implemented from scratch with numpy: the connected-components search below. The original
glasso for each block is chosen with solver= ("team" = glasso.py, the default; "paper"/"fast" =
the reference implementation in glasso_reference.py). Keep all the files in the same folder.

Usage:
    python glasso_alg2.py --lam 0.3
    python glasso_alg2.py --lam 0.15 --remove-market
    python glasso_alg2.py --solver paper --lam 0.3        # reference solver (until glasso.py is filled in)
    python glasso_alg2.py --tickers AAPL MSFT JPM XOM --start 2022-01-01 --lam 0.4
    python glasso_alg2.py --csv prices.csv --lam 0.3
    python glasso_alg2.py --returns returns.csv --lam 0.3   # the repo's returns file
    python glasso_alg2.py --demo
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

try:                                         # imported as part of the glasso_implementation package
    from .glasso_alg1 import (DEFAULT_TICKERS, SOLVERS, download_returns, load_csv, load_returns,
                              empirical_cov, edges, glasso_solve)
except ImportError:                          # run as a script from this folder
    from glasso_alg1 import (DEFAULT_TICKERS, SOLVERS, download_returns, load_csv, load_returns,
                             empirical_cov, edges, glasso_solve)


# --------------------------------------------------------------------------- #
# Core algorithm
# --------------------------------------------------------------------------- #
def connected_components(A: np.ndarray):
    """
    Connected components of an undirected graph given by a boolean adjacency matrix A,
    by depth-first search. Each node is visited once and its row scanned once: O(p^2).
    Returns (K, labels) with labels[i] in 0..K-1.
    """
    p = A.shape[0]
    labels = np.full(p, -1)                 # -1 = not visited yet
    K = 0                                   # number of components found so far
    for start in range(p):
        if labels[start] >= 0:              # already part of an earlier component
            continue
        labels[start] = K                   # new component: explore everything reachable
        stack = [start]
        while stack:
            i = stack.pop()
            nbrs = np.flatnonzero(A[i] & (labels < 0))   # unvisited neighbours of i
            labels[nbrs] = K
            stack.extend(nbrs.tolist())
        K += 1
    return K, labels


def components(S: np.ndarray, lam: float):
    """
    Steps 1-2: the adjacency matrix A (A_ii' = 1{|S_ii'| > lam}, ones on the diagonal) and the
    connected components of its graph. O(p^2). Returns (K, labels), labels[i] in 0..K-1.
    """
    A = np.abs(S) > lam                     # edge wherever |S_ii'| > lam
    np.fill_diagonal(A, True)               # the paper sets the diagonal of A to one
    return connected_components(A)


def algorithm2(S: np.ndarray, lam: float, penalize_diagonal: bool = True, solver: str = "team", **kw):
    """
    Witten-Friedman-Simon Algorithm 2, step by step.

    Returns
    -------
    Theta  : (p, p) estimated precision matrix, in the original feature order
    labels : (p,) component number of each node (nodes with the same label form a block)

    solver: which original glasso to use for the blocks ("team", "paper" or "fast"; see
    glasso_alg1.get_solver). Extra keyword arguments (e.g. tol) go to that solver.
    """
    S = np.asarray(S, dtype=float)
    p = S.shape[0]

    # Steps 1-2: adjacency matrix A and its K connected components C_1..C_K.  Cost O(p^2).
    K, labels = components(S, lam)
    C = [np.flatnonzero(labels == k) for k in range(K)]

    # Step 3: order the features component by component.
    perm = np.concatenate(C)
    Sp = S[np.ix_(perm, perm)]

    # Step 4: the solution has the block-diagonal form (3.1).  Cost O(sum_k |C_k|^3): one glasso per block.
    Tp = np.zeros((p, p))
    start = 0                                # first row/column of the current block
    for Ck in C:
        m = Ck.size
        blk = slice(start, start + m)        # rows/columns of block k in the reordered matrix
        if m == 1:                       # C_k = {i}: Theta_k = 1 / (S_ii + lam)
            Tp[start, start] = 1.0 / (Sp[start, start] + lam) if penalize_diagonal else 1.0 / Sp[start, start]
        else:                            # Theta_k: glasso on the submatrix of S for C_k
            Tp[blk, blk] = glasso_solve(Sp[blk, blk], lam, penalize_diagonal, solver, **kw)
        start += m

    # Put rows/columns back in the input order.
    inv = np.argsort(perm)
    return Tp[np.ix_(inv, inv)], labels


def block_list(labels, names):
    """Blocks as lists of names, largest first; single-node blocks left out."""
    blocks = [[names[i] for i in np.flatnonzero(labels == k)] for k in np.unique(labels)]
    return sorted([b for b in blocks if len(b) > 1], key=len, reverse=True)   # drop singletons, largest first


def component_path(S: np.ndarray, lams) -> pd.DataFrame:
    """Block structure at each lam: isolated nodes, number of blocks, largest block. Thresholding only."""
    rows = []
    for lam in lams:
        _, labels = components(S, lam)
        sizes = np.bincount(labels)          # size of each component
        big = sizes[sizes > 1]               # blocks with 2+ nodes
        rows.append((lam, int((sizes == 1).sum()), len(big), int(big.max()) if big.size else 1))
    return pd.DataFrame(rows, columns=["lam", "n_isolated", "n_blocks", "largest_block"])


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def report(S, lam, names, penalize_diagonal=True, check=True, solver="team", **kw):
    """Run Algorithm 2, print its blocks and strongest edges, and check vs the full solve."""
    t0 = time.perf_counter()
    Theta, labels = algorithm2(S, lam, penalize_diagonal, solver, **kw)
    t1 = time.perf_counter() - t0

    names = list(names)
    blocks = block_list(labels, names)       # blocks with 2+ stocks
    iso = [names[i] for i in range(len(names)) if np.sum(labels == labels[i]) == 1]   # singletons
    sizes = [len(b) for b in blocks]
    print(f"\nlam = {lam}:  p = {len(names)},  {len(blocks)} block(s) of size {sizes},  "
          f"{len(iso)} isolated  ({1000*t1:.1f} ms)")
    for k, b in enumerate(blocks, 1):
        print(f"  Block {k} ({len(b)}): {', '.join(b)}")
    if iso:
        print(f"  Isolated: {', '.join(iso)}")

    E = edges(Theta, names)                  # print the 25 strongest edges
    print(f"{len(E)} edges (partial correlations):")
    for a, b, r in E[:25]:
        print(f"  {a:>6} -- {b:<6} {r:+.3f}")
    if len(E) > 25:
        print(f"  ... {len(E) - 25} more")

    if check:                                # same problem without screening: should agree
        t0 = time.perf_counter()
        Theta_full = glasso_solve(S, lam, penalize_diagonal, solver, **kw)
        t2 = time.perf_counter() - t0
        print(f"Check vs full glasso ({1000*t2:.1f} ms): max |diff| = {np.abs(Theta - Theta_full).max():.2e}  "
              f"(both stop at tolerance t, so expect small differences, not exact zeros)")
    return Theta, labels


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
        Sigma = np.eye(p)
        for b in range(4):                      # 4 blocks of 5 correlated variables, 20 independent
            idx = slice(5 * b, 5 * b + 5)
            Sigma[idx, idx] = 0.6
        np.fill_diagonal(Sigma, 1.0)
        X = rng.multivariate_normal(np.zeros(p), Sigma, size=n)
        names = [f"X{i}" for i in range(p)]
        S = empirical_cov(X)
    else:
        if a.returns:                        # repo's returns file
            R = load_returns(a.returns)
        elif a.csv:                          # a prices file
            R = load_csv(a.csv)
        else:                                # download from Yahoo Finance
            R = download_returns(a.tickers, a.start, a.end)
        names = list(R.columns)
        print(f"{R.shape[0]} returns x {R.shape[1]} tickers, {R.index[0].date()} to {R.index[-1].date()}")
        S = empirical_cov(R, center=not a.no_center, standardize=not a.no_standardize, market=a.remove_market)

    # Block structure each lam would give (cheap: thresholding only), then the full report.
    print("\nBlock structure along a lam path (thresholding only):")
    print(component_path(S, np.round(np.arange(0.05, 0.95, 0.05), 2)).to_string(index=False))

    print(f"\nSolver: {a.solver}, tol={a.tol}")
    report(S, a.lam, names, penalize_diagonal=not a.no_diag_penalty, check=not a.no_check,
           solver=a.solver, tol=a.tol)


if __name__ == "__main__":
    main()
