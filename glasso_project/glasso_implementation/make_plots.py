"""
Stock figures for the report, from the repo's weekly returns (data/1wk_2005_2026/returns.csv).

Two fits, both through Algorithm 1 with the team's glasso (glasso.py):
  * market in:      lam chosen so that TARGET_DENSITY of all stock pairs are connected
                    (default 20%, about what the daily-2023 run had at lam = 0.3; weekly returns
                    are more correlated, so a fixed lam = 0.3 would give a much denser graph)
  * market removed: first principal component removed, lam chosen so the graph has the SAME
                    NUMBER OF EDGES as the market-in fit -- so the two graphs are equally dense
                    and the comparison isolates the effect of removing the market.

Usage (from this folder):
    python make_plots.py                                     # looks for returns.csv here
    python make_plots.py ../data/1wk_2005_2026/returns.csv   # or give the path
Outputs go to plots_weekly/ (the earlier daily-2023 plots in plots/ are not touched).
"""

import sys

import numpy as np

from glasso_alg1 import load_returns, empirical_cov, algorithm1
from glasso_plots import make_report

RETURNS = sys.argv[1] if len(sys.argv) > 1 else "returns.csv"
TARGET_DENSITY = 0.20        # fraction of pairs connected in the market-in graph; None = use LAM_MARKET_IN
LAM_MARKET_IN = 0.3          # used only if TARGET_DENSITY is None (correlation units)
MATCH_EDGES = True           # False: use LAM_MARKET_REMOVED below instead of matching
LAM_MARKET_REMOVED = 0.15
OUTDIR = "plots_weekly"


def n_edges(S, lam):
    """Number of nonzero off-diagonal pairs in the glasso solution at this lam."""
    Theta, _ = algorithm1(S, lam)
    return int((np.abs(np.triu(Theta, 1)) > 1e-8).sum())


def lam_matching_edges(S, target, lo=0.005, hi=0.95, iters=25):
    """
    lam whose graph has about `target` edges, by bisection (more lam -> fewer edges).
    The edge count is not perfectly monotone in lam, so the closest lam found is returned.
    """
    best = (abs(n_edges(S, hi) - target), hi)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        e = n_edges(S, mid)
        best = min(best, (abs(e - target), mid))
        if e > target:
            lo = mid                 # too many edges: increase lam
        else:
            hi = mid                 # too few edges: decrease lam
    return best[1]


R = load_returns(RETURNS)
print(f"{len(R)} weekly returns x {R.shape[1]} tickers, {R.index[0].date()} to {R.index[-1].date()}")

p = R.shape[1]
S_in = empirical_cov(R)
if TARGET_DENSITY is not None:                       # pick the market-in lam for the target density
    LAM_MARKET_IN = round(lam_matching_edges(S_in, round(TARGET_DENSITY * p * (p - 1) / 2)), 3)
target = n_edges(S_in, LAM_MARKET_IN)
if MATCH_EDGES:
    lam_removed = lam_matching_edges(empirical_cov(R, market=True), target)
    print(f"Market in: lam = {LAM_MARKET_IN} -> {target} edges ({target / (p * (p - 1) / 2):.0%} of pairs).  "
          f"Market removed: lam = {lam_removed:.3f} "
          f"-> {n_edges(empirical_cov(R, market=True), lam_removed)} edges (matched).")
else:
    lam_removed = LAM_MARKET_REMOVED

results, table = make_report(R, runs=[(False, LAM_MARKET_IN), (True, round(lam_removed, 3))],
                             outdir=OUTDIR, show=False)
table.to_csv(f"{OUTDIR}/sector_summary.csv")
print(f"\nSaved figures and sector_summary.csv to {OUTDIR}/")
