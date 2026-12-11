# glasso_implementation

Graphical lasso code for the project: the screening algorithms of Witten, Friedman & Simon (2011),
applied to the repo's weekly returns, plus timing benchmarks.

## Files

| File | What it is |
|---|---|
| `glasso.py` | **The original graphical lasso: the team's implementation** (Friedman, Hastie & Tibshirani 2007/2008). Everything else calls it by default. `python glasso.py` checks it against the reference. |
| `glasso_reference.py` | A from-scratch reference implementation of the same algorithm, in two versions: `paper` (as written) and `fast` (skips zero coefficients). Used to check `glasso.py` and by the benchmarks. |
| `glasso_alg1.py` | Algorithm 1 (removes fully unconnected nodes, then solves the rest), plus data loading and a command-line report. |
| `glasso_alg2.py` | Algorithm 2 (splits into connected components, then solves each block), with a command-line report of the blocks. |
| `bench_glasso.py` | Timing studies on synthetic data: the paper's Tables 1–3, speedup vs. sparsity, and worst vs. best case as p grows. |
| `glasso_plots.py` | Heatmaps, networks, top edges, sector summary and λ path for the stock results. |
| `make_plots.py` | Produces all the stock figures from the weekly returns (see below). |

## Data

The stock results use the data pipeline's weekly returns, `data/1wk_2005_2026/returns.csv`
(2005-01-08 to 2026-11-14, n = 1,141, 30 tickers), loaded as they are with `--returns`.
Returns are standardized before forming S = XᵀX / n, so λ is in correlation units.
The benchmarks use simulated data only.

## Running

From this folder, with numpy, pandas, matplotlib and numba installed:

```
python glasso.py                                   # check the team's solver: every row should say OK

python make_plots.py ../data/1wk_2005_2026/returns.csv          # stock figures -> plots_weekly/
python glasso_alg1.py --returns ../data/1wk_2005_2026/returns.csv --lam 0.404
python glasso_alg2.py --returns ../data/1wk_2005_2026/returns.csv --lam 0.181 --remove-market

python bench_glasso.py --outdir bench              # timing studies, ~3 min (--quick: ~10 s)
```

`make_plots.py` fits two graphs through Algorithm 1:

- **market in:** λ chosen so that 20% of stock pairs are connected (`TARGET_DENSITY`); for the weekly data, λ = 0.404;
- **market removed** (first principal component removed): λ chosen to give the same number of edges, so the two graphs are equally dense; for the weekly data, λ = 0.181.

## Choosing the solver

Everything that fits a glasso takes `solver=` (or `--solver` on the command line):

- `team` (default): `glasso.py`.
- `paper` or `fast`: `glasso_reference.py`. Same answer as each other and as `glasso.py`.

The benchmarks use the reference solver by default, because the comparison of the `paper` and
`fast` versions is part of the results; `--method team` times `glasso.py` instead.

## Interface of `glasso.py`

```python
Theta = glasso_solve(S, lam, penalize_diagonal=True, **kwargs)
```

- `S`: symmetric p × p numpy array (S = XᵀX / n); `lam`: float > 0.
- Solves max log det Θ − tr(SΘ) − λ Σᵢⱼ |Θᵢⱼ|, with the diagonal penalized when `penalize_diagonal=True`.
- Accepts extra keyword arguments (the code may pass `tol`).
- Returns the p × p precision matrix Θ, with exact zeros where the solution is zero.

## Notes

- Files can be run as scripts or imported as the `glasso_implementation` package.
- Don't commit or share `.venv/` or `__pycache__/`.
- numba compiles the reference solver's loops at each run (about 2 s); without numba the code still runs, much more slowly.
