# Graphical lasso on stock returns

MATH 168 (Networks) final project, UCLA, Fall 2026.
Nolan Nguyen, Jack Ploegstra, Zephyr Poulin, Adam Gombos.

We estimate a sparse precision matrix Θ for stock returns with the graphical
lasso (Friedman, Hastie & Tibshirani, 2008), implemented from scratch, and speed
it up with the screening rules of Witten, Friedman & Simon (2011). Each nonzero
off-diagonal entry Θᵢⱼ is an edge: stocks i and j are still correlated after
accounting for all the other stocks. The question is whether these networks
recover the market's sector structure.

**Main dataset:** 492 S&P 500 stocks in all 11 GICS sectors, daily log returns,
20 Jan 2022 to 19 Nov 2026 (n = 1,214 days). A smaller 30-stock / 7-sector set
(weekly 2005–2026 and daily 2019–2026) was used for development and testing.

**Main results (492 stocks, ~1,200 edges = 1% of pairs):**
- Our solver gives the same edges as scikit-learn (1,202 with the market in,
  1,209 with the market factor removed) and satisfies the KKT conditions more
  tightly.
- 94% of edges join two stocks in the same sector (89% with the market factor
  removed), vs 11% for randomly placed edges. Modularity of the sector
  partition is Q = 0.76 (0.74 market removed).
- Screening (Algorithm 2) is up to ~250× faster than the full solve on the
  S&P 500 data once the network splits into blocks.

This repo contains:
- a **data pipeline**: download prices, compute returns, and review the data
  with plots and summary statistics
- **our graphical lasso** (`glasso_implementation/glasso.py`) and the
  **Witten–Friedman–Simon screening algorithms** (Algorithms 1 and 2), with
  benchmarks
- the **S&P 500 analysis** comparing our solver with scikit-learn
- a **baseline**: scikit-learn's graphical lasso, used as the reference
- **network plots** with fixed node positions, so graphs from different
  datasets or methods can be compared directly

## Setup

Requires Python 3.10+.

```bash
git clone https://github.com/ploegs/math168_glasso.git
cd math168_glasso
pip install -r requirements.txt     # numba is optional; it speeds up the reference solver
```

**Run every command from the repo root.** Imports are absolute
(`glasso_project.data_pipeline...`), so scripts run as modules with `python -m`.
Running a file directly (`python plot.py`) fails with
`ModuleNotFoundError: glasso_project`. (Exception: the scripts in
`glasso_implementation/` can also be run from inside that folder, see below.)

## Quick start

```bash
# 1. check our solver against the reference implementation (every row should say OK)
cd glasso_project/glasso_implementation && python glasso.py && cd ../..

# 2. analyze + plot the 30-stock weekly dataset (already in the repo, no download)
python -m glasso_project.data_pipeline.data_review --interval 1wk --start 2005-01-01 --skip-download

# 3. sklearn glasso baseline (alpha chosen by cross-validation)
python -m glasso_project.baseline_glasso 1wk_2005_2026
```

## Our graphical lasso (`glasso_project/glasso_implementation/`)

| File | What it is |
|---|---|
| `glasso.py` | **Our graphical lasso** (block coordinate descent, Friedman et al. 2008), numpy only, with comments. Everything else calls it by default. `python glasso.py` checks it against the reference. |
| `glasso_reference.py` | An independent reference implementation of the same algorithm, in two versions: `paper` (as written) and `fast` (skips zero coefficients). Used to check `glasso.py` and in the benchmarks. |
| `glasso_alg1.py` | Witten et al. Algorithm 1: remove fully unconnected nodes, then solve the rest. |
| `glasso_alg2.py` | Witten et al. Algorithm 2: split into connected components, then solve each block. |
| `bench_glasso.py` | Timing studies on simulated data: the paper's Tables 1–3, speedup vs sparsity, worst vs best case as p grows. |
| `glasso_plots.py`, `make_plots.py` | Heatmaps, networks, top edges, sector summary and λ path for the stock results. |

Interface of `glasso.py`:

```python
Theta = glasso_solve(S, lam, penalize_diagonal=True, **kwargs)
```

- `S`: symmetric p × p array (S = XᵀX / n); `lam`: penalty λ > 0.
- Solves max over Θ ≻ 0 of log det Θ − tr(SΘ) − λ Σᵢⱼ |Θᵢⱼ|.
  With `penalize_diagonal=False` the diagonal is not penalized (scikit-learn's convention).
- Returns the p × p precision matrix Θ, with exact zeros where the solution is zero.

Every fitting function takes `solver="team"` (default, `glasso.py`) or
`"paper"` / `"fast"` (`glasso_reference.py`).

```bash
cd glasso_project/glasso_implementation
python glasso_alg1.py --returns ../data/1wk_2005_2026/returns.csv --lam 0.404
python glasso_alg2.py --returns ../data/1wk_2005_2026/returns.csv --lam 0.181 --remove-market
python bench_glasso.py --outdir bench          # ~3 min (--quick: ~10 s)
```

## S&P 500 analysis (`glasso_project/sp500_analysis.py`)

Fits the graphical lasso to ~500 S&P 500 stocks in two settings, market in
(S = sample correlation) and market removed (first principal component
projected out), and compares our solver with scikit-learn. λ is chosen so
that 1% of all pairs are connected (~1,200 edges for p = 492).

`prices.csv` / `returns.csv` for this dataset are not in git (~25 MB).
Recreate them with (zsh: use `${=T}` instead of `$T`):

```bash
T=$(python -c "import pandas as pd; print(' '.join(pd.read_csv('glasso_project/data/sp500_meta/constituents.csv').Symbol.str.replace('.','-',regex=False)))")
python -m glasso_project.data_pipeline.download --tickers $T --interval 1d --start 2021-11-20 --end 2026-11-20 --name sp500_1d_2021_2026
python -m glasso_project.data_pipeline.analyze sp500_1d_2021_2026
python -m glasso_project.sp500_analysis
```

Outputs go to `data/sp500_1d_2021_2026/glasso_compare/`: `summary.json`,
`path.csv`, `comparison.csv` (our solver vs sklearn), `sector_summary.csv`,
`hubs.csv`, `edges_{market_in,market_removed}.csv`, and `plots/` (λ path,
solver comparison, partial-correlation heatmaps, sector block density,
networks, degree distribution).

## Data pipeline

Each step reads the previous step's files from `glasso_project/data/<dataset>/`,
so steps can run on their own.

| Step | Command | Reads | Writes |
|---|---|---|---|
| 1. Download | `python -m glasso_project.data_pipeline.download` | Yahoo Finance | `prices.csv`, `meta.json` |
| 2. Analyze | `python -m glasso_project.data_pipeline.analyze <dataset>` | `prices.csv` | `returns.csv`, `summary_stats.csv` |
| 3. Plot | `python -m glasso_project.data_pipeline.plot <dataset>` | the above | `plots/01–07*.png` |
| All three | `python -m glasso_project.data_pipeline.data_review [...]` | | |

A dataset is named `<interval>_<startyear>_<endyear>`, for example
`1wk_2005_2026`. Useful options:

```bash
# download
--interval 1d|1wk|1mo       --start 2005-01-01   --end 2026-11-20
--tickers AAPL MSFT ...      --name my_dataset    --force   # overwrite existing
# analyze
--simple                     # simple returns instead of log returns
--max-missing 0.05           # drop tickers missing more than this fraction of data
# plot
--only 1 5                   # make only figures 01 and 05
--window 52                  # rolling window in periods (default 60 / 26 / 12 for 1d / 1wk / 1mo)
```

Each module also documents its options in `--help`.

### Data-review figures (`data/<dataset>/plots/`)

| Figure | Shows |
|---|---|
| `01_prices` | Prices rebased to 100, log scale, colored by sector |
| `02_returns_timeseries` | Returns over time and cross-sectional rolling volatility |
| `03_distributions` | Pooled standardized returns vs N(0,1), normal Q-Q plot, excess kurtosis per stock |
| `04_summary_stats` | Annualized return, volatility, kurtosis per stock |
| `05_correlation` | Sample correlation matrix, ordered by sector |
| `06_eigenspectrum` | Correlation eigenvalues with the Marchenko–Pastur noise band; loadings of the top 3 eigenvectors |
| `07_rolling_correlation` | Average pairwise correlation over a rolling window |

## Baseline: scikit-learn graphical lasso

```bash
python -m glasso_project.baseline_glasso <dataset>                  # alpha by 5-fold CV
python -m glasso_project.baseline_glasso <dataset> --alpha 0.3      # fixed alpha
python -m glasso_project.baseline_glasso <dataset> --show-min 0.1   # hide weak edges in the network plot only
```

Returns are z-scored, so the input S is the sample correlation matrix and α is
unit-free. By default α is chosen by 5-fold cross-validation with contiguous
time blocks, maximizing the held-out Gaussian log-likelihood; this tends to
keep many weak edges, so use `--alpha` for a sparser graph. Outputs go to
`data/<dataset>/glasso_sklearn/` (precision matrix, partial correlations,
edges, path, summary with KKT check, plots).

**Penalty convention.** sklearn penalizes only the off-diagonal entries of Θ;
Friedman et al. also penalize the diagonal (W starts at S + λI). Our
`glasso.py` supports both (`penalize_diagonal`), and the S&P 500 comparison
uses sklearn's convention so the two solve the same problem.

**Solver tolerance.** We set `enet_tol=1e-7`. With sklearn's default (1e-4),
the solver stalls short of the optimum at some α (KKT violations around 3e-3).

## Network plots

`network_plot.draw_network` draws every graph on the same layout and scale:
fixed node positions by sector (a dropped ticker leaves an empty grey circle),
and edge width/opacity on a fixed |ρ| scale (red positive, blue negative).

```python
from glasso_project.network_plot import draw_network
draw_network(edges_df, layout="clusters", title="my glasso, α=0.2", fname="net.png")
```

## Repository layout

```
glasso_project/
├── data_pipeline/
│   ├── config.py          # 30-stock tickers, sectors, paths, periods per year
│   ├── download.py        # step 1
│   ├── analyze.py         # step 2
│   ├── plot.py            # step 3
│   └── data_review.py     # runs steps 1-3
├── glasso_implementation/ # our glasso + Witten et al. Algorithms 1 and 2 + benchmarks
├── sp500_analysis.py      # 492-stock analysis: our solver vs sklearn
├── baseline_glasso.py     # sklearn reference fit
├── network_plot.py        # standardized network drawing
└── data/
    ├── 1d_2019_2026/        # 30 stocks, daily, 2019-01-03 → 2026-11-19 (n=1982)
    ├── 1wk_2005_2026/       # 30 stocks, weekly, 2005-01-08 → 2026-11-14 (n=1141)
    ├── sp500_meta/          # S&P 500 constituents and GICS sectors
    └── sp500_1d_2021_2026/  # 492 stocks, daily (results only; prices/returns not in git)
```

**30-stock universe** (`data_pipeline/config.py`): Tech (AAPL MSFT NVDA ORCL
INTC), Financials (JPM BAC GS MS WFC), Energy (XOM CVX COP SLB), Health (JNJ
PFE MRK UNH ABT), Staples (PG KO PEP WMT), Industrials (CAT BA GE UPS),
Utilities (DUK SO NEE).

**Data.** Adjusted closes from Yahoo Finance via `yfinance`. Yahoo revises
adjusted prices over time, so the 30-stock CSVs are committed for
reproducibility; `meta.json` records when each dataset was downloaded.

## Notes on the data

- **Returns are heavy-tailed.** For the 492 stocks, the median excess kurtosis
  is 5.6 and Jarque–Bera rejects normality for every stock; a Laplace or
  Student-t fits the pooled returns much better than a normal. The glasso
  likelihood is Gaussian, so a zero in Θ̂ means zero *partial correlation*,
  not necessarily conditional independence.
- **A market factor dominates.** The top eigenvalue explains a large share of
  the variance and spreads small cross-sector edges across Θ̂, so we also fit
  with the first principal component removed.
- **Correlation changes over time.** Average pairwise correlation (30 stocks)
  ranges from about 0.07 to 0.8, with peaks in 2008, 2011, 2020 and 2022.

## References

- J. Friedman, T. Hastie, R. Tibshirani. *Sparse inverse covariance estimation
  with the graphical lasso.* Biostatistics 9(3), 432–441, 2008.
- D. M. Witten, J. H. Friedman, N. Simon. *New insights and faster computations
  for the graphical lasso.* J. Comput. Graph. Stat. 20(4), 892–900, 2011.
- F. Pedregosa et al. *Scikit-learn: Machine learning in Python.* JMLR 12, 2011.
