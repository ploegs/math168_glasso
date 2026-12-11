"""Graphical lasso on ~500 S&P 500 stocks: the team's solver vs scikit-learn.

Run from the PROJECT folder (the one containing glasso_project/):

    python -m glasso_project.sp500_analysis                       # dataset sp500_1d_2021_2026
    python -m glasso_project.sp500_analysis --density 0.02        # denser graphs

Data: daily log returns of the current S&P 500 constituents (data/<dataset>/returns.csv, made by
the data pipeline), GICS sectors from data/sp500_meta/constituents.csv
(from https://github.com/datasets/s-and-p-500-companies). prices.csv / returns.csv are not in git
(~25 MB); recreate them with (zsh: use ${=T} instead of $T):

    T=$(python -c "import pandas as pd; print(' '.join(pd.read_csv('glasso_project/data/sp500_meta/constituents.csv').Symbol.str.replace('.','-',regex=False)))")
    python -m glasso_project.data_pipeline.download --tickers $T --interval 1d --start 2021-11-20 --end 2026-11-20 --name sp500_1d_2021_2026
    python -m glasso_project.data_pipeline.analyze sp500_1d_2021_2026
    python -m glasso_project.sp500_analysis
    python -m glasso_project.sp500_analysis --networks-only      # only redraw the network plots

Two settings, as in glasso_implementation/make_plots.py:
  * market in:      S = sample correlation matrix
  * market removed: first principal component projected out first (glasso_alg1.empirical_cov)
For each, lam is chosen so the graph connects DENSITY of all pairs (default 1%, ~1,200 edges for
p = 492, mean degree ~5); the two graphs then have the same number of edges.

Both solvers solve the SAME problem: sklearn's convention, diagonal of Theta not penalized
(the team solver is run with penalize_diagonal=False, through Witten-Friedman-Simon Algorithm 1).

Cost: sklearn is used for the regularization path and for choosing lam (a few seconds per fit);
the team solver (pure Python inner loop, O(p^3) per sweep) is run only at the chosen lams
(a few minutes each at p ~ 500).

Writes data/<dataset>/glasso_compare/: summary.json, path.csv, comparison.csv, sector_summary.csv,
edges_{market_in,market_removed}.csv, hubs.csv, plots/*.png
"""
import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.covariance import graphical_lasso as sk_glasso

from glasso_project.data_pipeline.config import DATA, dataset_dir

sys.path.insert(0, str(Path(__file__).resolve().parent / "glasso_implementation"))
import glasso as team  # noqa: E402  (the team's solver)
from glasso_alg1 import algorithm1, empirical_cov  # noqa: E402

ENET_TOL = 1e-7          # sklearn's default 1e-4 stops short of the optimum (see baseline_glasso.py)
ZERO = 1e-8              # |Theta_ij| above this counts as an edge
SETTINGS = [("market_in", False), ("market_removed", True)]


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def load_sectors(tickers):
    c = pd.read_csv(DATA / "sp500_meta" / "constituents.csv")
    c["Symbol"] = c.Symbol.str.replace(".", "-", regex=False)
    m = dict(zip(c.Symbol, c["GICS Sector"]))
    return np.array([m.get(t, "Unknown") for t in tickers])


def fit_sklearn(S, lam):
    t = time.time()
    _, th = sk_glasso(S, alpha=lam, max_iter=1000, enet_tol=ENET_TOL)
    return th, time.time() - t


def n_edges(th):
    return int((np.abs(np.triu(th, 1)) > ZERO).sum())


def edge_mask(th):
    m = np.abs(th) > ZERO
    np.fill_diagonal(m, False)
    return m


def within_share(mask, sec):
    same = sec[:, None] == sec[None, :]
    iu = np.triu_indices(len(sec), 1)
    e = mask[iu]
    return float(same[iu][e].mean()) if e.any() else np.nan


def random_within_share(sec):
    p = len(sec)
    _, counts = np.unique(sec, return_counts=True)
    return float((counts * (counts - 1) / 2).sum() / (p * (p - 1) / 2))


def lam_for_edges(S, target, lo, hi, iters=14):
    """Bisection on lam (more lam -> fewer edges) with sklearn; returns the closest lam found."""
    best = None
    for _ in range(iters):
        mid = np.sqrt(lo * hi)                       # bisect on the log scale
        e = n_edges(fit_sklearn(S, mid)[0])
        if best is None or abs(e - target) < abs(best[1] - target):
            best = (mid, e)
        if e > target:
            lo = mid
        else:
            hi = mid
        if abs(e - target) <= 0.01 * target:
            break
    return round(best[0], 4)


def edge_table(P, mask, tickers, sec):
    i, j = np.where(np.triu(mask, 1))
    e = pd.DataFrame({"a": tickers[i], "b": tickers[j], "sector_a": sec[i], "sector_b": sec[j],
                      "partial_corr": P[i, j]})
    e["same_sector"] = e.sector_a == e.sector_b
    return e.reindex(e.partial_corr.abs().sort_values(ascending=False).index).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# main analysis
# --------------------------------------------------------------------------- #
def run(dataset, density, n_path):
    d = dataset_dir(dataset)
    out = d / "glasso_compare"
    (out / "plots").mkdir(parents=True, exist_ok=True)

    R = pd.read_csv(d / "returns.csv", index_col=0, parse_dates=True)
    tickers = np.array(R.columns)
    sec = load_sectors(tickers)
    order = np.lexsort((tickers, sec))              # sort by sector, then ticker
    R, tickers, sec = R.iloc[:, order], tickers[order], sec[order]
    n, p = R.shape
    n_pairs = p * (p - 1) // 2
    target = round(density * n_pairs)
    base = random_within_share(sec)
    print(f"[{dataset}] n={n} days x p={p} tickers, {R.index[0].date()} -> {R.index[-1].date()}; "
          f"{len(set(sec))} sectors; target {target} edges ({density:.1%} of {n_pairs} pairs)")

    S_all = {name: empirical_cov(R, market=mkt) for name, mkt in SETTINGS}

    # ---- 1. regularization path (sklearn) -------------------------------------------------
    path_rows = []
    for name, S in S_all.items():
        amax = np.abs(S - np.diag(np.diag(S))).max()
        lams = np.geomspace(0.98 * amax, 0.25 * np.quantile(np.abs(S[np.triu_indices(p, 1)]), 0.99), n_path)
        for lam in lams:
            try:
                th, t = fit_sklearn(S, lam)
            except FloatingPointError as err:        # S is nearly singular (e.g. GOOG/GOOGL)
                print(f"  path {name:15s} lam={lam:.3f}: sklearn failed ({err}); path stops here")
                break
            m = edge_mask(th)
            path_rows.append(dict(setting=name, lam=lam, n_edges=int(m.sum() // 2),
                                  within_sector_share=within_share(m, sec),
                                  isolated=int((m.sum(1) == 0).sum()), seconds=t))
            print(f"  path {name:15s} lam={lam:.3f}: {path_rows[-1]['n_edges']:6d} edges, "
                  f"{t:5.1f}s", flush=True)
    path = pd.DataFrame(path_rows)
    path.to_csv(out / "path.csv", index=False)

    # ---- 2. choose lam for the target edge count, then fit both solvers -----------------------
    results, comp_rows = {}, []
    for name, S in S_all.items():
        pp = path[path.setting == name].sort_values("lam")
        above = pp[pp.n_edges > target]
        below = pp[pp.n_edges <= target]
        lo = above.lam.max() if len(above) else pp.lam.min() / 2
        hi = below.lam.min() if len(below) else pp.lam.max()
        lam = lam_for_edges(S, target, lo, hi)

        th_sk, t_sk = fit_sklearn(S, lam)
        print(f"  {name}: lam={lam} -> sklearn {n_edges(th_sk)} edges in {t_sk:.1f}s; "
              f"running team solver ...", flush=True)
        t = time.time()
        th_tm, isolated = algorithm1(S, lam, penalize_diagonal=False, solver="team")
        t_tm = time.time() - t

        m_sk, m_tm = edge_mask(th_sk), edge_mask(th_tm)
        union = (m_sk | m_tm).sum()
        row = dict(
            setting=name, lam=lam,
            edges_team=int(m_tm.sum() // 2), edges_sklearn=int(m_sk.sum() // 2),
            edge_jaccard=float((m_sk & m_tm).sum() / union) if union else 1.0,
            edges_only_team=int((m_tm & ~m_sk).sum() // 2), edges_only_sklearn=int((m_sk & ~m_tm).sum() // 2),
            max_abs_theta_diff=float(np.abs(th_sk - th_tm).max()),
            max_abs_partial_corr_diff=float(np.abs(team.partial_corr(th_sk) - team.partial_corr(th_tm)).max()),
            objective_team=team.objective(S, th_tm, lam, False),
            objective_sklearn=team.objective(S, th_sk, lam, False),
            kkt_team=team.kkt_violation(S, th_tm, lam, False),
            kkt_sklearn=team.kkt_violation(S, th_sk, lam, False),
            seconds_team=t_tm, seconds_sklearn=t_sk,
            isolated_screened_by_alg1=int(isolated.sum()),
        )
        comp_rows.append(row)
        print("   ", {k: (f"{v:.3g}" if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
        results[name] = dict(S=S, lam=lam, theta=th_tm, theta_sk=th_sk, mask=m_tm,
                             P=team.partial_corr(th_tm))
    comp = pd.DataFrame(comp_rows)
    comp.to_csv(out / "comparison.csv", index=False)

    # ---- 3. structure of the team solver's graphs -------------------------------------------
    sectors = sorted(set(sec))
    sec_rows, hub_rows, summary = [], [], dict(dataset=dataset, n=n, p=p, density_target=density,
                                                within_sector_share_if_random=base, settings={})
    for name, res in results.items():
        m, P = res["mask"], res["P"]
        e = edge_table(P, m, tickers, sec)
        e.to_csv(out / f"edges_{name}.csv", index=False)
        deg = m.sum(1)
        G = nx.from_numpy_array(m.astype(int))
        comps = sorted((len(c) for c in nx.connected_components(G)), reverse=True)
        summary["settings"][name] = dict(
            lam=res["lam"], n_edges=len(e), density=len(e) / n_pairs,
            within_sector_share=float(e.same_sector.mean()),
            negative_edges=int((e.partial_corr < 0).sum()),
            mean_abs_pcorr_within=float(e[e.same_sector].partial_corr.abs().mean()),
            mean_abs_pcorr_cross=float(e[~e.same_sector].partial_corr.abs().mean()),
            isolated_nodes=int((deg == 0).sum()), largest_component=comps[0],
            n_components_excl_isolated=sum(c > 1 for c in comps),
            top_edges=e.head(15)[["a", "b", "partial_corr"]].round(3).values.tolist())
        for s in sectors:
            idx = sec == s
            k = idx.sum()
            within = np.triu(m[np.ix_(idx, idx)], 1).sum()
            sec_rows.append(dict(setting=name, sector=s, n_stocks=int(k), within_edges=int(within),
                                 within_density=within / (k * (k - 1) / 2) if k > 1 else np.nan,
                                 edges_leaving=int(m[np.ix_(idx, ~idx)].sum()),
                                 mean_degree=float(deg[idx].mean())))
        for i in np.argsort(-deg)[:15]:
            hub_rows.append(dict(setting=name, ticker=tickers[i], sector=sec[i], degree=int(deg[i])))
        res.update(edges=e, deg=deg)
    pd.DataFrame(sec_rows).to_csv(out / "sector_summary.csv", index=False)
    pd.DataFrame(hub_rows).to_csv(out / "hubs.csv", index=False)
    summary["comparison"] = comp.to_dict(orient="records")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    # ---- 4. plots ----------------------------------------------------------------------------
    plot_path(path, comp, target, base, out / "plots" / "01_path.png")
    plot_solver_comparison(results, comp, out / "plots" / "02_team_vs_sklearn.png")
    plot_heatmaps(results, sec, out / "plots" / "03_partial_corr_heatmaps.png")
    plot_sector_blocks(results, sec, sectors, out / "plots" / "04_sector_block_density.png")
    for name, res in results.items():
        plot_network(res, tickers, sec, sectors, name, out / "plots" / f"05_network_{name}.png")
    plot_degrees(results, out / "plots" / "06_degree_distribution.png")

    for name, s in summary["settings"].items():
        print(f"\n{name}: lam={s['lam']}, {s['n_edges']} edges, within-sector {s['within_sector_share']:.1%} "
              f"(random {base:.1%}), negative {s['negative_edges']}, isolated {s['isolated_nodes']}, "
              f"largest component {s['largest_component']}")
        print("  strongest:", ", ".join(f"{a}-{b} {w:+.2f}" for a, b, w in s["top_edges"][:8]))
    print(f"\nOutputs in {out}")


# --------------------------------------------------------------------------- #
# plots
# --------------------------------------------------------------------------- #
LABEL = {"market_in": "market in", "market_removed": "market removed"}
NODE_SPACING = 2.5       # spring-layout k, in units of 1/sqrt(#nodes); larger = nodes farther apart


def replot_networks(dataset):
    """Redraw only the network figures from the saved edges_*.csv / summary.json (no refitting)."""
    d = dataset_dir(dataset)
    out = d / "glasso_compare"
    tickers = np.array(pd.read_csv(d / "returns.csv", index_col=0, nrows=1).columns)
    sec = load_sectors(tickers)
    order = np.lexsort((tickers, sec))
    tickers, sec = tickers[order], sec[order]
    idx = {t: i for i, t in enumerate(tickers)}
    sectors = sorted(set(sec))
    summary = json.loads((out / "summary.json").read_text())
    for name, _ in SETTINGS:
        e = pd.read_csv(out / f"edges_{name}.csv")
        p = len(tickers)
        m, P = np.zeros((p, p), bool), np.eye(p)
        a, b = e.a.map(idx).values, e.b.map(idx).values
        m[a, b] = m[b, a] = True
        P[a, b] = P[b, a] = e.partial_corr.values
        res = dict(mask=m, P=P, deg=m.sum(1), lam=summary["settings"][name]["lam"])
        plot_network(res, tickers, sec, sectors, name, out / "plots" / f"05_network_{name}.png")
        print(f"redrew {out / 'plots' / f'05_network_{name}.png'}")


def sector_colors(sectors):
    cmap = plt.get_cmap("tab20")
    return {s: cmap(2 * i % 20 + (i >= 10)) for i, s in enumerate(sectors)}


def plot_path(path, comp, target, base, fname):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for c, (name, g) in zip(["C0", "C3"], path.groupby("setting", sort=False)):
        lam = comp.set_index("setting").lam[name]
        axes[0].loglog(g.lam, g.n_edges.clip(lower=1), "o-", color=c, label=LABEL[name])
        axes[0].axvline(lam, color=c, ls=":")
        axes[1].semilogx(g.lam, g.within_sector_share, "o-", color=c, label=LABEL[name])
        axes[1].axvline(lam, color=c, ls=":")
    axes[0].axhline(target, color="gray", ls="--", label=f"target ({target} edges)")
    axes[0].set(xlabel="λ", ylabel="# edges", title="Regularization path (sklearn)")
    axes[1].axhline(base, color="gray", ls="--", label=f"random graph ({base:.1%})")
    axes[1].set(xlabel="λ", ylabel="within-sector share of edges", ylim=(0, 1.02),
                title="Share of edges inside a GICS sector")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fname, dpi=150); plt.close(fig)


def plot_solver_comparison(results, comp, fname):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for ax, (name, res) in zip(axes[:2], results.items()):
        iu = np.triu_indices(len(res["P"]), 1)
        a, b = team.partial_corr(res["theta_sk"])[iu], res["P"][iu]
        nz = (np.abs(a) > 0) | (np.abs(b) > 0)
        ax.scatter(a[nz], b[nz], s=4, alpha=0.5)
        lim = np.abs(np.r_[a[nz], b[nz]]).max() * 1.05
        ax.plot([-lim, lim], [-lim, lim], "k--", lw=0.8)
        r = comp.set_index("setting").loc[name]
        ax.set(xlabel="sklearn partial correlation", ylabel="team solver partial correlation",
               title=f"{LABEL[name]}, λ={r.lam:.3f}\nmax |Δρ| = {r.max_abs_partial_corr_diff:.1e}, "
                     f"edge Jaccard = {r.edge_jaccard:.3f}")
    x = np.arange(len(comp))
    axes[2].bar(x - 0.2, comp.seconds_team, 0.4, label="team (Algorithm 1 + glasso.py)")
    axes[2].bar(x + 0.2, comp.seconds_sklearn, 0.4, label="sklearn")
    axes[2].set_xticks(x, [LABEL[s] for s in comp.setting])
    axes[2].set_yscale("log"); axes[2].set_ylabel("seconds (one fit)"); axes[2].legend(fontsize=8)
    axes[2].set_title(f"Run time, p = {len(results['market_in']['P'])}")
    fig.tight_layout(); fig.savefig(fname, dpi=150); plt.close(fig)


def _sector_ticks(ax, sec):
    bounds = np.r_[0, np.flatnonzero(sec[1:] != sec[:-1]) + 1, len(sec)]
    for b in bounds[1:-1]:
        ax.axhline(b - 0.5, color="k", lw=0.4); ax.axvline(b - 0.5, color="k", lw=0.4)
    mids = (bounds[:-1] + bounds[1:]) / 2
    names = [sec[b] for b in bounds[:-1]]
    ax.set_xticks(mids, names, rotation=90, fontsize=7); ax.set_yticks(mids, names, fontsize=7)


def plot_heatmaps(results, sec, fname):
    S = results["market_in"]["S"].copy()
    panels = [(S, "Sample correlation", None)]
    for name, res in results.items():
        P = res["P"].copy()
        panels.append((P, f"Partial correlation, {LABEL[name]} (λ={res['lam']:.3f})", 0.15))
    fig, axes = plt.subplots(1, 3, figsize=(21, 7.2))
    for ax, (M, title, lim) in zip(axes, panels):
        M = M.copy(); np.fill_diagonal(M, np.nan)
        lim = lim or np.nanmax(np.abs(M))
        im = ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
        _sector_ticks(ax, sec); ax.set_title(title, fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.7)
    fig.tight_layout(); fig.savefig(fname, dpi=150); plt.close(fig)


def plot_sector_blocks(results, sec, sectors, fname):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    for ax, (name, res) in zip(axes, results.items()):
        m = res["mask"]
        D = np.zeros((len(sectors), len(sectors)))
        for a, sa in enumerate(sectors):
            for b, sb in enumerate(sectors):
                ia, ib = sec == sa, sec == sb
                block = m[np.ix_(ia, ib)]
                pairs = ia.sum() * (ia.sum() - 1) if a == b else ia.sum() * ib.sum()
                D[a, b] = block.sum() / pairs if pairs else 0
        im = ax.imshow(D, cmap="viridis")
        ax.set_xticks(range(len(sectors)), sectors, rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(len(sectors)), sectors, fontsize=8)
        for a in range(len(sectors)):
            for b in range(len(sectors)):
                ax.text(b, a, f"{100 * D[a, b]:.1f}", ha="center", va="center", fontsize=6,
                        color="w" if D[a, b] < D.max() / 2 else "k")
        ax.set_title(f"Edge density between sectors (%), {LABEL[name]}, λ={res['lam']:.3f}", fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.75)
    fig.tight_layout(); fig.savefig(fname, dpi=150); plt.close(fig)


def plot_network(res, tickers, sec, sectors, name, fname):
    m, P, deg = res["mask"], res["P"], res["deg"]
    keep = np.flatnonzero(deg > 0)
    G = nx.Graph()
    G.add_nodes_from(keep)
    i, j = np.where(np.triu(m, 1))
    G.add_weighted_edges_from((a, b, abs(P[a, b])) for a, b in zip(i, j))
    pos = nx.spring_layout(G, weight="weight", seed=0, k=NODE_SPACING / np.sqrt(len(keep)), iterations=300)
    col = sector_colors(sectors)
    fig, ax = plt.subplots(figsize=(15, 15))
    w = np.array([G[a][b]["weight"] for a, b in G.edges()])
    neg = np.array([P[a, b] < 0 for a, b in G.edges()])
    edges = list(G.edges())
    for mask_, style, color in [(~neg, "solid", "0.35"), (neg, "dashed", "tab:red")]:
        el = [e for e, k in zip(edges, mask_) if k]
        if el:
            nx.draw_networkx_edges(G, pos, edgelist=el, width=0.3 + 6 * w[mask_], alpha=0.35,
                                   style=style, edge_color=color, ax=ax)
    nx.draw_networkx_nodes(G, pos, node_size=18 + 6 * deg[keep], ax=ax,
                           node_color=[col[sec[k]] for k in keep], linewidths=0.3, edgecolors="k")
    for s in sectors:
        ax.scatter([], [], color=col[s], label=f"{s} ({(sec == s).sum()})")
    ax.plot([], [], color="0.35", label="positive partial corr.")
    ax.plot([], [], color="tab:red", ls="--", label="negative partial corr.")
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    ax.set_title(f"Team glasso, {LABEL[name]}, λ={res['lam']:.3f}: {len(edges)} edges, "
                 f"{len(tickers) - len(keep)} isolated stocks not drawn; node size = degree",
                 fontsize=11)
    ax.axis("off"); fig.tight_layout(); fig.savefig(fname, dpi=130); plt.close(fig)


def plot_degrees(results, fname):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    mx = max(r["deg"].max() for r in results.values())
    bins = np.arange(mx + 2) - 0.5
    for c, (name, res) in zip(["C0", "C3"], results.items()):
        ax.hist(res["deg"], bins=bins, alpha=0.5, color=c, label=f"{LABEL[name]} (mean {res['deg'].mean():.1f})")
    ax.set(xlabel="degree", ylabel="# stocks", title="Degree distribution (team solver)")
    ax.legend(); fig.tight_layout(); fig.savefig(fname, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="sp500_1d_2021_2026")
    ap.add_argument("--density", type=float, default=0.01, help="fraction of pairs connected (default 0.01)")
    ap.add_argument("--n-path", type=int, default=14, help="lam values on the sklearn path")
    ap.add_argument("--networks-only", action="store_true",
                    help="only redraw the network plots from saved results (no refitting)")
    a = ap.parse_args()
    if a.networks_only:
        replot_networks(a.dataset)
    else:
        run(a.dataset, a.density, a.n_path)


if __name__ == "__main__":
    main()
