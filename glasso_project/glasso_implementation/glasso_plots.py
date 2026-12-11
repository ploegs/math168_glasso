"""
Plots for reading graphical lasso results on stock returns.
Works with glasso_alg1.py (Witten, Friedman & Simon 2011, Algorithm 1). Every function that
fits the glasso takes solver= ("team" = glasso.py, the default; "paper"/"fast" = the reference
implementation in glasso_reference.py).

    from glasso_plots import *
    fig = plot_network(Theta, names)                 # sector-grouped network
    fig = plot_heatmaps(S, Theta, names)             # correlation vs partial correlation
    fig = plot_top_edges(Theta, names)               # strongest edges, within vs cross sector
    fig = plot_sector_links(Theta, names)            # sector x sector link strength
    fig = plot_lambda_path({"market in": S1, "market removed": S2})
    sector_summary(Theta, names)                     # within- vs cross-sector edge table

Each function returns a matplotlib Figure. Save one with fig.savefig("x.png", dpi=150).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

try:                                         # imported as part of the glasso_implementation package
    from .glasso_alg1 import algorithm1, empirical_cov
except ImportError:                          # run as a script from this folder
    from glasso_alg1 import algorithm1, empirical_cov

# --------------------------------------------------------------------------- #
# Style
# --------------------------------------------------------------------------- #
# Background, text and axis colors.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# Categorical slots, fixed order (never cycled). Sectors take them in this order.
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
OTHER = "#b5b3ab"

# Diverging: blue (positive) <-> gray midpoint <-> red (negative)
DIVERGING = LinearSegmentedColormap.from_list(
    "pcorr", ["#b32d2d", "#e34948", "#f2a5a4", "#f0efec", "#9ec5f4", "#3987e5", "#104281"]
)
# Sequential: one hue, light -> dark
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "seq", ["#f0efec", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
)

# Apply the style to every figure made after this module is imported.
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
})

# --------------------------------------------------------------------------- #
# Sectors
# --------------------------------------------------------------------------- #
# Sector of each default ticker (tickers not listed are drawn as "Other").
SECTORS = {
    "AAPL": "Tech", "MSFT": "Tech", "NVDA": "Tech", "GOOGL": "Tech", "META": "Tech", "ORCL": "Tech",
    "JPM": "Financials", "BAC": "Financials", "GS": "Financials", "MS": "Financials",
    "WFC": "Financials", "BLK": "Financials",
    "XOM": "Energy", "CVX": "Energy", "COP": "Energy", "SLB": "Energy",
    "JNJ": "Health care", "PFE": "Health care", "MRK": "Health care", "UNH": "Health care",
    "ABBV": "Health care",
    "PG": "Staples", "KO": "Staples", "PEP": "Staples", "WMT": "Staples", "COST": "Staples",
    "NEE": "Utilities", "DUK": "Utilities", "SO": "Utilities",
    "CAT": "Industrials", "DE": "Industrials", "HON": "Industrials", "GE": "Industrials",
    # tickers in the repo's weekly data that are not in the default list
    "ABT": "Health care", "BA": "Industrials", "INTC": "Tech", "UPS": "Industrials",
}


def sector_of(names, sectors=None):
    """Sector label per ticker; anything not in the map becomes 'Other'."""
    sectors = sectors or SECTORS
    return [sectors.get(n, "Other") for n in names]


def sector_colors(secs):
    """Map each sector to a fixed slot, in order of first appearance. More than 8 -> 'Other' gray."""
    order = [s for s in dict.fromkeys(secs) if s != "Other"]
    cmap = {s: SLOTS[i] if i < len(SLOTS) else OTHER for i, s in enumerate(order)}
    cmap["Other"] = OTHER
    return cmap


def _sector_order(names, sectors=None):
    """Indices that group tickers by sector (keeping the original order within a sector)."""
    secs = sector_of(names, sectors)
    first = {s: i for i, s in reversed(list(enumerate(secs)))}
    return sorted(range(len(names)), key=lambda i: (first[secs[i]], i))


def partial_corr(Theta):
    """Partial correlations from the precision matrix: -Theta_ij / sqrt(Theta_ii * Theta_jj)."""
    d = np.sqrt(np.diag(Theta))
    P = -Theta / np.outer(d, d)
    np.fill_diagonal(P, 1.0)
    return P


def _edge_list(Theta, names, sectors=None, tol=1e-8):
    """All nonzero edges as a table (a, b, partial_corr, sectors), strongest first."""
    P = partial_corr(Theta)
    secs = sector_of(names, sectors)
    rows = [                                  # one row per nonzero pair (i < j)
        (names[i], names[j], P[i, j], secs[i], secs[j])
        for i in range(len(names)) for j in range(i + 1, len(names))
        if abs(Theta[i, j]) > tol
    ]
    df = pd.DataFrame(rows, columns=["a", "b", "partial_corr", "sector_a", "sector_b"])
    df["within_sector"] = (df.sector_a == df.sector_b) & (df.sector_a != "Other")
    # sort by |partial correlation|, largest first
    return df.reindex(df.partial_corr.abs().sort_values(ascending=False).index).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 1. Network
# --------------------------------------------------------------------------- #
def plot_network(Theta, names, sectors=None, min_abs=0.0, title=None, ax=None):
    """
    Nodes on a circle, grouped by sector (sector names printed beside each group, so
    identity never rests on color alone). Edge width ~ |partial correlation|.
    Positive edges solid, negative edges dashed. Isolated nodes are hollow.
    Short chords near the rim = within-sector links; chords across the middle = cross-sector.
    min_abs hides weaker edges to declutter (e.g. 0.05).
    """
    # Reorder tickers so each sector's stocks sit next to each other on the circle.
    order = _sector_order(names, sectors)
    names_o = [names[i] for i in order]
    Th = Theta[np.ix_(order, order)]
    P = partial_corr(Th)
    secs = sector_of(names_o, sectors)
    colors = sector_colors(secs)
    p = len(names_o)

    # positions: evenly around a circle, with a small gap between sectors
    gaps = [0] + [1 if secs[i] != secs[i - 1] else 0 for i in range(1, p)]
    slots = np.cumsum(np.ones(p) + 0.8 * np.array(gaps)) - 1
    ang = np.pi / 2 - 2 * np.pi * slots / (slots[-1] + 1.8)
    xy = np.c_[np.cos(ang), np.sin(ang)]

    if ax is None:                            # draw on a new figure unless an axis was given
        fig, ax = plt.subplots(figsize=(9, 9))
    fig = ax.figure
    ax.set_aspect("equal")
    ax.axis("off")

    # edges, weakest first so strong ones sit on top
    iu = [(i, j) for i in range(p) for j in range(i + 1, p) if abs(Th[i, j]) > 1e-8 and abs(P[i, j]) >= min_abs]
    if iu:
        mx = max(abs(P[i, j]) for i, j in iu)
        for i, j in sorted(iu, key=lambda e: abs(P[e])):
            w = abs(P[i, j]) / mx             # 0..1: line width and opacity grow with strength
            ax.plot(*xy[[i, j]].T, color=INK_2, lw=0.4 + 4.6 * w, alpha=0.15 + 0.7 * w,
                    ls="-" if P[i, j] > 0 else (0, (3, 2)), solid_capstyle="round", zorder=1)

    # nodes (hollow if isolated), with ticker labels just outside the circle
    degree = np.array([sum(abs(Th[i, j]) > 1e-8 for j in range(p) if j != i) for i in range(p)])
    for k in range(p):
        c = colors[secs[k]]
        iso = degree[k] == 0
        ax.scatter(*xy[k], s=170, color=SURFACE if iso else c, edgecolor=c, linewidth=2.2 if iso else 2,
                   zorder=3)
        r = 1.09
        x, y = r * xy[k]
        ha = "left" if x > 0.02 else ("right" if x < -0.02 else "center")
        ax.text(x, y, names_o[k], ha=ha, va="center", fontsize=9, color=INK, zorder=4)

    # sector labels, outside the ticker ring, at each group's middle
    for s in dict.fromkeys(secs):
        idx = [k for k in range(p) if secs[k] == s]
        a = np.arctan2(*xy[idx].mean(0)[::-1])
        x, y = 1.33 * np.cos(a), 1.33 * np.sin(a)
        ax.text(x, y, s, ha="center", va="center", fontsize=10, fontweight="bold", color=colors[s])

    # title and legend
    n_edges = len(iu)
    ax.set_title(title or f"Graphical lasso network: {n_edges} edges, {int((degree == 0).sum())} isolated",
                 loc="left", pad=12)
    legend = [Line2D([], [], color=INK_2, lw=2.5, label="positive partial corr."),
              Line2D([], [], color=INK_2, lw=2.5, ls=(0, (3, 2)), label="negative partial corr."),
              Line2D([], [], marker="o", ls="", markerfacecolor=SURFACE, markeredgecolor=MUTED,
                     markersize=9, markeredgewidth=2, label="isolated node")]
    ax.legend(handles=legend, loc="lower left", bbox_to_anchor=(-0.05, -0.08), frameon=False, fontsize=9)
    lim = 1.55
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    return fig


# --------------------------------------------------------------------------- #
# 2. Heatmaps: correlation vs partial correlation
# --------------------------------------------------------------------------- #
def plot_heatmaps(S, Theta, names, sectors=None, same_scale=True, title=None):
    """
    Left: correlation (from S). Right: glasso partial correlation. Both sector-ordered.
    same_scale=True puts both on one color scale, so you see how much of the raw
    correlation the glasso explains away (gray = zero). same_scale=False gives each panel
    its own scale, which makes the weaker partial correlations easier to read.
    Diagonal blanked.
    """
    # Correlation (from S) and partial correlation (from Theta), both in sector order.
    order = _sector_order(names, sectors)
    names_o = [names[i] for i in order]
    secs = sector_of(names_o, sectors)
    d = np.sqrt(np.diag(S))
    C = (S / np.outer(d, d))[np.ix_(order, order)]
    P = partial_corr(Theta[np.ix_(order, order)])
    for M in (C, P):
        np.fill_diagonal(M, np.nan)           # blank the diagonal (always 1)
    vC, vP = np.nanmax(np.abs(C)), np.nanmax(np.abs(P))   # color-scale limits
    if same_scale:
        vC = vP = max(vC, vP)

    p = len(names_o)
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.4), constrained_layout=True)
    ims = []
    for ax, M, v, t in [(axes[0], C, vC, "Correlation"), (axes[1], P, vP, "Partial correlation (glasso)")]:
        im = ax.imshow(M, cmap=DIVERGING, vmin=-v, vmax=v, interpolation="nearest")
        ims.append(im)
        ax.set_xticks(range(p), names_o, rotation=90, fontsize=8)
        ax.set_yticks(range(p), names_o, fontsize=8)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        # sector boundaries
        for k in range(1, p):
            if secs[k] != secs[k - 1]:
                ax.axhline(k - 0.5, color=SURFACE, lw=2)
                ax.axvline(k - 0.5, color=SURFACE, lw=2)
        ax.set_title(t)
    # one shared colorbar, or one per panel
    for im, ax in ([(ims[1], axes)] if same_scale else zip(ims, axes)):
        cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.01)
        cb.outline.set_visible(False)
        cb.ax.tick_params(color=MUTED, labelcolor=INK_2)
        cb.set_label("blue = positive, red = negative, gray = 0", color=INK_2)
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    return fig


# --------------------------------------------------------------------------- #
# 3. Strongest edges
# --------------------------------------------------------------------------- #
def plot_top_edges(Theta, names, sectors=None, k=20, title=None):
    """Horizontal bars of the k strongest edges. Blue = same sector, orange = different sectors."""
    df = _edge_list(Theta, names, sectors).head(k).iloc[::-1]    # reversed so the strongest is on top
    if df.empty:
        raise ValueError("No edges: lam is large enough that every node is isolated.")
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(df) + 1.4))
    col = np.where(df.within_sector, SLOTS[0], SLOTS[1])
    y = np.arange(len(df))
    ax.barh(y, df.partial_corr, color=col, height=0.72)
    ax.set_yticks(y, [f"{a} – {b}" for a, b in zip(df.a, df.b)], fontsize=9)
    ax.tick_params(axis="y", length=0)
    ax.axvline(0, color=AXIS, lw=1)
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    for yi, v in zip(y, df.partial_corr):    # value label at the end of each bar
        ax.text(v + (0.004 if v >= 0 else -0.004), yi, f"{v:+.2f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=8, color=INK_2)
    lo = min(0, df.partial_corr.min()) * 1.25
    ax.set_xlim(lo, df.partial_corr.max() * 1.15)
    ax.set_xlabel("partial correlation")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=SLOTS[0], label="same sector"),
                       plt.Rectangle((0, 0), 1, 1, color=SLOTS[1], label="different sectors")],
              loc="lower right", frameon=False, fontsize=9)
    ax.set_title(title or f"Top {len(df)} edges by |partial correlation|")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# 4. Sector x sector
# --------------------------------------------------------------------------- #
def sector_links(Theta, names, sectors=None):
    """Mean |partial correlation| over all stock pairs in each sector pair (zeros included)."""
    P = np.abs(partial_corr(Theta))
    np.fill_diagonal(P, np.nan)               # a stock's link to itself doesn't count
    secs = np.array(sector_of(names, sectors))
    labs = list(dict.fromkeys(secs[_sector_order(names, sectors)]))   # sectors in display order
    M = pd.DataFrame(np.nan, index=labs, columns=labs)
    for a in labs:
        for b in labs:                        # average over every stock pair (one in a, one in b)
            M.loc[a, b] = np.nanmean(P[np.ix_(secs == a, secs == b)])
    return M


def plot_sector_links(Theta, names, sectors=None, title=None):
    """Heatmap of sector_links: a bright diagonal means the graph is organized by sector."""
    M = sector_links(Theta, names, sectors)
    fig, ax = plt.subplots(figsize=(7.2, 6))
    im = ax.imshow(M.values, cmap=SEQUENTIAL, vmin=0)
    k = len(M)
    ax.set_xticks(range(k), M.columns, rotation=45, ha="right")
    ax.set_yticks(range(k), M.index)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    vmax = np.nanmax(M.values)
    for i in range(k):                        # print each value; white text on dark cells
        for j in range(k):
            v = M.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8,
                        color="#ffffff" if v > 0.55 * vmax else INK)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.outline.set_visible(False)
    cb.set_label("mean |partial correlation| per stock pair", color=INK_2)
    ax.set_title(title or "Link strength between sectors")
    fig.tight_layout()
    return fig


def sector_summary(Theta, names, sectors=None):
    """
    Share of edges that are within-sector, compared with the share you'd expect if edges
    were placed at random among all pairs. A big gap = the graph is recovering sectors.
    """
    df = _edge_list(Theta, names, sectors)
    secs = np.array(sector_of(names, sectors))
    p = len(names)
    # number of stock pairs that share a sector (the "random" baseline uses this)
    same = sum(secs[i] == secs[j] and secs[i] != "Other" for i in range(p) for j in range(i + 1, p))
    total = p * (p - 1) // 2
    out = pd.Series({
        "edges": len(df),
        "density": len(df) / total,
        "within-sector edges": int(df.within_sector.sum()),
        "within-sector share": df.within_sector.mean() if len(df) else np.nan,
        "share if random": same / total,
        "within |pcorr| (mean)": df.loc[df.within_sector, "partial_corr"].abs().mean(),
        "cross |pcorr| (mean)": df.loc[~df.within_sector, "partial_corr"].abs().mean(),
        "negative edges": int((df.partial_corr < 0).sum()),
    })
    return out


# --------------------------------------------------------------------------- #
# 5. Lambda path
# --------------------------------------------------------------------------- #
def lambda_path(S, lams=None, **kw):              # kw (e.g. solver="paper") goes to algorithm1
    """Isolated nodes and edge count at each lam (solves the glasso via Algorithm 1 at each lam)."""
    lams = np.round(np.arange(0.05, 0.95, 0.05), 2) if lams is None else np.asarray(lams)
    rows = []
    for lam in lams:
        Theta, iso = algorithm1(S, float(lam), **kw)
        n_edges = int((np.abs(np.triu(Theta, 1)) > 1e-8).sum())   # nonzeros above the diagonal
        rows.append((lam, int(iso.sum()), n_edges))
    return pd.DataFrame(rows, columns=["lam", "n_isolated", "n_edges"])


def plot_lambda_path(S_dict, lams=None, mark=None, title=None, solver="team"):
    """
    S_dict: {"label": S, ...}, e.g. {"market in": S1, "market removed": S2}.
    Two panels on separate axes: isolated nodes vs lam, and edges vs lam.
    mark: optional {"label": lam} to put a dot at the lam you chose.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for c, (lab, S) in zip(SLOTS, S_dict.items()):    # one colored line per setting
        df = lambda_path(S, lams, solver=solver)
        p = S.shape[0]
        for ax, col in zip(axes, ["n_isolated", "n_edges"]):
            ax.plot(df.lam, df[col], color=c, lw=2, marker="o", markersize=4, label=lab)
            if mark and lab in mark:          # highlight the lam actually used
                r = df.iloc[(df.lam - mark[lab]).abs().argmin()]
                ax.scatter(r.lam, r[col], s=90, color=c, edgecolor=SURFACE, linewidth=2, zorder=5)
                ax.annotate(f"λ={r.lam:g}: {int(r[col])}", (r.lam, r[col]), textcoords="offset points",
                            xytext=(-6, 12), ha="right", fontsize=8, color=INK_2,
                            bbox=dict(boxstyle="round,pad=0.2", fc=SURFACE, ec="none"), zorder=6)
    # axis titles, limits and grid
    p = next(iter(S_dict.values())).shape[0]
    axes[0].set_title("Isolated stocks")
    axes[0].set_ylim(-1, p + 1)
    axes[0].axhline(p, color=AXIS, lw=0.8, ls=":")
    axes[1].set_title("Edges in the graph")
    axes[1].set_ylim(bottom=0)
    for ax in axes:
        ax.set_xlabel("λ")
        ax.yaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, loc="upper left")
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Everything at once
# --------------------------------------------------------------------------- #
def make_report(R, runs=((False, 0.3), (True, 0.15)), sectors=None, outdir=".", show=True, dpi=150,
                solver="team"):
    """
    R: returns DataFrame (from download_returns). runs: (remove_market, lam) pairs.
    solver: which original glasso Algorithm 1 uses ("team" = glasso.py, or "paper"/"fast").
    Saves every plot as PNG in outdir, prints a sector summary table, returns the results.
    """
    import os

    os.makedirs(outdir, exist_ok=True)
    names = list(R.columns)
    dates = f"{R.index[0].date()}_{R.index[-1].date()}"
    results, summaries, S_dict, mark = {}, {}, {}, {}

    # One pass per (remove_market, lam) setting: fit, summarize, plot, save.
    for market, lam in runs:
        label = f"{'market removed' if market else 'market in'}, λ={lam:g}"
        tag = f"lam{lam:g}_mkt{int(market)}_{dates}"
        S = empirical_cov(R, market=market)   # correlation matrix of returns
        Theta, iso = algorithm1(S, lam, solver=solver)   # graphical lasso via Algorithm 1
        results[label] = dict(S=S, Theta=Theta, isolated=iso)
        S_dict.setdefault("market removed" if market else "market in", S)
        mark["market removed" if market else "market in"] = lam
        summaries[label] = sector_summary(Theta, names, sectors)

        figs = {
            "network": plot_network(Theta, names, sectors, title=f"Network ({label})"),
            "heatmaps": plot_heatmaps(S, Theta, names, sectors, title=label),
            "top_edges": plot_top_edges(Theta, names, sectors, title=f"Top 20 edges ({label})"),
            "sectors": plot_sector_links(Theta, names, sectors, title=f"Link strength between sectors ({label})"),
        }
        for k, f in figs.items():             # save each figure, then show or close it
            f.savefig(os.path.join(outdir, f"{k}_{tag}.png"), dpi=dpi, bbox_inches="tight")
            plt.show() if show else plt.close(f)

    # The lambda path compares all settings on one figure.
    f = plot_lambda_path(S_dict, mark=mark, title="How λ controls sparsity", solver=solver)
    f.savefig(os.path.join(outdir, f"lambda_path_{dates}.png"), dpi=dpi, bbox_inches="tight")
    plt.show() if show else plt.close(f)

    table = pd.DataFrame(summaries).round(3)
    print(table.to_string())
    return results, table
