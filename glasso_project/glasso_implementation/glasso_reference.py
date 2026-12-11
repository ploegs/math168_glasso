"""
Reference implementation of the original graphical lasso, written from scratch (no sklearn):
the algorithm of Friedman, Hastie & Tibshirani (2007/2008), "Sparse inverse covariance
estimation with the graphical lasso", Biostatistics 9(3). Equation numbers refer to that paper.

This file is NOT the team's original-glasso implementation (that goes in glasso.py). It is kept
  * as a reference to check glasso.py against (run: python glasso.py), and
  * for bench_glasso.py, whose solver-effect study needs its two versions:
      method="paper" -- Friedman et al. as written: W = S + lam*I; for each column, solve the
          lasso (2.4) by coordinate descent, evaluating (2.11) with its full sum every time,
          starting from beta = 0; set w12 = W11 beta; stop when the average absolute change in
          W is < t * ave|S_offdiag|, t = 0.001; Theta from (2.13)-(2.14) at the end.
      method="fast"  -- same answer, but warm-starts each lasso and skips zero coefficients.
It also has the Meinshausen-Buhlmann approximation (mb_approx) used in the paper's timing tables.

Not specified by the paper, so chosen here: the inner lasso stops when no coefficient moves
more than inner_tol (default 1e-4). If numba is installed (it is in Colab) the loops are
compiled; otherwise the same code runs as plain Python.
"""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- #
# Graphical lasso solver, written from scratch
# Friedman, Hastie & Tibshirani (2007/2008), "Sparse inverse covariance estimation with
# the graphical lasso", Biostatistics 9(3) -- equation numbers below refer to that paper.
# --------------------------------------------------------------------------- #
def _lasso_cd(V, S, j, beta, lam, literal, inner_tol, max_inner):
    """
    Lasso subproblem (2.4) for column j, by coordinate descent (2.11)-(2.12):
        beta_k <- Soft( s12_k - sum_{l != k} V11_kl beta_l , lam ) / V11_kk
    V11 = V without row/col j (V = W for the glasso, V = S for Meinshausen-Buhlmann),
    s12 = column j of S without entry j. beta is a length-p vector (beta[j] unused, kept 0)
    and is updated in place. Returns u = V11 beta (length p; entry j unused).
    """
    p = V.shape[0]
    u = np.zeros(p)
    if not literal:                                    # fast: maintain u = V11 beta incrementally
        for l in range(p):
            b = beta[l]
            if l != j and b != 0.0:
                for k in range(p):
                    u[k] += V[k, l] * b
    for _ in range(max_inner):                         # "cycle through the predictors until convergence"
        dmax = 0.0
        for k in range(p):
            if k == j:
                continue
            old = beta[k]
            if literal:                                # (2.11) as written: the full sum every time
                acc = 0.0
                for l in range(p):
                    if l != j and l != k:
                        acc += V[k, l] * beta[l]
                r = S[k, j] - acc
            else:
                r = S[k, j] - (u[k] - V[k, k] * old)
            if r > lam:                                # soft-threshold (2.12)
                new = (r - lam) / V[k, k]
            elif r < -lam:
                new = (r + lam) / V[k, k]
            else:
                new = 0.0
            if new != old:
                beta[k] = new
                d = new - old
                if not literal:
                    for m in range(p):
                        u[m] += d * V[m, k]
                if abs(d) > dmax:
                    dmax = abs(d)
        if dmax < inner_tol:
            break
    if literal:                                        # w12 = W11 beta, computed once at the end
        for k in range(p):
            acc = 0.0
            for l in range(p):
                if l != j:
                    acc += V[k, l] * beta[l]
            u[k] = acc
    return u


def _glasso_kernel(S, lam, lam_diag, tol, max_outer, inner_tol, max_inner, literal):
    """
    The graphical lasso algorithm (Friedman et al., Sec. 2):
      1. Start with W = S + lam*I. The diagonal of W remains unchanged.
      2. For each j = 1..p, 1..p, ...: solve the lasso (2.4) with inputs W11 and s12, giving beta;
         fill in row and column j of W with w12 = W11 beta.
      3. Continue until convergence: average absolute change in W < t * ave|S_offdiag|.
    Then (2.13)-(2.14): theta22 = 1 / (w22 - w12' beta),  theta12 = -beta * theta22.
    lam_diag = lam penalizes the diagonal (the papers' problem); 0 leaves it unpenalized.
    """
    p = S.shape[0]
    # Step 1: W = S + lam*I; the diagonal of W never changes after this.
    W = S.copy()
    for i in range(p):
        W[i, i] = S[i, i] + lam_diag
    B = np.zeros((p, p))   # column j holds beta for column j (the p x p coefficient matrix)

    # Convergence threshold: t * (average |S_ij| over the off-diagonal entries).
    tot = 0.0
    for i in range(p):
        for k in range(p):
            if i != k:
                tot += abs(S[i, k])
    thresh = tol * tot / max(p * (p - 1), 1)
    if thresh == 0.0:
        thresh = tol

    # Step 2: sweep over the columns until W stops changing (step 3).
    sweeps = 0
    for sweeps in range(1, max_outer + 1):
        dw = 0.0                                                  # total change in W this sweep
        for j in range(p):
            beta = np.zeros(p) if literal else B[:, j].copy()     # paper: no warm start
            u = _lasso_cd(W, S, j, beta, lam, literal, inner_tol, max_inner)
            for k in range(p):                                    # store beta for column j
                B[k, j] = beta[k]
            for k in range(p):                                    # w12 <- W11 beta
                if k != j:
                    dw += abs(u[k] - W[k, j])
                    W[k, j] = u[k]
                    W[j, k] = u[k]
        if dw / max(p * (p - 1), 1) < thresh:                     # step 3: average change < threshold
            break

    # Recover Theta from W and the stored betas, (2.13)-(2.14), once after convergence.
    Theta = np.zeros((p, p))
    for j in range(p):
        s = W[j, j]                                               # theta_jj = 1 / (w_jj - w12' beta)
        for k in range(p):
            if k != j:
                s -= W[k, j] * B[k, j]
        t = 1.0 / s
        Theta[j, j] = t
        for k in range(p):                                        # theta_12 = -beta * theta_jj
            if k != j:
                Theta[k, j] = -B[k, j] * t
    if not literal:                     # fast mode only: remove the tiny asymmetry left by the tolerance
        for i in range(p):
            for k in range(i + 1, p):
                v = 0.5 * (Theta[i, k] + Theta[k, i])
                Theta[i, k] = v
                Theta[k, i] = v
    return Theta, sweeps


def _mb_kernel(S, lam, inner_tol, max_inner, literal):
    """
    Meinshausen & Buhlmann (2006) neighborhood selection, as related to the glasso by
    Friedman et al.: the lasso (2.4) with W11 replaced by S11 -- i.e. an l1-penalized
    regression of each variable on all the others. One lasso per column, W never updated.
    Returns the p x p coefficient matrix (column j = coefficients for variable j).
    """
    p = S.shape[0]
    B = np.zeros((p, p))
    for j in range(p):                                  # one lasso per variable, S never modified
        beta = np.zeros(p)
        _lasso_cd(S, S, j, beta, lam, literal, inner_tol, max_inner)
        for k in range(p):
            B[k, j] = beta[k]
    return B


# Compile if numba is installed (it is in Colab). No on-disk cache (cache=False): a cache saved
# while running a file as a script breaks when the same file is imported as part of the
# glasso_implementation package, and the other way round. Compiling takes about 2 s per run.
try:                                         # compile if numba is installed (it is in Colab)
    from numba import njit
    _lasso_cd = njit(cache=False)(_lasso_cd)
    _glasso_kernel = njit(cache=False)(_glasso_kernel)
    _mb_kernel = njit(cache=False)(_mb_kernel)
    for _lit in (True, False):               # compile now, so it never lands in a timing
        _glasso_kernel(np.eye(2), 0.1, 0.1, 1e-3, 1, 1e-4, 1, _lit)
        _mb_kernel(np.eye(2), 0.1, 1e-4, 1, _lit)
    HAVE_NUMBA = True
except ImportError:                          # same code as plain Python: fine for ~50 stocks, slow for hundreds
    HAVE_NUMBA = False


def glasso_solve(S: np.ndarray, lam: float, penalize_diagonal: bool = True, method: str = "paper",
                 tol: float = 1e-3, max_iter: int = 1000, inner_tol: float = 1e-4,
                 max_inner: int = 1000) -> np.ndarray:
    """
    The graphical lasso on all of S, no screening (the "full solve"). Returns Theta.
    method: "paper" (Friedman et al. as written) or "fast" (same answer, see module docstring).
    tol: Friedman et al.'s threshold t (default 0.001).
    """
    if method not in ("paper", "fast"):
        raise ValueError("method must be 'paper' or 'fast'")
    S = np.ascontiguousarray(S, dtype=float)              # numba wants a contiguous float array
    Theta, _ = _glasso_kernel(S, float(lam), float(lam) if penalize_diagonal else 0.0,
                              float(tol), int(max_iter), float(inner_tol), int(max_inner), method == "paper")
    return Theta


def mb_approx(S: np.ndarray, lam: float, method: str = "paper", inner_tol: float = 1e-4,
              max_inner: int = 1000) -> np.ndarray:
    """Meinshausen-Buhlmann approximation (used in the paper's timing tables). Returns coefficients."""
    S = np.ascontiguousarray(S, dtype=float)
    return _mb_kernel(S, float(lam), float(inner_tol), int(max_inner), method == "paper")
