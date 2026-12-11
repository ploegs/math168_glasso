"""THE ORIGINAL GRAPHICAL LASSO: the team's implementation (Zeph).

Drop-in for Adam's glasso_implementation/glasso.py: glasso_solve(S, lam, penalize_diagonal=True,
**kwargs) -> Theta, used by Algorithms 1 and 2, the plots and the benchmarks (solver="team").
Run `python glasso.py` to compare with glasso_reference.py and check the KKT conditions.

Graphical lasso from scratch (numpy only).

Friedman, Hastie & Tibshirani (2008), "Sparse inverse covariance estimation with
the graphical lasso", Biostatistics 9(3).

Problem
-------
Given a sample covariance (or correlation) matrix S and a penalty lam >= 0,

    maximize over Theta > 0:   log det Theta - tr(S Theta) - lam * sum |Theta_ij|

Theta is the estimated precision (inverse covariance) matrix. Theta_ij = 0 means
variables i and j are conditionally independent given all the others, so the
nonzero off-diagonal entries are the edges of the network.

The sum runs over all i, j in FHT's paper (diagonal penalized). sklearn sums only
over i != j. `penalize_diagonal` switches between the two.

Algorithm (block coordinate descent on W = Theta^{-1})
------------------------------------------------------
Optimality condition (take the gradient, set it to zero):

    W - S - lam * Gamma = 0,   Gamma_ij = sign(Theta_ij) if Theta_ij != 0, in [-1, 1] otherwise

1. Start with W = S + lam * I (diagonal of W is then already optimal, never changes).
2. Repeat until W stops changing. For each column j:
     a. Split W and S into the "other" block (all rows/cols except j) and column j:
            W11 = W[-j, -j],   s12 = S[-j, j]
     b. Solve the lasso problem
            beta = argmin_b  1/2 b' W11 b - s12' b + lam * ||b||_1
        by coordinate descent (see `lasso_cd`).
     c. Update column j of W:  w12 = W11 beta  (and the matching row, by symmetry).
3. Recover Theta from W and the betas, column by column:
        Theta_jj    = 1 / (W_jj - w12' beta)
        Theta[-j,j] = -beta * Theta_jj

Why a lasso? For fixed W11, the column-j part of the optimality condition is
    W11 beta - s12 + lam * sign(beta) = 0,     with beta = -Theta[-j,j] / Theta_jj,
which is exactly the optimality condition of the lasso problem in 2b.
"""
from __future__ import annotations

import warnings

import numpy as np


def soft_threshold(x: float, t: float) -> float:
    """S(x, t) = sign(x) * max(|x| - t, 0)."""
    if x > t:
        return x - t
    if x < -t:
        return x + t
    return 0.0


def lasso_cd(V: np.ndarray, s: np.ndarray, lam: float, beta: np.ndarray,
             tol: float = 1e-8, max_iter: int = 1000) -> tuple[np.ndarray, bool]:
    """Solve  min_b  1/2 b' V b - s' b + lam * ||b||_1  by coordinate descent.

    One coordinate at a time, holding the others fixed, the minimizer is
        b_k = S( s_k - sum_{l != k} V_kl b_l , lam ) / V_kk.
    We keep r = V b up to date so each update costs O(p) instead of O(p^2).

    V    : (m, m) positive definite (W11 in the glasso)
    s    : (m,)   linear term (s12 in the glasso)
    beta : (m,)   warm start; it is updated in place and also returned

    Returns (beta, converged).
    """
    Vb = V @ beta                       # current V b
    for _ in range(max_iter):
        max_change = 0.0
        for k in range(len(s)):
            old = beta[k]
            partial = s[k] - (Vb[k] - V[k, k] * old)    # s_k - sum_{l != k} V_kl b_l
            new = soft_threshold(partial, lam) / V[k, k]
            if new != old:
                beta[k] = new
                Vb += (new - old) * V[:, k]             # keep V b current
                max_change = max(max_change, abs(new - old))
        if max_change < tol:
            return beta, True
    return beta, False


def graphical_lasso(S: np.ndarray, lam: float, penalize_diagonal: bool = True,
                    tol: float = 1e-6, max_iter: int = 1000,
                    inner_tol: float = 1e-8, max_inner: int = 1000,
                    return_info: bool = False):
    """Graphical lasso by FHT block coordinate descent.

    Parameters
    ----------
    S                 : (p, p) sample covariance or correlation matrix
    lam               : penalty (in correlation units if S is a correlation matrix)
    penalize_diagonal : True = FHT's paper (W starts at S + lam I);
                        False = sklearn's convention (W starts at S)
    tol               : stop when the mean |change in W| over a full sweep is
                        below tol * mean |S_ij| (i != j), FHT's stopping rule
    max_iter          : max number of sweeps over the columns
    inner_tol, max_inner : stopping rule for the inner lasso

    Returns
    -------
    Theta, W                  if return_info is False
    Theta, W, info (dict)     otherwise; info has 'sweeps', 'converged' (outer AND
                              every inner lasso in the last sweep) and 'inner_converged'
    """
    S = np.asarray(S, dtype=float)
    if S.ndim != 2 or S.shape[0] != S.shape[1]:
        raise ValueError("S must be a square matrix")
    if not np.all(np.isfinite(S)):
        raise ValueError("S must contain only finite values")
    if not np.allclose(S, S.T):
        raise ValueError("S must be symmetric")
    if np.any(np.diag(S) <= 0):
        raise ValueError("S must have a positive diagonal")
    if not np.isfinite(lam) or lam < 0:
        raise ValueError("lam must be a finite nonnegative number")
    p = S.shape[0]

    # Step 1: initialise. With the diagonal penalized, W_jj = S_jj + lam at the optimum.
    W = S + (lam if penalize_diagonal else 0.0) * np.eye(p)
    B = np.zeros((p, p))     # column j holds beta for column j (warm starts between sweeps)

    off_diag = ~np.eye(p, dtype=bool)
    mean_abs_S = np.abs(S[off_diag]).mean() if p > 1 else 0.0
    threshold = tol * mean_abs_S if mean_abs_S > 0 else tol

    converged = False
    inner_converged = True       # False if any inner lasso hit max_inner in the last sweep
    sweeps = 0
    for sweeps in range(1, max_iter + 1):
        W_old = W.copy()
        inner_converged = True
        for j in range(p):
            rest = np.arange(p) != j                     # every index except j
            W11 = W[np.ix_(rest, rest)]
            s12 = S[rest, j]
            # Step 2b: the lasso for column j (warm start from last sweep)
            beta, ok = lasso_cd(W11, s12, lam, B[rest, j].copy(), inner_tol, max_inner)
            inner_converged &= ok
            B[rest, j] = beta
            # Step 2c: update row and column j of W
            w12 = W11 @ beta
            W[rest, j] = w12
            W[j, rest] = w12
        change = np.abs(W - W_old)[off_diag].mean() if p > 1 else 0.0
        if change < threshold and inner_converged:
            converged = True
            break
    if not converged:
        warnings.warn(f"graphical_lasso did not converge in {max_iter} sweeps "
                      f"(inner lasso converged: {inner_converged})", RuntimeWarning)

    # Step 3: recover Theta from W and the betas
    Theta = np.zeros((p, p))
    for j in range(p):
        rest = np.arange(p) != j
        beta = B[rest, j]
        denom = W[j, j] - W[rest, j] @ beta      # > 0 whenever W is positive definite
        if not denom > 0:
            raise FloatingPointError(f"Theta[{j},{j}] has nonpositive denominator {denom:.3g}; "
                                     "W lost positive definiteness (try a larger lam)")
        Theta[j, j] = 1.0 / denom
        Theta[rest, j] = -beta * Theta[j, j]
    Theta = (Theta + Theta.T) / 2       # remove the tiny asymmetry left by the finite tolerance

    if return_info:
        return Theta, W, {"sweeps": sweeps, "converged": converged,
                          "inner_converged": inner_converged}
    return Theta, W


def glasso_solve(S: np.ndarray, lam: float, penalize_diagonal: bool = True, tol: float = 1e-6,
                 max_iter: int = 1000, inner_tol: float = 1e-8, max_inner: int = 1000,
                 **unused) -> np.ndarray:
    """Adam's contract: glasso_solve(S, lam, penalize_diagonal=True, **kwargs) -> Theta.
    Extra keyword arguments his code may pass are accepted and ignored.

    Lets his Witten-Friedman-Simon Algorithms 1 and 2 call this solver directly:
        import glasso_alg1
        glasso_alg1.glasso_solve = glasso_solve
    """
    Theta, _ = graphical_lasso(S, lam, penalize_diagonal, tol, max_iter, inner_tol, max_inner)
    return Theta


# --------------------------------------------------------------------------- #
# Checks
# --------------------------------------------------------------------------- #
def kkt_violation(S: np.ndarray, Theta: np.ndarray, lam: float,
                  penalize_diagonal: bool = True, zero_tol: float = 1e-10) -> float:
    """Largest violation of the optimality conditions, using W = inv(Theta).

    Off the diagonal:  W_ij - S_ij = lam * sign(Theta_ij)   if Theta_ij != 0
                       |W_ij - S_ij| <= lam                  if Theta_ij == 0
    On the diagonal:   W_ii - S_ii = lam (or 0 if the diagonal is not penalized)
    """
    W = np.linalg.inv(Theta)
    G = W - S
    p = len(S)
    off = ~np.eye(p, dtype=bool)
    nz = (np.abs(Theta) > zero_tol) & off
    z = ~nz & off
    v_nz = np.abs(G[nz] - lam * np.sign(Theta[nz])).max() if nz.any() else 0.0
    v_z = max(0.0, (np.abs(G[z]) - lam).max()) if z.any() else 0.0
    v_diag = np.abs(np.diag(G) - (lam if penalize_diagonal else 0.0)).max()
    return float(max(v_nz, v_z, v_diag))


def objective(S: np.ndarray, Theta: np.ndarray, lam: float, penalize_diagonal: bool = True) -> float:
    """log det Theta - tr(S Theta) - lam * sum |Theta_ij| (the quantity we maximize)."""
    sign, logdet = np.linalg.slogdet(Theta)
    if sign <= 0:
        return -np.inf
    pen = np.abs(Theta)
    if not penalize_diagonal:
        pen = pen - np.diag(np.diag(pen))
    return float(logdet - np.trace(S @ Theta) - lam * pen.sum())


def edge_set(Theta: np.ndarray, tol: float = 1e-8) -> set[tuple[int, int]]:
    """Pairs (i, j), i < j, with Theta_ij nonzero."""
    i, j = np.triu_indices_from(Theta, 1)
    keep = np.abs(Theta[i, j]) > tol
    return set(zip(i[keep].tolist(), j[keep].tolist()))


def partial_corr(Theta: np.ndarray) -> np.ndarray:
    """rho_ij = -Theta_ij / sqrt(Theta_ii Theta_jj): the edge weights."""
    d = np.sqrt(np.diag(Theta))
    P = -Theta / np.outer(d, d)
    np.fill_diagonal(P, 1.0)
    return P


# --------------------------------------------------------------------------- #
# Self-check: python glasso.py
# --------------------------------------------------------------------------- #
def _kkt_violation(Theta, S, lam, penalize_diagonal=True):
    """
    Largest violation of the optimality conditions (2.1): Theta^{-1} - S - lam * Gamma = 0,
    where Gamma_ij = sign(Theta_ij) if Theta_ij != 0, and Gamma_ij in [-1, 1] if Theta_ij = 0.
    """
    G = np.linalg.inv(Theta) - S                      # must equal lam * Gamma
    p = S.shape[0]
    off = ~np.eye(p, dtype=bool)
    nz = (Theta != 0) & off
    worst = 0.0
    if nz.any():                                      # nonzero entries: G = lam * sign(Theta)
        worst = np.abs(G[nz] - lam * np.sign(Theta[nz])).max()
    if (off & ~nz).any():                             # zero entries: |G| <= lam
        worst = max(worst, (np.abs(G[off & ~nz]) - lam).max())
    d = np.diag(G) - (lam if penalize_diagonal else 0.0)   # diagonal (Theta_ii > 0)
    return max(worst, np.abs(d).max())


def _self_check():
    try:
        from .glasso_reference import glasso_solve as reference      # imported as part of the package
    except ImportError:
        from glasso_reference import glasso_solve as reference       # run as a script

    rng = np.random.default_rng(0)
    print("Checking glasso.glasso_solve against the reference implementation...\n")
    ok = True
    for n, p in [(60, 20), (20, 50)]:
        X = rng.standard_normal((n, p))
        X[:, :5] += rng.standard_normal((n, 1))       # one correlated group
        X = (X - X.mean(0)) / X.std(0)
        S = X.T @ X / n
        A = np.abs(S)
        np.fill_diagonal(A, 0.0)
        for lam in np.quantile(A.max(axis=1), [0.2, 0.6]):
            try:
                T = np.asarray(glasso_solve(S, lam, True, tol=1e-6), dtype=float)
            except NotImplementedError as e:
                print(f"Not implemented yet: {e}")
                return
            R = reference(S, lam, True, tol=1e-8, inner_tol=1e-10)
            diff = np.abs(T - R).max()
            kkt = _kkt_violation(T, S, lam)
            pattern = int(((np.abs(T) > 1e-8) != (np.abs(R) > 1e-8)).sum())
            good = T.shape == (p, p) and diff < 1e-3 and kkt < 1e-3
            ok &= good
            print(f"  n={n:3d} p={p:3d} lam={lam:.3f}:  max |yours - reference| = {diff:.1e}   "
                  f"KKT violation = {kkt:.1e}   zero-pattern mismatches = {pattern}   "
                  f"{'OK' if good else 'CHECK THIS'}")
    print("\nAll checks passed." if ok else "\nSome checks failed: see the rows marked CHECK THIS.")


if __name__ == "__main__":
    _self_check()
