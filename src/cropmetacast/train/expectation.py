"""Expectation of genomic predictability (Methods: "Heritability-based expectation").

For each metabolite: SNP heritability h2 by REML in the GBLUP model, N (lines with the metabolite
measured), the effective number of chromosome segments M_e of the training lines, the Daetwyler
expectation E_D = h2 * N h2 / (N h2 + M_e) and the calibrated form A1 = 0.574 E_D - 0.019.

The REML algebra (REMLX, h2_from_fit, LOG_DELTA, edge extension) and the relationship matrix
(grm_standardized) are the definitions used for Supplementary Table 5
(analysis/02_expectation_ED_A1: expectation_features.reml_h2 / m_e, which bind REMLX and grm of
sources/cv_core.py); the bodies below are copies of those definitions. grm_vanraden1 is the
VanRaden method-1 matrix of the rice production models (rice_production_lib.grm_from_dosage +
gower_normalize), used by the HZAU final models.

A1 was fitted on the eight training datasets of the article (2,887 metabolites). In a new population
it is a reference value only; rank metabolites by E_D.
"""
from __future__ import annotations

import numpy as np

A1_SLOPE = 0.574
A1_INTERCEPT = -0.019
A1_NOTE = ("A1 = 0.574 E_D - 0.019 was fitted on the eight training datasets of the article; in a new population it is "
           "a reference value only. Rank metabolites by E_D; the absolute level has to be calibrated within a population.")

# cv_core constants (REML grid and its edge extension)
LOG_DELTA = np.round(np.linspace(-3.0, 3.0, 121), 10)
DELTA_EXT_STEPS, DELTA_EXT_MAX = 40, 2

CALL_RATE_MIN = 0.9
MAF_MIN = 0.05


# ------------------------------------------------------------------------------------------- genotypes
def marker_qc(G, call_min=CALL_RATE_MIN, maf_min=MAF_MIN):
    """Markers kept for the relationship matrix and the marker-based models: call rate >= call_min and
    minor allele frequency >= maf_min over the lines supplied (the atlas rule of cv_core.grm),
    and at least two distinct dosage values."""
    G = np.asarray(G, float)
    call = np.isfinite(G).mean(0)
    with np.errstate(invalid="ignore"):
        p = np.nanmean(G, 0) / 2
        sd = np.nanstd(G, 0)
    p = np.where(np.isfinite(p), p, 0.0)
    keep = (call >= call_min) & (np.minimum(p, 1 - p) >= maf_min) & (np.nan_to_num(sd) > 1e-12)
    return keep, dict(n_markers_in=int(G.shape[1]), n_markers_kept=int(keep.sum()),
                      n_low_call=int((call < call_min).sum()),
                      n_low_maf=int(((call >= call_min) & (np.minimum(p, 1 - p) < maf_min)).sum()),
                      call_min=call_min, maf_min=maf_min)


def gower_factor(K):
    n = len(K)
    P = np.eye(n) - 1.0 / n
    s = float(np.trace(P @ K @ P) / (n - 1))
    if not np.isfinite(s) or s <= 1e-12:
        raise ValueError("Degenerate relationship matrix: cannot Gower-normalise.")
    return s


def grm_standardized(G):
    """cv_core.grm (atlas / expectation definition): VanRaden relationship matrix of standardised markers
    (call >= 0.9, MAF >= 0.05 over the lines supplied, mean imputation), Gower-scaled.
    Returns (K, state); state reproduces the scaling for new lines (cross_kernel)."""
    G = np.asarray(G, float)
    call = np.isfinite(G).mean(0)
    p = np.nanmean(G, 0) / 2
    keep = (call >= 0.9) & (np.minimum(p, 1 - p) >= 0.05)
    Z = G[:, keep].astype(np.float64)
    mu = np.nanmean(Z, 0)
    Z = np.where(np.isfinite(Z), Z, mu)
    sd = Z.std(0)
    sd[sd < 1e-12] = 1.0
    Z = (Z - mu) / sd
    K = Z @ Z.T / Z.shape[1]
    n = len(K)
    P = np.eye(n) - 1.0 / n
    g = np.trace(P @ K @ P) / (n - 1)
    return K / g, dict(kind="standardized", keep=keep, mu=mu, sd=sd, m=int(keep.sum()), gower=float(g))


def grm_vanraden1(G):
    """rice_production_lib.grm_from_dosage (VanRaden method 1, mean imputation) followed by gower_normalize."""
    G = np.asarray(G, float)
    col_mean = np.nanmean(G, axis=0)
    bad = ~np.isfinite(G)
    if bad.any():
        G = G.copy()
        ii, jj = np.where(bad)
        G[ii, jj] = col_mean[jj]
    p = np.clip(col_mean / 2.0, 1e-6, 1 - 1e-6)
    Z = G - 2 * p
    denom = 2.0 * np.sum(p * (1 - p))
    K = (Z @ Z.T) / denom
    g = gower_factor(K)
    return K / g, dict(kind="vanraden1", keep=np.ones(G.shape[1], bool), fill=col_mean, shift=2 * p,
                       denom=float(denom), gower=float(g))


def cross_kernel(state, G_ref, G_new):
    """Relationships of new lines (rows) with reference lines (columns) on the scale of the stored matrix,
    plus the diagonal of the new lines. G_ref is the matrix the state was built from."""
    G_ref, G_new = np.asarray(G_ref, float), np.asarray(G_new, float)
    if state["kind"] == "standardized":
        keep, mu, sd = state["keep"], state["mu"], state["sd"]
        A = (np.where(np.isfinite(G_ref[:, keep]), G_ref[:, keep], mu) - mu) / sd
        B = (np.where(np.isfinite(G_new[:, keep]), G_new[:, keep], mu) - mu) / sd
        scale = state["m"] * state["gower"]
    else:
        A = np.where(np.isfinite(G_ref), G_ref, state["fill"]) - state["shift"]
        B = np.where(np.isfinite(G_new), G_new, state["fill"]) - state["shift"]
        scale = state["denom"] * state["gower"]
    return (B @ A.T) / scale, np.einsum("ij,ij->i", B, B) / scale


def build_grm(G, method="standardized"):
    if method == "standardized":
        return grm_standardized(G)
    if method == "vanraden1":
        return grm_vanraden1(G)
    raise ValueError("GRM method must be 'standardized' or 'vanraden1'.")


# ------------------------------------------------------------------------------------------- REML (cv_core.REMLX)
class REMLX:
    def __init__(self, K_tr):
        d, U = np.linalg.eigh(K_tr)
        self.d, self.U, self.n = np.clip(d, 0.0, None), U, K_tr.shape[0]

    def _scan(self, yt, Xt, grid):
        nq = self.n - Xt.shape[1]
        out = []
        for ld in grid:
            w = 1.0 / (self.d + 10.0 ** ld)
            XW = Xt.T * w
            A, b = XW @ Xt, XW @ yt
            beta = np.linalg.solve(A, b)
            r = yt - Xt @ beta
            Q = float(np.sum(r * r * w))
            ll = -0.5 * (nq * np.log(Q / nq) + np.sum(np.log(self.d + 10.0 ** ld)) + np.linalg.slogdet(A)[1]
                         + nq * (1.0 + np.log(2 * np.pi)))
            out.append((ll, ld, beta, w, r, Q))
        return out

    def fit(self, y, X, grid=LOG_DELTA):
        yt, Xt = self.U.T @ y, self.U.T @ X
        grid = np.asarray(grid, float)
        res = self._scan(yt, Xt, grid)
        n_ext = 0
        step = float(np.round(grid[1] - grid[0], 10))
        while n_ext < DELTA_EXT_MAX:
            j = int(np.argmax([r[0] for r in res]))
            if 0 < j < len(res) - 1:
                break
            if j == 0:
                new = np.round(grid[0] - step * np.arange(DELTA_EXT_STEPS, 0, -1), 10)
                res = self._scan(yt, Xt, new) + res
                grid = np.r_[new, grid]
            else:
                new = np.round(grid[-1] + step * np.arange(1, DELTA_EXT_STEPS + 1), 10)
                res = res + self._scan(yt, Xt, new)
                grid = np.r_[grid, new]
            n_ext += 1
        j = int(np.argmax([r[0] for r in res]))
        ll, ld, beta, w, r, Q = res[j]
        nq = self.n - Xt.shape[1]
        sigma_e2 = Q / nq * 10.0 ** ld          # with V = sg (K + delta I): sg = Q/nq, se = sg*delta
        sigma_g2 = Q / nq
        return dict(loglik=float(ll), log_delta=float(ld), beta=beta, alpha=self.U @ (w * r), n_extensions=n_ext,
                    edge=bool(j in (0, len(res) - 1)), sigma_g2=float(sigma_g2), sigma_e2=float(sigma_e2))


def h2_from_fit(fit, K_tr):
    """Heritability on the GRM scale: sg * mean diag(K) / (sg * mean diag(K) + se)."""
    vg = fit['sigma_g2'] * float(np.mean(np.diag(K_tr)))
    return vg / (vg + fit['sigma_e2'])


# ------------------------------------------------------------------------------------------- expectation
def m_e(K):
    """M_e = 1 / var(off-diagonal of K / mean(diag K)) (expectation_features.m_e)."""
    K = np.asarray(K, np.float64)
    iu = np.triu_indices(len(K), 1)
    off = (K / np.mean(np.diag(K)))[iu]
    return float(1.0 / off.var())


def expected_r2(h2, N, Me):
    """Daetwyler expectation of R2 for G prediction: E_D = h2 * N h2 / (N h2 + M_e)."""
    h2, N = np.asarray(h2, float), np.asarray(N, float)
    return h2 * (N * h2) / (N * h2 + Me)


def a1(E_D):
    return A1_SLOPE * np.asarray(E_D, float) + A1_INTERCEPT


def reml_h2(K, rows, y):
    """h2 of one metabolite on the training lines `rows` (indices into K) with observed y (expectation_features.reml_h2)."""
    y = np.asarray(y, float)
    rows = np.asarray(rows)
    finite = np.isfinite(y[rows])
    obs = rows[finite]
    Ksub = K[np.ix_(obs, obs)]
    fit = REMLX(Ksub).fit(y[obs], np.ones((len(obs), 1)))
    return dict(h2=float(h2_from_fit(fit, Ksub)), h2_log_delta=float(fit["log_delta"]),
                h2_at_grid_edge=bool(fit["edge"]), N=int(len(obs)),
                sigma_g2=float(fit["sigma_g2"]), sigma_e2=float(fit["sigma_e2"]))


def expectation_table(K, rows, Y, names=None):
    """Per-metabolite h2, N, M_e, E_D and A1 for the training lines `rows` (indices into K)."""
    rows = np.asarray(rows)
    Me = m_e(K[np.ix_(rows, rows)])
    out = []
    for j in range(Y.shape[1]):
        h = reml_h2(K, rows, Y[:, j])
        ed = float(expected_r2(h["h2"], h["N"], Me))
        out.append(dict(metabolite=(names[j] if names is not None else j), **h, M_e=Me, E_D=ed, A1=float(a1(ed))))
    return out, Me
