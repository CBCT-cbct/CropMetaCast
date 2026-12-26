"""step14 side branch: prior-weighted two-kernel GBLUP (numpy only).

Model: y = 1*mu + g + e,  g ~ N(0, s2 * K_w),  e ~ N(0, s2 * delta * I)
       K_w = (1 - w) * K_rest + w * K_prior   (both VanRaden-scaled on their own SNP subset)
w is chosen from a fixed grid by the REML likelihood on training rows only, then delta by REML
profile; w0 = s_prior / (s_prior + s_rest) reproduces the all-SNP GRM exactly.
"""
import numpy as np

LOG_DELTA = np.linspace(-3.0, 3.0, 121)


def allele_freq(G, rows=None):
    X = G if rows is None else G[rows]
    return np.nanmean(X, axis=0) / 2.0


def vanraden(G, cols, p):
    """VanRaden GRM on a column subset; returns (K, s) with s = sum 2p(1-p)."""
    cols = np.asarray(cols)
    Z = G[:, cols] - 2.0 * p[cols]
    s = float(np.sum(2.0 * p[cols] * (1.0 - p[cols])))
    return (Z @ Z.T) / s, s


def std_markers(G, maf=0.05):
    """Project convention (cubic_core.grm): MAF >= maf, markers standardised with all-line mean/sd (label-free)."""
    p = G.mean(0) / 2.0
    keep = np.where(np.minimum(p, 1.0 - p) >= maf)[0]
    Z = G[:, keep].astype(np.float64)
    mu = Z.mean(0)
    sd = Z.std(0)
    sd[sd < 1e-12] = 1.0
    return (Z - mu) / sd, keep


def subset_kernel(Z, cols):
    """K_S = Z_S Z_S' / m_S on standardised markers; with w0 = m_S / m the all-marker GRM is reproduced exactly."""
    cols = np.asarray(cols)
    Zs = Z[:, cols]
    return (Zs @ Zs.T) / max(cols.size, 1), int(cols.size)


class EigenREML:
    """REML fit of a single-kernel GBLUP with intercept on training rows."""

    def __init__(self, K_tr):
        d, U = np.linalg.eigh(K_tr)
        self.d = np.clip(d, 0.0, None)
        self.U = U
        self.n = K_tr.shape[0]

    def _parts(self, yt, xt, delta):
        w = 1.0 / (self.d + delta)
        xwx = float(np.sum(xt * xt * w))
        beta = float(np.sum(xt * yt * w)) / xwx
        r = yt - xt * beta
        Q = float(np.sum(r * r * w))
        return w, xwx, beta, r, Q

    def reml(self, y, log_delta=LOG_DELTA):
        yt = self.U.T @ y
        xt = self.U.T @ np.ones(self.n)
        nq = self.n - 1
        best = None
        for ld in log_delta:
            delta = 10.0 ** ld
            w, xwx, beta, r, Q = self._parts(yt, xt, delta)
            ll = -0.5 * (nq * np.log(Q / nq) + np.sum(np.log(self.d + delta)) + np.log(xwx) + nq * (1.0 + np.log(2 * np.pi)))
            if best is None or ll > best[0]:
                best = (ll, delta, beta, w, r)
        ll, delta, beta, w, r = best
        alpha = self.U @ (w * r)          # H^{-1}(y - 1 beta) with H = K + delta I
        return dict(loglik=ll, delta=delta, beta=beta, alpha=alpha, h2=1.0 / (1.0 + delta),
                    edge=bool(np.isclose(np.log10(delta), log_delta[0]) or np.isclose(np.log10(delta), log_delta[-1])))


def gblup_predict(K, y, tr, te):
    """Single-kernel GBLUP: fit on tr, predict te. K is the full n x n kernel."""
    fit = EigenREML(K[np.ix_(tr, tr)]).reml(y[tr])
    pred = fit['beta'] + K[np.ix_(te, tr)] @ fit['alpha']
    return pred, fit


def prior_gblup_predict(K_rest, K_prior, w0, y, tr, te, w_grid=(0.05, 0.1, 0.2, 0.3, 0.5, 0.7)):
    """Two-kernel GBLUP with the prior weight w chosen by REML likelihood on training rows."""
    grid = sorted(set([float(w0)] + [float(x) for x in w_grid]))
    best = None
    for w in grid:
        Kw = (1.0 - w) * K_rest + w * K_prior
        fit = EigenREML(Kw[np.ix_(tr, tr)]).reml(y[tr])
        if best is None or fit['loglik'] > best[1]['loglik']:
            best = (w, fit, Kw)
    w, fit, Kw = best
    pred = fit['beta'] + Kw[np.ix_(te, tr)] @ fit['alpha']
    fit = dict(fit, w=w, w0=float(w0), w_at_edge=bool(np.isclose(w, max(grid))))
    return pred, fit


def emmax_scan(Z_tr, y_tr, K_tr):
    """EMMAX-style single-marker scan on training rows (null-model REML delta, GLS-rotated OLS).
    Returns two-sided p-values (normal approximation; n ~ 1,000)."""
    from scipy import stats
    eg = EigenREML(K_tr)
    fit = eg.reml(y_tr)
    w = 1.0 / np.sqrt(eg.d + fit['delta'])
    ys = w * (eg.U.T @ y_tr)
    xs = w * (eg.U.T @ np.ones(len(y_tr)))
    Zs = w[:, None] * (eg.U.T @ Z_tr)
    # residualise on the rotated intercept
    q = xs / np.linalg.norm(xs)
    ys = ys - q * (q @ ys)
    Zs = Zs - np.outer(q, q @ Zs)
    zz = np.einsum('ij,ij->j', Zs, Zs)
    zy = Zs.T @ ys
    beta = zy / np.where(zz > 1e-12, zz, np.nan)
    rss = ys @ ys - beta * zy
    df = len(y_tr) - 2
    se = np.sqrt(rss / df / zz)
    t = beta / se
    return 2.0 * stats.norm.sf(np.abs(t)), fit


def clump_leads(p, chrom, pos, k=10, dist=1_000_000):
    """Greedy lead selection: smallest p first, skip markers within +-dist of an existing lead on the same chromosome."""
    order = np.argsort(p)
    leads = []
    for j in order:
        if not np.isfinite(p[j]): continue
        if any(chrom[j] == chrom[l] and abs(pos[j] - pos[l]) <= dist for l in leads):
            continue
        leads.append(j)
        if len(leads) == k: break
    return np.array(leads, dtype=int)


def r2(y, yhat):
    y = np.asarray(y, float); yhat = np.asarray(yhat, float)
    return 1.0 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2)
