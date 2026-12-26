"""Kernel G models of the maize kernel production cards (GBLUP and RKHS kernel ridge with an NNLS
stack), with named hyperparameter grid configurations evaluated in one pass.

"v1.0": the grids of the v1.0 release (alpha 10^[-7, 3] in 41 steps of 0.25; RKHS bandwidth h in
{0.25, 0.5, 1, 2, 4}). "v1.1": both ends of the alpha grid extended by two steps (10^[-7.5, 3.5]) and
h extended by two doublings at each end ({0.0625, ..., 16}). "v1.2a" / "v1.2b": h extended by two / four
further doublings at each end (second-round correction). Every v1.0 point is computed exactly as in
a v1.0 run (per-alpha and per-bandwidth computations are independent), so the v1.0 selections and
predictions come out of the same pass unchanged and serve as a regression check.

Selection rule (unchanged): pooled inner MSE; ties go to the larger alpha, then the smaller h; NNLS
stack with intercept on the selected components' inner out-of-fold predictions.
"""
from kernel_labels import *
from scipy.linalg import eigh
from scipy.optimize import nnls

G_ALPHAS_V10 = np.array([float(a) for a in 10.0 ** np.linspace(-7, 3, 41)])
H_GRID_V10 = [.25, .5, 1., 2., 4.]
GRID_CONFIGS = {
    'v1.0': dict(g_alphas=G_ALPHAS_V10, h_grid=list(H_GRID_V10)),
    'v1.1': dict(g_alphas=np.concatenate([10.0 ** np.array([-7.5, -7.25]), G_ALPHAS_V10, 10.0 ** np.array([3.25, 3.5])]),
                 h_grid=[.0625, .125] + list(H_GRID_V10) + [8., 16.]),
}
# Second-round correction (v1.2): the RKHS bandwidth h is extended by two (v1.2a) and by four (v1.2b) further
# doublings beyond both ends of the v1.1 grid (its ends are genuine by the limit-change rule); the alpha grid
# (natural ends) is that of v1.1. Each grid contains the previous one unchanged and in the same order.
GRID_CONFIGS['v1.2a'] = dict(g_alphas=GRID_CONFIGS['v1.1']['g_alphas'],
                             h_grid=[.015625, .03125] + GRID_CONFIGS['v1.1']['h_grid'] + [32., 64.])
GRID_CONFIGS['v1.2b'] = dict(g_alphas=GRID_CONFIGS['v1.1']['g_alphas'],
                             h_grid=[.00390625, .0078125] + GRID_CONFIGS['v1.2a']['h_grid'] + [128., 256.])


def _positions(primary, subset):
    primary = list(primary)
    pos = [primary.index(v) for v in subset]
    assert all(primary.count(v) == 1 for v in subset) and pos == sorted(pos), 'grids are not nested'
    return pos


class GridPlan:
    def __init__(self, names=('v1.1',)):
        self.names = tuple(names)
        P = GRID_CONFIGS[self.names[0]]
        self.g_alphas = np.asarray(P['g_alphas'], float)
        self.h_grid = [float(h) for h in P['h_grid']]
        self.configs = [('GBLUP', 0.)] + [('RKHS', h) for h in self.h_grid]
        self.alpha_idx, self.kernel_idx = {}, {}
        for nm in self.names:
            C = GRID_CONFIGS[nm]
            self.alpha_idx[nm] = _positions(self.g_alphas.tolist(), [float(a) for a in C['g_alphas']])
            self.kernel_idx[nm] = [0] + [1 + i for i in _positions(self.h_grid, [float(h) for h in C['h_grid']])]

    def describe(self):
        return dict(names=list(self.names), g_alphas=self.g_alphas.tolist(), h_grid=self.h_grid)


def ridge_multi(K, C, Y, alphas, per_column=False):
    """Same as cc.masked_ridge; output alpha x evaluation x target (each alpha computed separately)."""
    Y = np.asarray(Y, float); K = np.asarray(K, float); C = np.asarray(C, float)
    nt = Y.shape[1]; na = 1 if per_column else len(alphas)
    out = np.empty((na, len(C), nt), float)
    groups = {}
    for j in range(nt): groups.setdefault(np.isfinite(Y[:, j]).tobytes(), []).append(j)
    for columns in groups.values():
        mask = np.isfinite(Y[:, columns[0]])
        if mask.sum() < 2: raise ValueError('Insufficient labels')
        k = K[np.ix_(mask, mask)]; mean = k.mean(0); grand = float(k.mean())
        k = k - mean[None, :] - mean[:, None] + grand
        c = C[:, mask]; c = c - c.mean(1, keepdims=True) - mean[None, :] + grand
        val, U = eigh(k, check_finite=False)
        tol = 1e-9 * max(1, float(np.max(np.abs(val))))
        if val.min() < -tol: raise ValueError('Materially indefinite training kernel')
        val = np.maximum(val, 0)
        yy = Y[np.ix_(mask, columns)]; mu = yy.mean(0)
        uy = U.T @ (yy - mu); cu = c @ U
        if per_column:
            coefficients = uy / (val[:, None] + len(Y) * np.asarray(alphas)[columns][None, :])
            out[0, :, columns] = (mu + cu @ coefficients).T
        else:
            for ai, alpha in enumerate(alphas):
                out[ai, :, columns] = (mu + cu @ (uy / (val[:, None] + len(Y) * alpha))).T
    return out


def g_kernels(K, train, evaluation, h_grid):
    tr = np.asarray(train, int); ev = np.asarray(evaluation, int)
    kt = np.asarray(K[np.ix_(tr, tr)], float); ce = np.asarray(K[np.ix_(ev, tr)], float)
    yield 'GBLUP', 0., cc.center_trace(kt, ce)[:2]
    diagonal = np.diag(K).astype(float)
    dt = np.maximum(diagonal[tr, None] + diagonal[None, tr] - 2 * kt, 0.)
    dt = (dt + dt.T) * .5; np.fill_diagonal(dt, 0.)
    de = np.maximum(diagonal[ev, None] + diagonal[None, tr] - 2 * ce, 0.)
    med = float(np.median(dt[np.triu_indices(len(dt), 1)]))
    for h in h_grid:
        yield 'RKHS', h, cc.center_trace(np.exp(-h * dt / med), np.exp(-h * de / med))[:2]


def nnls_stack(io, outer, truth):
    """io / outer: line x target x component; fit each target with intercept."""
    n, nt, nc = io.shape; prediction = np.empty((len(outer), nt)); weights = np.empty((nt, nc)); intercepts = np.empty(nt)
    for j in range(nt):
        mask = np.isfinite(truth[:, j]) & np.isfinite(io[:, j]).all(1)
        Z = io[mask, j]; y = truth[mask, j]; zm = Z.mean(0); ym = y.mean()
        w, _ = nnls(Z - zm, y - ym); intercept = ym - zm @ w
        prediction[:, j] = intercept + outer[:, j] @ w; weights[j] = w; intercepts[j] = intercept
    return prediction, weights, intercepts


def select_best(loss, plan, nm, j, candidates_family):
    """Lowest loss; ties: larger alpha, then smaller h (the v1.0 rule), within configuration nm."""
    a_idx = plan.alpha_idx[nm]
    cands = [c for c in plan.kernel_idx[nm] if c in candidates_family]
    return min([(loss[c, a, j], -plan.g_alphas[a], plan.configs[c][1], c, a) for c in cands for a in a_idx],
               key=lambda v: v[:3])


def fit_g_multi(K, train, test, Ytr, inner, plan, verbose=False):
    """fit_g of the v1.0 code for every configuration of `plan`. Returns {config: dict(pred, inner_oof,
    selections)}; inner positions are relative to `train`."""
    n = len(train); nt = Ytr.shape[1]; na = len(plan.g_alphas); nc = len(plan.configs)
    oof = np.full((nc, na, n, nt), np.nan)
    loss = np.zeros((nc, na, nt)); counts = np.zeros(nt, int)
    for s, (itr, iva) in enumerate(inner):
        valid = np.isfinite(Ytr[iva]); counts += valid.sum(0)
        for ci, (fam, h, (kt, cv)) in enumerate(g_kernels(K, train[itr], train[iva], plan.h_grid)):
            P = ridge_multi(kt, cv, Ytr[itr], plan.g_alphas)
            oof[ci][:, iva, :] = P
            loss[ci] += np.nansum((P - Ytr[iva][None, :, :]) ** 2, axis=1)
        if verbose: log('G inner split ' + str(s) + ' complete')
    loss = loss / counts[None, None, :]
    kernels_test = list(g_kernels(K, train, test, plan.h_grid))
    out = {}
    for nm in plan.names:
        selected = []; io = []; pred = []
        for family, fam_cands in [('GBLUP', [0]), ('RKHS', list(range(1, nc)))]:
            best = [select_best(loss, plan, nm, j, fam_cands) for j in range(nt)]
            io.append(np.column_stack([oof[b[3], b[4], :, j] for j, b in enumerate(best)]))
            a_edge = (plan.alpha_idx[nm][0], plan.alpha_idx[nm][-1])
            selections = [dict(family=family, alpha=float(plan.g_alphas[b[4]]), h=plan.configs[b[3]][1],
                               inner_mse=float(b[0]), n_train=n, n_inner_valid=int(counts[j]),
                               alpha_at_grid_edge=bool(b[4] in a_edge)) for j, b in enumerate(best)]
            prediction = np.empty((len(test), nt))
            for ci, (fam, h, (kt, cv)) in enumerate(kernels_test):
                js = [j for j, b in enumerate(best) if b[3] == ci]
                if not js: continue
                alphas = np.array([plan.g_alphas[best[j][4]] for j in js])
                prediction[:, js] = ridge_multi(kt, cv, Ytr[:, js], alphas, per_column=True)[0]
            selected.append(selections); pred.append(prediction)
        out[nm] = dict(pred=np.stack(pred, axis=2), inner_oof=np.stack(io, axis=2), selections=selected)
    del oof
    return out


def make_inner_positions(train, inner_global):
    lookup = {v: i for i, v in enumerate(train)}
    return [(np.array([lookup[v] for v in a if v in lookup], int), np.array([lookup[v] for v in b if v in lookup], int))
            for a, b in inner_global]


def filter_outer(K, train, test, scheme):
    train = np.asarray(train, int)
    if scheme == 'genetic': return train[np.max(K[np.ix_(train, test)], axis=1) <= r4.TAU]
    return train


def standard_rows(ids, test, train, pred, io, ytest, ytrain, fold, family, target, scheme, scale, cohort):
    frames = [pd.DataFrame(dict(line=ids[test], outer_fold=fold, role='test', pred=pred, y_eval=ytest))]
    if io is not None:
        frames.append(pd.DataFrame(dict(line=ids[train], outer_fold=fold, role='inner_oof', pred=io, y_eval=ytrain)))
    return pd.concat(frames, ignore_index=True).assign(family=family, target=target, scheme=scheme, scale=scale, cohort=cohort)


def safe_npz(path, **arrays):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + '.tmp.npz')
    np.savez_compressed(tmp, **arrays); tmp.replace(path)
