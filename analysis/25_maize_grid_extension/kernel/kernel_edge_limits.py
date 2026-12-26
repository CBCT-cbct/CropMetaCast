"""kernel_edge_limits.py -- classify the grid-end selections of the maize kernel nested run (v1.1) by the
prediction change in the corresponding limit (second-round correction rule; see
24_production_corrections/edge_limits_rice.py).

For every outer fold (random, genetic), target column (L1 and L0 scale) and G component (GBLUP, RKHS)
whose selected alpha or bandwidth h sits at an end of its grid, the component is refitted on the fold's
training lines at the end, in the limit and two grid steps beyond, and the largest change of the outer-test
predictions is recorded in units of the standard deviation of the training labels; the change of the
production model (NNLS G stack) is the component change times the component's stack weight (weights held
fixed). A grid end is "used" when the component's stack weight is > 0.
Limits: alpha -> 0: minimum-norm interpolation on the centred, trace-scaled training kernel (eigenvalues
> 1e-12 x the largest); alpha -> infinity: the training mean. RKHS h -> 0: exp(-h d / median) centred and
trace-scaled tends to the centred, trace-scaled GBLUP kernel (d is the squared distance of that kernel), so
the limit is the GBLUP kernel at the same alpha; h -> infinity: the training mean. Two grid steps: alpha x
10^+-0.5, h x 4^+-1. The smallest eigenvalue of the training kernel is reported next to n_train x alpha.

Usage (inside the analysis container): MAIZE_KERNEL_INPUTS=INPUTS MAIZE_KERNEL_OUT=OUT \\
  python kernel_edge_limits.py --config v1.1 --dest OUT.csv [--summary OUT_summary.csv]
"""
import argparse
from kernel_models import *  # noqa: F401,F403  (GRID_CONFIGS, g_kernels, ridge_multi, OUT, SCHEMES, ...)

TOL_SD = 1e-3


def centred(kt, cv, mask):
    k = kt[np.ix_(mask, mask)]
    mean = k.mean(0)
    grand = float(k.mean())
    k = k - mean[None, :] - mean[:, None] + grand
    c = cv[:, mask]
    c = c - c.mean(1, keepdims=True) - mean[None, :] + grand
    return k, c


def ridge_one(kt, cv, y, alpha):
    return ridge_multi(kt, cv, y[:, None], [alpha])[0][:, 0]


def ridge_limit0(kt, cv, y):
    mask = np.isfinite(y)
    k, c = centred(kt, cv, mask)
    val, U = eigh(k, check_finite=False)
    val = np.maximum(val, 0.)
    keep = val > 1e-12 * float(val.max())
    mu = float(y[mask].mean())
    return mu + (c @ U[:, keep]) @ ((U[:, keep].T @ (y[mask] - mu)) / val[keep]), float(val.min())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='v1.1')
    ap.add_argument('--dest', required=True)
    ap.add_argument('--summary', default=None)
    a = ap.parse_args()
    C = GRID_CONFIGS[a.config]
    alphas = [float(x) for x in C['g_alphas']]
    hs = [float(x) for x in C['h_grid']]
    key = a.config.replace('.', '_')
    d = load_setup()
    targets = d['targets'].tolist()
    nt = len(targets)
    rows = []
    for scheme in SCHEMES:
        for k in range(5):
            z = dict(np.load(OUT / f'checkpoints/nested/{scheme}_{k}.npz', allow_pickle=False))
            tr, te, Ytr = z['train'], z['test'], z['y_train']
            sel = json.loads(str(z[key + '__selections_json']))
            W = z[key + '__weights']
            kern = {}

            def kernel(fam, h):
                kk = (fam, float(h))
                if kk not in kern:
                    for f_, h_, (kt, cv) in g_kernels(d['K'], tr, te, [h] if fam == 'RKHS' else []):
                        kern[(f_, float(h_))] = (kt, cv)
                return kern[kk]
            for jj in range(Ytr.shape[1]):
                y = Ytr[:, jj]
                mask = np.isfinite(y)
                sd = float(np.std(y[mask]))
                for m, fam in enumerate(['GBLUP', 'RKHS']):
                    s = sel[m][jj]
                    al, h = float(s['alpha']), float(s['h'])
                    ends = []
                    if al == alphas[0]: ends.append(('alpha', 'lower'))
                    if al == alphas[-1]: ends.append(('alpha', 'upper'))
                    if fam == 'RKHS' and h == hs[0]: ends.append(('h', 'lower'))
                    if fam == 'RKHS' and h == hs[-1]: ends.append(('h', 'upper'))
                    for par, end in ends:
                        kt, cv = kernel(fam, h)
                        p_end = ridge_one(kt, cv, y, al)
                        min_eig = np.nan
                        if par == 'alpha':
                            p_two = ridge_one(kt, cv, y, al * 10.0 ** (0.5 if end == 'upper' else -0.5))
                            if end == 'upper':
                                p_lim = np.full(len(te), float(y[mask].mean()))
                            else:
                                p_lim, min_eig = ridge_limit0(kt, cv, y)
                        else:
                            ktw, cvw = kernel('RKHS', h * (4.0 if end == 'upper' else 0.25))
                            p_two = ridge_one(ktw, cvw, y, al)
                            if end == 'upper':
                                p_lim = np.full(len(te), float(y[mask].mean()))
                            else:
                                ktg, cvg = kernel('GBLUP', 0.)
                                p_lim = ridge_one(ktg, cvg, y, al)
                        ch = float(np.max(np.abs(p_lim - p_end))) / sd
                        w = float(W[jj][m])
                        rows.append(dict(scheme=scheme, outer_fold=k, target=targets[jj % nt],
                                         scale='L1' if jj < nt else 'L0', family=fam, parameter=par, end=end,
                                         alpha=al, h=h, stack_weight=w, used=w > 0, n_train=int(mask.sum()),
                                         n_alpha=float(len(y) * al), min_eigenvalue=min_eig,
                                         max_abs_change_sd=ch, weighted_change_sd=ch * w,
                                         two_step_change_sd=float(np.max(np.abs(p_two - p_end))) / sd,
                                         classification=('natural (limit change <= 1e-3 SD)' if ch <= TOL_SD
                                                         else 'genuine (limit change > 1e-3 SD)')))
            log(f'{scheme} fold {k}: {len(rows)} edge rows so far')
    df = pd.DataFrame(rows)
    csv(a.dest, df)
    if a.summary and len(df):
        g = df.groupby(['scale', 'family', 'parameter', 'end', 'used', 'classification'])
        csv(a.summary, g.agg(n=('target', 'size'), max_change_sd=('max_abs_change_sd', 'max'),
                             max_weighted_change_sd=('weighted_change_sd', 'max'),
                             max_two_step_change_sd=('two_step_change_sd', 'max'),
                             min_eigenvalue_min=('min_eigenvalue', 'min'), n_alpha=('n_alpha', 'max')).reset_index())
    log(f'done: {len(df)} rows')


if __name__ == '__main__':
    main()
