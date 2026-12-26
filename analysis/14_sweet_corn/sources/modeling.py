"""Leakage-aware, fixed-covariate, multiple-kernel ridge regression.

All functions receive training and validation arrays separately. Targets may be
missing: each metabolite is fitted/scored only on its observed training values.
"""
from __future__ import annotations
import numpy as np
from scipy.linalg import eigh, solve
from sklearn.model_selection import KFold, GroupKFold


def split_indices(n, folds=3, seed=20260913, groups=None):
    if groups is None:
        return list(KFold(folds, shuffle=True, random_state=seed).split(np.arange(n)))
    return list(GroupKFold(min(folds, len(np.unique(groups)))).split(np.arange(n), groups=groups))


class FeatureTransform:
    def __init__(self, kind):
        self.kind = kind

    def fit(self, x):
        x = np.asarray(x, dtype=np.float64)
        self.mean = np.nanmean(x, axis=0)
        self.mean[~np.isfinite(self.mean)] = 0
        z = np.where(np.isfinite(x), x, self.mean)
        self.scale = z.std(axis=0)
        self.keep = self.scale > 1e-6
        if self.kind == 'G':
            freq = self.mean / 2
            self.keep &= (np.minimum(freq, 1-freq) >= .05) & (np.isfinite(x).mean(axis=0) >= .9)
            self.scale = np.sqrt(np.maximum(2*freq*(1-freq), 1e-12))
        elif self.kind == 'T':
            # Input is log1p TPM, so the threshold below means TPM > 0.1.
            self.keep &= (z > np.log1p(.1)).mean(axis=0) >= .5
        if not self.keep.any():
            raise ValueError(f'No usable {self.kind} features in training fold')
        self.scale[self.scale < 1e-6] = 1
        xt = self.transform(x)
        self.kernel_scale = np.mean(np.sum(xt*xt, axis=1))
        return self

    def transform(self, x):
        z = np.asarray(x, dtype=np.float64)[:, self.keep]
        mean = self.mean[self.keep]
        return (np.where(np.isfinite(z), z, mean) - mean) / self.scale[self.keep]

    def kernels(self, train, test):
        a, b = self.transform(train), self.transform(test)
        return a @ a.T / self.kernel_scale, b @ a.T / self.kernel_scale


def covariate_design(train, test):
    mean = np.mean(train, axis=0)
    scale = np.std(train, axis=0)
    keep = scale > 1e-8
    a = (train[:, keep] - mean[keep]) / scale[keep]
    b = (test[:, keep] - mean[keep]) / scale[keep]
    return np.column_stack([np.ones(len(a)), a]), np.column_stack([np.ones(len(b)), b])


def linear_predict_t(g_train, t_train, g_test, alpha=10.):
    """Fixed-alpha, genome-only expression prediction; no test T is accepted."""
    transform = FeatureTransform('G').fit(g_train)
    k, kt = transform.kernels(g_train, g_test)
    mean = t_train.mean(axis=0)
    # Compute the small n_test x n_train smoothing matrix first.
    weights = solve(k + alpha*np.eye(len(k)), kt.T, assume_a='pos').T
    return mean + weights @ (t_train-mean)


def crossfit_t(g_train, t_train, g_test, groups=None, folds=3, seed=20260913, alpha=10.):
    """OOF predictions for stage-two training, full-training fit for deployment."""
    oof = np.empty_like(t_train, dtype=np.float64)
    for a, b in split_indices(len(g_train), folds, seed, groups):
        oof[b] = linear_predict_t(g_train[a], t_train[a], g_train[b], alpha)
    test = linear_predict_t(g_train, t_train, g_test, alpha)
    return oof, test


def build_kernels(g_train, t_train, g_test, t_test, stack=False, groups=None, seed=20260913, t_kind='T'):
    kernels, counts = {}, {}
    if g_train is not None:
        fg = FeatureTransform('G').fit(g_train)
        kernels['G'] = fg.kernels(g_train, g_test)
        counts['G'] = int(fg.keep.sum())
    if t_train is not None:
        ft = FeatureTransform(t_kind).fit(t_train)
        kernels['T'] = ft.kernels(t_train, t_test)
        counts['T'] = int(ft.keep.sum())
    if stack:
        pt, pv = crossfit_t(g_train, t_train, g_test, groups=groups, seed=seed)
        fp = FeatureTransform('predT').fit(pt)
        kernels['predT'] = fp.kernels(pt, pv)
        counts['predT'] = int(fp.keep.sum())
    return kernels, counts


def candidates(have_g=True, have_t=True, stack=True):
    specs = {'C': [(0., 0., 0., 1.)]}
    alphas = [.01, .1, 1., 10., 100.]
    if have_g:
        specs['C+G'] = [(1., 0., 0., a) for a in alphas]
    if have_t:
        specs['C+T'] = [(0., 1., 0., a) for a in alphas]
    if have_g and have_t:
        specs['C+G+T'] = [(w, 1-w, 0., a) for w in [0., .25, .5, .75, 1.] for a in alphas]
    if stack:
        specs['C+predT'] = [(0., 0., 1., a) for a in alphas]
        specs['C+G+predT'] = [(w, 0., 1-w, a) for w in [0., .5, 1.] for a in alphas]
    return specs


def candidate_predictions(kernels, c_train, c_test, y, specs):
    """Generalized ridge with unpenalized C, grouped by missing-label pattern.

    beta=(C' A^-1 C)^-1 C' A^-1 y, dual=A^-1(y-C beta),
    A=K+alpha I. Labels are never imputed. Eigendecompositions are reused.
    """
    unique = sorted(set(s for options in specs.values() for s in options))
    result = {s: np.full((len(c_test), y.shape[1]), np.nan) for s in unique}
    patterns = {}
    for j in range(y.shape[1]):
        mask = np.isfinite(y[:, j])
        patterns.setdefault(mask.tobytes(), (mask, []))[1].append(j)
    weights = sorted(set(s[:3] for s in unique))
    for weight in weights:
        kg = np.zeros((len(y), len(y)))
        kv = np.zeros((len(c_test), len(y)))
        for name, w in zip(['G', 'T', 'predT'], weight):
            if w:
                kg += w*kernels[name][0]
                kv += w*kernels[name][1]
        for mask, cols in patterns.values():
            if mask.sum() < 10:
                raise ValueError('Fewer than 10 observed training targets')
            cm, ym = c_train[mask], y[np.ix_(mask, cols)]
            eig, u = eigh(kg[np.ix_(mask, mask)], check_finite=False)
            uc, uy = u.T @ cm, u.T @ ym
            for spec in [s for s in unique if s[:3] == weight]:
                denom = np.maximum(eig, 0) + spec[3]
                ai_c = u @ (uc/denom[:, None])
                ai_y = u @ (uy/denom[:, None])
                # Pinv also handles absent/aliased batch columns without label leakage.
                beta = np.linalg.pinv(cm.T @ ai_c, rcond=1e-10) @ (cm.T @ ai_y)
                dual = ai_y - ai_c @ beta
                result[spec][:, cols] = c_test @ beta + kv[:, mask] @ dual
    return result


def select_specs(inner_results, specs, n_targets):
    best = {}
    for model, options in specs.items():
        errors = np.zeros((len(options), n_targets))
        counts = np.zeros_like(errors)
        for truth, predictions in inner_results:
            observed = np.isfinite(truth)
            for i, spec in enumerate(options):
                if not np.isfinite(predictions[spec][observed]).all():
                    raise ValueError('Nonfinite validation predictions; cannot select hyperparameters')
                diff = predictions[spec] - truth
                errors[i] += np.nansum(diff**2, axis=0)
                counts[i] += observed.sum(axis=0)
        mse = errors / np.maximum(counts, 1)
        best[model] = [options[i] for i in np.argmin(mse, axis=0)]
    return best


def metric_values(y, p):
    from scipy.stats import pearsonr, spearmanr
    keep = np.isfinite(y) & np.isfinite(p)
    y, p = y[keep], p[keep]
    mse = np.mean((y-p)**2)
    return {'n': len(y), 'r2': float(1-np.sum((y-p)**2)/np.sum((y-y.mean())**2)),
            'rmse_log2': float(np.sqrt(mse)),
            'pearson_r': float(pearsonr(y,p).statistic),
            'spearman_r': float(spearmanr(y,p).statistic)}
