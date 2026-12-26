"""step12 linear, kernel, PLS and elastic-net model adapters.

fit_grid returns predictions[candidate, evaluation], stable `candidates`,
actual `alphas` (None when not a ridge/elastic-net parameter), candidate_axis,
and metadata. Features and labels must already be fitted/filtered using only
the current training rows. No evaluation labels enter this module.

Fixed kernel centering/ridge and RKHS are reused through FrozenRuntime.
New conventions: G2 uses convex additive/dominance mixing, with the dominance
dosage H=G*(2-G), training-mean imputation and centering without marker SD
scaling. REML profiles an intercept and the genetic variance, using training
labels alone. These conventions are recorded in every result.
"""
from __future__ import annotations

import math
import warnings
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize_scalar


def _arrays(X_train, y_train, X_eval):
    x, y, z = np.asarray(X_train, float), np.asarray(y_train, float), np.asarray(X_eval, float)
    if x.ndim != 2 or z.ndim != 2 or x.shape[1] != z.shape[1] or y.shape != (len(x),):
        raise ValueError('Expected train[n,p], labels[n], evaluation[m,p]')
    if len(y) < 3 or not x.shape[1] or not np.isfinite(x).all() or not np.isfinite(z).all() or not np.isfinite(y).all():
        raise ValueError('Need at least three finite training labels and finite preprocessed features')
    if np.std(y) <= 0:
        raise ValueError('Constant training label')
    return x, y, z


def _alpha_values(params, family):
    value = params.get('alphas', [params['alpha']] if 'alpha' in params else None)
    if value is None:
        value = 10. ** np.linspace(-9, 4, 53) if family == 'T1' else 10. ** np.linspace(-7, 4, 45)
    values = np.atleast_1d(value).astype(float)
    if not len(values) or not np.isfinite(values).all() or np.any(values < 1e-15):
        raise ValueError('Ridge alpha must be finite and at least 1e-15')
    return values


def _return(predictions, candidates, alphas, axis, meta):
    predictions = np.asarray(predictions, dtype=float)
    if predictions.ndim == 1:
        predictions = predictions[None, :]
    if predictions.ndim != 2 or predictions.shape[0] != len(candidates) or not np.isfinite(predictions).all():
        raise ValueError('Invalid grid predictions')
    return dict(predictions=predictions, candidates=list(candidates),
                alphas=None if alphas is None else np.asarray(alphas, float),
                candidate_axis=axis, meta=meta)


def _frozen_rkhs(rt):
    if hasattr(rt, 'fm') and hasattr(rt.fm, 'rkhs'):
        return rt.fm.rkhs
    if not hasattr(rt, '_tuning_fm_rkhs'):
        rt._tuning_fm_rkhs = rt.extract('tuning_grid_frozen_fm', rt.data / 'meta/step4/final_models_step4.py',
                                    ['rkhs'], dict(cc=rt.cc))
    return rt._tuning_fm_rkhs.rkhs


def reml_profile(K, y, log_delta_bounds=(-32., 32.)):
    """Intercept REML for y ~ N(mu*1, sigma_g2*(K+delta*I)).

Profiles mu and sigma_g2. Numeric bounds concern the variance ratio delta;
boundary hits are reported. K is the already centered/trace-normalized kernel.
"""
    K, y = np.asarray(K, float), np.asarray(y, float)
    n = len(y)
    if K.shape != (n, n) or n < 3 or not np.isfinite(K).all() or not np.isfinite(y).all():
        raise ValueError('Invalid REML input')
    values, vectors = eigh((K + K.T) * .5, check_finite=False)
    tolerance = 1e-9 * max(1., float(np.max(np.abs(values))))
    if values.min() < -tolerance:
        raise ValueError('Materially indefinite REML kernel')
    values = np.maximum(values, 0.)
    one = vectors.T @ np.ones(n)
    projected_y = vectors.T @ y
    df = n - 1

    def details(log_delta):
        delta = math.exp(float(log_delta))
        diagonal = values + delta
        inverse = 1. / diagonal
        one_v_one = float(np.dot(one * inverse, one))
        one_v_y = float(np.dot(one * inverse, projected_y))
        mu = one_v_y / one_v_one
        residual = projected_y - one * mu
        quadratic = float(np.dot(residual * inverse, residual))
        sigma_g2 = quadratic / df
        if not sigma_g2 > 0:
            raise ValueError('Degenerate REML residual variance')
        objective = .5 * (df * (math.log(2 * math.pi) + 1 + math.log(sigma_g2))
                          + float(np.log(diagonal).sum()) + math.log(one_v_one))
        return objective, mu, sigma_g2, delta

    low, high = map(float, log_delta_bounds)
    # A coarse scan protects the scalar search from a non-unimodal profile.
    scan = np.linspace(low, high, 65)
    scan_loss = np.asarray([details(v)[0] for v in scan])
    best_index = int(np.argmin(scan_loss))
    lo = float(scan[max(0, best_index - 1)])
    hi = float(scan[min(len(scan) - 1, best_index + 1)])
    optimum = minimize_scalar(lambda v: details(v)[0], bounds=(lo, hi), method='bounded',
                              options=dict(xatol=1e-9, maxiter=300))
    candidates = [(float(scan[best_index]), float(scan_loss[best_index])),
                  (float(optimum.x), float(optimum.fun)), (low, details(low)[0]), (high, details(high)[0])]
    chosen, objective = min(candidates, key=lambda item: item[1])
    objective, mu, sigma_g2, delta = details(chosen)
    return dict(delta=delta, sigma_g2=sigma_g2, sigma_e2=delta * sigma_g2,
                intercept=mu, negative_restricted_log_likelihood=objective,
                log_delta=chosen, bounds=[low, high],
                boundary=abs(chosen - low) < 1e-5 or abs(chosen - high) < 1e-5,
                optimizer_success=bool(optimum.success), training_rows=n,
                profile='intercept and sigma_g2 profiled; delta=sigma_e2/sigma_g2',
                coarse_scan_points=len(scan))


def _dominance_kernel(raw_train, raw_eval, expected_shape, rt):
    a, b = np.asarray(raw_train, float), np.asarray(raw_eval, float)
    if a.shape != expected_shape[0] or b.shape != expected_shape[1]:
        raise ValueError('Dominance raw dosages must match the selected additive feature columns and rows')
    for array in (a, b):
        finite = array[np.isfinite(array)]
        if np.any(finite < 0) or np.any(finite > 2):
            raise ValueError('Dominance requires raw 0..2 dosages, not standardized features')
    h = a * (2 - a)
    e = b * (2 - b)
    mean = np.nanmean(h, axis=0)
    h = np.where(np.isfinite(h), h, mean)
    e = np.where(np.isfinite(e), e, mean)
    keep = np.isfinite(mean) & (np.nanstd(h, axis=0) > 1e-12)
    if not keep.any():
        return (np.zeros((len(a), len(a))), np.zeros((len(b), len(a))),
                dict(n_dominance_markers=0, dominance_kernel_degenerate=True,
                     dominance_convention='No training-variable heterozygosity; zero dominance covariance, giving intercept-only prediction at w=1'))
    h = h[:, keep] - mean[keep]
    e = e[:, keep] - mean[keep]
    K, C = rt.cc.block_kernel(h, e)
    return K, C, dict(n_dominance_markers=int(keep.sum()),
                      dominance_convention='H=G*(2-G); training-mean imputed and centered; no marker SD scaling; fixed center_trace normalization')


def _elastic_net(params, x, y, z):
    from sklearn.linear_model import enet_path
    l1_ratio = float(params['l1_ratio'])
    if not 0 < l1_ratio <= 1:
        raise ValueError('l1_ratio must be in (0,1]')
    ratios = np.atleast_1d(params.get('alpha_ratios', [params['alpha_ratio']] if 'alpha_ratio' in params else
                                    10. ** np.linspace(-4, 0, 40))).astype(float)
    if not np.isfinite(ratios).all() or np.any(ratios <= 0):
        raise ValueError('Elastic-net alpha ratios must be finite and positive')
    xm, ym = x.mean(0), float(y.mean())
    xc, yc = np.asfortranarray(x - xm), y - ym
    alpha_max = float(np.max(np.abs(xc.T @ yc)) / (len(y) * l1_ratio))
    alphas = np.maximum(alpha_max * ratios, 1e-15)
    ordered = np.unique(alphas)[::-1]
    max_iter, tol = int(params.get('max_iter', 100000)), float(params.get('tol', 1e-7))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        path, coefficients, dual_gaps, n_iters = enet_path(xc, yc, l1_ratio=l1_ratio,
            alphas=ordered, tol=tol, max_iter=max_iter, return_n_iter=True, precompute=False)
    lookup = {float(alpha): index for index, alpha in enumerate(path)}
    columns = [lookup[float(alpha)] for alpha in alphas]
    predictions = ((z - xm) @ coefficients[:, columns] + ym).T
    return _return(predictions, ratios.tolist(), alphas, 'alpha_ratio',
                   dict(l1_ratio=l1_ratio, alpha_max=alpha_max,
                        alpha_max_source='max(abs(X_centered.T @ y_centered))/(n_train*l1_ratio)',
                        alpha_floor=1e-15, alpha_ratios=ratios.tolist(),
                        n_iter=[int(n_iters[j]) for j in columns],
                        dual_gaps=[float(dual_gaps[j]) for j in columns],
                        converged=all(int(n_iters[j]) < max_iter for j in columns),
                        tolerance=tol, max_iter=max_iter,
                        warnings=[str(item.message) for item in caught],
                        intercept=ym, estimator='sklearn.linear_model.enet_path'))


def _pls(params, x, y, z):
    from sklearn.cross_decomposition import PLSRegression
    requested = params.get('components', [params['n_components']] if 'n_components' in params else
                           range(1, min(60, len(y) - 1, x.shape[1]) + 1))
    components = np.atleast_1d(list(requested) if isinstance(requested, range) else requested)
    if not np.isfinite(components).all() or np.any(components != components.astype(int)):
        raise ValueError('PLS components must be integer counts')
    components = components.astype(int)
    maximum = min(len(y) - 1, x.shape[1])
    if not len(components) or np.any(components < 1) or np.any(components > maximum):
        raise ValueError('PLS component count outside current training rank bound')
    model = PLSRegression(n_components=int(components.max()), scale=False,
                          max_iter=int(params.get('max_iter', 500)), tol=float(params.get('tol', 1e-8)))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.fit(x, y)
    x_mean, y_mean = x.mean(0), float(y.mean())
    predictions = []
    for k in components:
        W, P, Q = model.x_weights_[:, :k], model.x_loadings_[:, :k], model.y_loadings_[:, :k]
        rotations = W @ np.linalg.pinv(P.T @ W)
        coefficients = rotations @ Q.T
        predictions.append(((z - x_mean) @ coefficients).ravel() + y_mean)
    return _return(np.asarray(predictions), components.tolist(), None, 'n_components',
                   dict(estimator='sklearn.cross_decomposition.PLSRegression', scale=False,
                        reused_maximum_component_fit=True, maximum_components=int(components.max()),
                        n_iter=[int(v) for v in model.n_iter_],
                        warnings=[str(item.message) for item in caught],
                        effective_training_rank_bound=maximum))


def fit_grid(family, params, X_train, y_train, X_eval, *, rt, raw_G_train=None, raw_G_eval=None):
    """Fit candidates using training data only; predict the supplied evaluation rows.

Kernel params: alphas/alpha; G3 additionally h; G2 dominance_weight (or w).
T4/T5: gamma_c (or c) yields gamma=c/p; explicit gamma is also accepted.
T5: C and epsilon_fraction (epsilon alias, measured in training-label SD).
T2/G4: l1_ratio and alpha_ratios/alpha_ratio. T3: components/n_components.
G1 uses REML; G1_grid uses the regularization grid. C1 is intentionally pending.
"""
    x, y, z = _arrays(X_train, y_train, X_eval)
    params = dict(params)
    if family in ('T2', 'G4'):
        return _elastic_net(params, x, y, z)
    if family == 'T3':
        return _pls(params, x, y, z)
    if family == 'C1':
        raise NotImplementedError('C1 requires caller-supplied separately selected T/G kernels; not implemented in this adapter')
    if family == 'T5':
        from sklearn.svm import SVR
        gamma = float(params.get('gamma', params.get('gamma_c', params.get('c', 1.)) / x.shape[1]))
        C = float(params['C'])
        epsilon_fraction = float(params.get('epsilon_fraction', params.get('epsilon', .1)))
        if gamma <= 0 or C <= 0 or epsilon_fraction < 0:
            raise ValueError('Invalid SVR hyperparameter')
        epsilon = epsilon_fraction * float(np.std(y))
        model = SVR(kernel='rbf', C=C, gamma=gamma, epsilon=epsilon,
                    tol=float(params.get('tol', 1e-3)), cache_size=float(params.get('cache_size', 256)))
        model.fit(x, y)
        return _return(model.predict(z), [dict(C=C, gamma=gamma, epsilon_fraction=epsilon_fraction)], None,
                       'svr_configuration', dict(C=C, gamma=gamma, epsilon=epsilon,
                            epsilon_fraction=epsilon_fraction, training_label_std=float(np.std(y)),
                            n_support=int(model.n_support_.sum()), converged=model.fit_status_ == 0,
                            estimator='sklearn.svm.SVR'))
    meta = dict(family=family, n_train=len(y), n_features=x.shape[1],
                frozen_math='cc.center_trace/block_kernel and cc.masked_ridge',
                ridge_alpha_convention='regularization=n_training_covariate_rows * alpha')
    if family in ('T1', 'G1', 'G1_grid', 'G2'):
        K, C = rt.cc.block_kernel(x, z)
    elif family == 'G3':
        h = float(params['h'])
        if not 2. ** -12 <= h <= 2. ** 12:
            raise ValueError('RKHS h outside protocol hard bounds')
        raw_K, raw_C = x @ x.T / x.shape[1], z @ x.T / x.shape[1]
        diagonal_train = np.sum(x * x, axis=1) / x.shape[1]
        diagonal_eval = np.sum(z * z, axis=1) / x.shape[1]
        K, C, median = _frozen_rkhs(rt)(raw_K, raw_C, diagonal_train, diagonal_eval, h)
        if not median > 0 or not np.isfinite(K).all():
            raise ValueError('Degenerate training RKHS distance median')
        K, C, _ = rt.cc.center_trace(K, C)
        meta.update(h=h, training_squared_distance_median=float(median),
                    rkhs_source='unchanged final_models_step4.rkhs AST', most_linear_direction='lower_h')
    elif family == 'T4':
        from sklearn.metrics.pairwise import rbf_kernel
        gamma = float(params.get('gamma', params.get('gamma_c', params.get('c', 1.)) / x.shape[1]))
        if gamma <= 0:
            raise ValueError('RBF gamma must be positive')
        K, C, _ = rt.cc.center_trace(rbf_kernel(x, x, gamma=gamma), rbf_kernel(z, x, gamma=gamma))
        meta.update(gamma=gamma, gamma_c=gamma * x.shape[1], most_linear_direction='lower_gamma')
    else:
        raise ValueError('Unsupported grid family: ' + str(family))
    if family == 'G2':
        weight = float(params.get('dominance_weight', params.get('w', 0.)))
        if not 0 <= weight <= 1:
            raise ValueError('Dominance weight must be within [0,1]')
        if weight:
            if raw_G_train is None or raw_G_eval is None:
                raise ValueError('Positive dominance weight requires selected raw genotype dosages')
            DK, DC, info = _dominance_kernel(raw_G_train, raw_G_eval, (x.shape, z.shape), rt)
            K, C = (1 - weight) * K + weight * DK, (1 - weight) * C + weight * DC
            meta.update(info)
        meta.update(dominance_weight=weight,
                    mixture_convention='(1-w)*center_trace(additive) + w*center_trace(dominance)')
    if family == 'G1':
        bounds = list(params.get('reml_log_delta_bounds', (-32., 32.)))
        bounds[0] = max(float(bounds[0]), math.log(len(y) * 1e-15))
        reml = reml_profile(K, y, bounds)
        alpha = max(reml['delta'] / len(y), 1e-15)
        predictions, _ = rt.cc.masked_ridge(K, C, y, [alpha])
        meta.update(reml=reml, alpha=alpha, alpha_floor_applied=(alpha != reml['delta'] / len(y)),
                    converged=reml['optimizer_success'] and not reml['boundary'])
        return _return(predictions, ['REML'], [alpha], 'variance_estimation', meta)
    alphas = _alpha_values(params, family)
    predictions, _ = rt.cc.masked_ridge(K, C, y, alphas)
    return _return(predictions, alphas.tolist(), alphas, 'alpha', meta)
