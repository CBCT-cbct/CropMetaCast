"""Explicit step12 search spaces, following handoff section 6 and addendum A1."""
from __future__ import annotations
import numpy as np
from tuning_tuning import GridAxis, SearchDimension


def cat(values):
    return SearchDimension('categorical', choices=tuple(values))


def continuous(low, high, log=False, hard_low=None, hard_high=None, linear_edge=None):
    return SearchDimension('float', low, high, log, hard_low=hard_low,
                           hard_high=hard_high, linear_edge=linear_edge)


def integer(low, high, log=False):
    return SearchDimension('int', low, high, log)


def axis(name, values, kind='categorical', **kwargs):
    return GridAxis(name, list(values), kind, **kwargs)


def grid_spec(family, max_components=60):
    """Return axes and fixed values; explicit None denotes all retained features."""
    feature = []
    if family.startswith('T'):
        if family == 'T1':
            feature = [axis('filter_fraction', [.2, .5, .8]),
                       axis('top_k', [500, 1000, 2000, 5000, 10000, None]),
                       axis('technical', [False, True])]
        else:
            feature = [axis('top_k', [500, 1000, 2000, 5000, None])]
    elif family in {'G1', 'G1_grid', 'G2', 'G3', 'G4'}:
        feature = [axis('maf', [.01, .05]), axis('density', [1, 2, 4])]
    if family == 'T1':
        return feature + [axis('alpha', 10. ** np.linspace(-9, 4, 53), 'log')], {}
    if family in {'T2', 'G4'}:
        if family == 'G4':
            feature += [axis('marginal_k', [1000, 5000, 20000, None])]
        return feature + [axis('l1_ratio', [.01, .05, .1, .3, .5, .7, .9, 1.]),
                          axis('alpha_ratio', 10. ** np.linspace(-4, 0, 40), 'log', hard_low=1e-15)], ({'filter_fraction': .5} if family == 'T2' else {})
    if family == 'T3':
        return feature + [axis('n_components', range(1, min(60, max_components) + 1),
                               'integer', hard_low=1, hard_high=max_components)], {'filter_fraction': .5}
    if family == 'G1':
        return feature, {'variance_estimator': 'REML'}
    if family in {'G1_grid', 'G2', 'G3'}:
        if family == 'G2':
            feature += [axis('dominance_weight', np.linspace(0, 1, 11))]
        if family == 'G3':
            feature += [axis('h', 2. ** np.arange(-6, 7), 'log', linear_edge='lower')]
        return feature + [axis('alpha', 10. ** np.linspace(-7, 4, 45), 'log')], {}
    if family == 'G5':
        return [axis('model', ['BayesB', 'BayesC']), axis('R2', [.25, .5])], {}
    if family == 'G11':
        return [axis('threshold', [1e-4, 1e-5, 4.155e-6, 1e-7]),
                axis('top', [1, 3, 5, 10]), axis('window_bp', [500000, 1000000, 2000000])], {}
    if family == 'G12':
        return [axis('window_bp', [50000, 250000, 1000000]),
                axis('threshold', [1e-4, 1e-5, 1e-6]),
                axis('weight', np.linspace(0, 1, 21))], {}
    if family == 'C1':
        return [axis('weight', np.linspace(0, 1, 21)),
                axis('alpha', 10. ** np.linspace(-9, 4, 53), 'log')], {}
    raise ValueError(f'No fixed grid for {family}')


def optuna_spec(family):
    if family not in {f'T{i}' for i in range(4, 12)} | {f'G{i}' for i in range(6, 11)}:
        raise ValueError(f'No fixed Optuna specification for {family}')
    dims = {}
    if family in {'T4', 'T5'}:
        dims.update(filter_fraction=cat([.2, .5, .8]),
                    top_k=cat([500, 1000, 2000, 5000, 10000, None]),
                    # Handoff T4/T5: gamma = c / p. Bounds apply to c;
                    # lower c approaches the linear-kernel limit.
                    gamma_c=continuous(1e-3, 1e2, True, hard_low=2. ** -12,
                                       hard_high=2. ** 12, linear_edge='lower'))
        if family == 'T4':
            dims['alpha'] = continuous(1e-6, 1e3, True, hard_low=1e-15)
        else:
            dims.update(C=continuous(1e-3, 1e4, True, hard_low=1e-15),
                        epsilon_fraction=continuous(.01, 1., hard_low=0.))
        return dims
    kind = family[0]
    number = int(family[1:])
    if kind == 'G':
        dims.update(maf=cat([.01, .05]), density=cat([1, 2, 4]))
        if number in {6, 7, 8, 9}:
            dims['marginal_k'] = cat([1000, 5000, 20000])
    elif number in {6, 7, 8, 9}:
        dims['top_k'] = cat([500, 1000, 2000, 5000] + ([] if number == 7 else [None]))
    if number == 6:
        dims.update(learning_rate=continuous(.003, .3, True, hard_low=1e-8),
                    num_leaves=integer(2, 64), max_depth=cat([-1, 2, 3, 4, 5, 6, 7, 8]),
                    min_child_samples=integer(3, 60),
                    feature_fraction=continuous(.005, .8, hard_low=1e-8, hard_high=1.),
                    bagging_fraction=continuous(.4, 1., hard_low=1e-8, hard_high=1.),
                    bagging_freq=cat([0, 1, 5]),
                    lambda_l1=continuous(1e-8, 10., True, hard_low=1e-15),
                    lambda_l2=continuous(1e-8, 100., True, hard_low=1e-15),
                    min_gain_to_split=continuous(0., 1., hard_low=0.))
    elif number == 7:
        dims.update(eta=continuous(.003, .3, True, hard_low=1e-8), max_depth=integer(1, 8),
                    min_child_weight=continuous(1., 50., hard_low=0.),
                    subsample=continuous(.4, 1., hard_low=1e-8, hard_high=1.),
                    colsample_bytree=continuous(.01, .8, hard_low=1e-8, hard_high=1.),
                    **{'lambda': continuous(1e-8, 100., True, hard_low=1e-15),
                       'alpha': continuous(1e-8, 10., True, hard_low=1e-15),
                       'gamma': continuous(0., 5., hard_low=0.)})
    elif number in {8, 9}:
        dims.update(max_features=cat([.001, .005, .01, .05, .1, .3, 'sqrt']),
                    min_samples_leaf=cat([1, 2, 3, 5, 10, 20]), max_depth=cat([None, 5, 10, 20]),
                    bootstrap=cat([True, False]), max_samples=cat([.5, .7, 1.]))
    elif number in {10, 11}:
        dims.update(layers=integer(1, 4), width=integer(16, 512, True),
                    dropout=continuous(0., .7, hard_low=0., hard_high=.95),
                    weight_decay=continuous(1e-6, 1e2, True, hard_low=1e-15),
                    learning_rate=continuous(1e-5, 1e-2, True, hard_low=1e-10),
                    batch_size=cat([16, 32, 64]))
        dims['representation'] = cat(([f'pca_{k}' for k in [20, 50, 100, 200, 300]] +
                                      [f'genes_{k}' for k in [500, 1000, 2000]]) if kind == 'T'
                                     else [f'pca_{k}' for k in [20, 50, 100, 200, 500]])
    else:
        raise ValueError(f'No fixed Optuna specification for {family}')
    return dims


FEATURE_KEYS = {'filter_fraction', 'top_k', 'technical', 'maf', 'density',
                'marginal_k', 'pca_components', 'representation'}


def split_params(params):
    features = {k: v for k, v in params.items() if k in FEATURE_KEYS}
    model = {k: v for k, v in params.items() if k not in FEATURE_KEYS}
    rep = features.pop('representation', None)
    if rep:
        kind, value = rep.split('_')
        features['pca_components' if kind == 'pca' else 'top_k'] = int(value)
    if model.get('bootstrap') is False:
        model.pop('max_samples', None)
    return features, model


def simplicity(params):
    """Prespecified lexicographic one-SE complexity ordering.

    Prefer fewer T features/marginal G features/PCA dimensions, larger G density
    stride and MAF threshold, no technical correction, fewer PLS components,
    fewer MLP layers/width, then stronger ridge/elastic regularization and L1.
    This ordering never uses outer performance; ties use inner loss then trial.
    """
    feature, model = split_params(params)
    return (feature.get('top_k') or 10**9, feature.get('marginal_k') or 10**9,
            feature.get('pca_components') or 10**9, -feature.get('density', 1),
            -feature.get('maf', 0.), bool(feature.get('technical', False)), model.get('n_components', 0),
            model.get('layers', 0), model.get('width', 0), -float(model.get('alpha', 0)),
            -float(model.get('alpha_ratio', 0)), -float(model.get('l1_ratio', 0)))
