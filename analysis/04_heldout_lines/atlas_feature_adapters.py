"""Dataset-only expression and outcome bindings for the two public cohorts."""
from atlas_common import *


def feature_state(X, kind):
    if kind == 'canola_log2_rpkm':
        x = np.asarray(X, float)
        st = rc.feature_fit(x, 'array')
        st['keep'] &= (x > 0).mean(0) >= .5
        return st
    if kind == 'amp_fpkm':
        raw = np.asarray(X, float)
        prekeep = (raw >= 1).mean(0) >= .10
        columns = np.flatnonzero(prekeep)
        # Exact task-4 FeatureTransform after its raw-FPKM prefilter.
        transformed = r4.cc.FeatureTransform('T').fit(np.log2(raw[:, columns] + 1))
        mean, scale = np.zeros(raw.shape[1]), np.ones(raw.shape[1])
        keep = np.zeros(raw.shape[1], bool)
        mean[columns], scale[columns] = transformed.mean, transformed.scale
        keep[columns] = transformed.keep
        return dict(mean=mean, scale=scale, keep=keep)
    if kind == 'tmm_log2':
        x = np.asarray(X, float)
        mean, sd = x.mean(0), x.std(0)
        return dict(mean=mean, scale=np.where(sd > 1e-6, sd, 1),
                    keep=(sd > 1e-6) & ((x > 1).mean(0) >= .5))
    return rc.feature_fit(X, kind)


def feature_values(D, rows, columns):
    x = np.asarray(D['X'][np.ix_(rows, columns)], float)
    return np.log2(x + 1) if D['x_kind'] == 'amp_fpkm' else x


def labels(D, j):
    if D['name'] not in NEW_DATASETS:
        raise RuntimeError('This analysis reuses stored old-cohort predictions; old-cohort refits are not authorized')
    y = np.asarray(D['Y'][:, j], float)
    return lambda a, b: (y[a], y[b])
