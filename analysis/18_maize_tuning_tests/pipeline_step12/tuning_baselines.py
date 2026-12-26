"""step12 old-grid baselines, with fixed solvers and effective 7 x 6 rows.

No output files are written. Returned inner_oof for a stack is the fitted meta
model applied to its base-model OOF matrix, as in the inherited algorithm; it
is not a second cross-fit of the meta learner. Components are also returned so
downstream nested combination code can perform that additional cross-fit.
"""
from __future__ import annotations

import hashlib
import time

import numpy as np

from tuning_data import LEAF_TARGETS, KERNEL_TARGETS, assert_disjoint, row_hash


FE_TARGET = 'log2(Oleic/Linoleic)'
FE_THRESHOLD = 4.155e-6


def _positions(train, rows):
    lookup = {int(r): i for i, r in enumerate(train)}
    assert all(int(r) in lookup for r in rows), 'Inner row absent from outer training'
    return np.asarray([lookup[int(r)] for r in rows], int)


def _inner_positions(data, outer, *, extended=False):
    inner, scopes = [], []
    for index in range(6):
        f = data.fold(outer['tissue'], outer['target'], outer['scheme'], outer['outer_fold'],
                      inner_fold=index, genotype_extended=extended)
        assert_disjoint(f['train_rows'], f['eval_rows'], outer['outer_test_rows'], inner=True)
        a, b = _positions(outer['train_rows'], f['train_rows']), _positions(outer['train_rows'], f['eval_rows'])
        assert len(a) > 1 and len(b) > 0
        inner.append((a, b))
        scopes.append(dict(inner_fold=index, training_rows_sha256=row_hash(f['train_rows']),
                           validation_rows_sha256=row_hash(f['eval_rows']), n_train=len(a), n_valid=len(b)))
    valid_rows = np.concatenate([outer['train_rows'][b] for _, b in inner])
    assert len(np.unique(valid_rows)) == len(valid_rows), 'Inner validation repeats a row'
    assert np.array_equal(np.sort(valid_rows), np.sort(outer['core_train_rows'])), 'Incomplete core OOF coverage'
    return inner, scopes


def _stack(rt, components, truth, *, names):
    io = np.column_stack([x['inner_oof'] for x in components])
    po = np.column_stack([x['pred'] for x in components])
    assert np.isfinite(io).all() and np.isfinite(po).all()
    finite = np.isfinite(truth)
    assert finite.sum() >= 2
    # This is exactly r4.stack.nnls_intercept, also equivalent to km.nnls_stack.
    intercept, weights = rt.stack.nnls_intercept(io[finite], truth[finite])
    return dict(pred=intercept + po @ weights, inner_oof=intercept + io @ weights,
                selections=dict(intercept=float(intercept), weights=weights.tolist(), components=list(names)),
                inner_oof_scope='base OOF predictions with meta fit on all outer-training OOF rows')


def fit_leaf_components(rt, K, core, extended, inner_core, inner_extended, inner_label_fn):
    """Array-level adapter also used for an independent old-five-fold G2 check."""
    T = rt.lc.fit_nested(core['train_rows'], core['eval_rows'], core['y_train'][:, None], inner_core,
                         rt.lc.t_kernels, (0,), rt.cc.ALPHAS, inner_label_fn=inner_label_fn, tie='T')
    base_positions = _positions(extended['train_rows'], core['train_rows'])
    components = {'ridge_full_T': dict(pred=T['pred'][:, 0], inner_oof=T['oof'][:, 0],
                                      selections=T['selections'])}
    builder = lambda a, b, cf: rt.lc.grm_kernels(K, a, b, cf)
    for name, config in [('GE4_gblup_ext', (0.,)), ('GE5_rkhs_ext', (.25, .5, 1., 2., 4.))]:
        result = rt.lc.fit_nested(extended['train_rows'], extended['eval_rows'], extended['y_train'][:, None],
                                  inner_extended, builder, config, rt.r4.FINE_ALPHAS, tie='G')
        components[name] = dict(pred=result['pred'][:, 0], inner_oof=result['oof'][base_positions, 0],
                                selections=result['selections'])
    models = {}
    for name, members in [('Reduced_T_Gext_oldgrid', list(components)),
                          ('Reduced_Gext_only_oldgrid', ['GE4_gblup_ext', 'GE5_rkhs_ext'])]:
        models[name] = _stack(rt, [components[k] for k in members], core['y_train'], names=members)
    return models, components


def fit_kernel_components(rt, K, fold, inner):
    """Fixed GBLUP/RKHS old-grid math, with no evaluation labels supplied."""
    result = rt.km.fit_g(K, fold['train_rows'], fold['eval_rows'], fold['y_train'][:, None], inner)
    components = {}
    for j, name in enumerate(('GBLUP', 'RKHS')):
        components[name] = dict(pred=result['pred'][:, 0, j], inner_oof=result['inner_oof'][:, 0, j],
                                selections=result['selections'][j])
    models = {'G_stack_oldgrid': _stack(rt, list(components.values()), fold['y_train'], names=list(components))}
    return models, components


class _MappedGenotypes:
    """Tissue-local indexing into the shared 1428-row read-only genotype mmap."""
    def __init__(self, data, tissue):
        self.array = data.G
        self.rows = data.genotype_rows[tissue]
        self.shape = (len(self.rows), self.array.shape[1])

    def __getitem__(self, index):
        if isinstance(index, tuple):
            rows, columns = index
            return self.array[self.rows[rows], columns]
        return self.array[self.rows[index]]


def _fe_modules(data):
    if not hasattr(data, '_tuning_baseline_fe_modules'):
        fe = data.rt.extract('tuning_baseline_frozen_fe',
            data.project/'reports/step11_20261025/kernel_loci/scripts/fe_models.py',
            ['fe_grid', 'row_hash', 'clump'])
        gwas = data.rt.extract('tuning_baseline_frozen_gwas', data.data/'meta/step7/step7_common.py',
                               ['lmm_null', 'gls_scan'])
        data._tuning_baseline_fe_modules = fe, gwas
    return data._tuning_baseline_fe_modules


def fit_kernel_fe(data, fold, inner, components):
    """step11 adopted FE panel, fixed p threshold and old alpha grid.

    GWAS/MAF/clumping are repeated on each actual inner fit set. The response is
    the fixed outer L1 vector subset to those rows, matching step11 exactly.
    """
    fe, gwas = _fe_modules(data)
    rt, K, G = data.rt, data.K['kernel'], _MappedGenotypes(data, 'kernel')
    train, test, y = fold['train_rows'], fold['eval_rows'], fold['y_train']
    chrom, pos = np.asarray(data.chrom_pos).T
    scans = []

    def discover(rows, yy, scope):
        tick = time.monotonic()
        finite = np.isfinite(yy)
        effective, truth = rows[finite], yy[finite]
        assert_disjoint(effective, test, fold['outer_test_rows'])
        raw = np.asarray(G[effective], dtype=np.float32)
        freq = np.nanmean(raw, axis=0) / 2
        keep = np.flatnonzero(np.minimum(freq, 1-freq) >= .05)
        subK = K[np.ix_(effective, effective)]
        X = np.ones((len(effective), 1))
        null = gwas.lmm_null(truth, subK, X)
        assert null['mask'].all() and null['n'] == len(effective)
        partial = gwas.gls_scan(truth, raw[:, keep], subK, X, null=null)
        scan = {name: np.full(G.shape[1], np.nan) for name in partial}
        for name in partial:
            scan[name][keep] = partial[name]
        leads = fe.clump(scan, G, effective, chrom, pos, FE_THRESHOLD)
        scans.append(dict(scope=scope, fit_rows_sha256=row_hash(effective),
                          gwas_rows_sha256=row_hash(effective), n_fit=len(effective),
                          n_maf_pass=len(keep), h2=float(null['h2']),
                          y_sha256=hashlib.sha256(np.ascontiguousarray(truth).tobytes()).hexdigest(),
                          marker_indices=leads, markers=data.marker_names[leads].tolist(),
                          pvalues=scan['p'][leads].tolist(), threshold=FE_THRESHOLD,
                          seconds=time.monotonic()-tick, label_scope='outer L1 subset'))
        return leads

    oof = np.full((len(rt.km.G_ALPHAS), len(train)), np.nan)
    for i, (itr, iva) in enumerate(inner):
        assert_disjoint(train[itr], train[iva], fold['outer_test_rows'], inner=True)
        leads = discover(train[itr], y[itr], f'inner{i}')
        oof[:, iva] = fe.fe_grid(rt.km, K, train[itr], train[iva], y[itr], G, leads, rt.km.G_ALPHAS)
    assert np.isfinite(oof).all(), 'Incomplete FE inner OOF matrix'
    valid = np.isfinite(y)
    losses = np.mean((oof[:, valid] - y[None, valid])**2, axis=1)
    ai = min(range(len(losses)), key=lambda i: (losses[i], -rt.km.G_ALPHAS[i]))
    alpha = float(rt.km.G_ALPHAS[ai])
    leads = discover(train, y, 'outer')
    prediction = fe.fe_grid(rt.km, K, train, test, y, G, leads, [alpha])[0]
    component = dict(pred=prediction, inner_oof=oof[ai],
                     selections=dict(alpha=alpha, inner_mse=float(losses[ai]), outer_leads=leads,
                                     threshold=FE_THRESHOLD, scans=scans))
    names = ['GBLUP', 'RKHS', 'GBLUP_FE']
    model = _stack(rt, [components['GBLUP'], components['RKHS'], component], y, names=names)
    model['selections']['FE'] = component['selections']
    return model, component


def run_baseline(data, tissue, target, scheme, outer_fold):
    """Return old-grid models and aligned base OOF components for one outer fold.

    Keys: eval_rows/eval_ids/y_eval, core_train_rows/core_train_ids/core_y_train,
    models[name]={pred,inner_oof,selections}, components[name]=same, audit.
    All model OOF vectors align to core_train_rows. All test vectors align to
    eval_rows. Evaluation L1 is exactly the shared step12Data.fold contract.
    """
    tick = time.monotonic()
    expected = LEAF_TARGETS if tissue == 'leaf' else KERNEL_TARGETS
    if tissue not in ('leaf', 'kernel') or target not in expected:
        raise ValueError('Unsupported baseline tissue/target')
    base = data.fold(tissue, target, scheme, outer_fold)
    inner, core_scopes = _inner_positions(data, base)
    if tissue == 'leaf':
        extended = data.fold(tissue, target, scheme, outer_fold, genotype_extended=True)
        assert np.array_equal(base['eval_rows'], extended['eval_rows'])
        assert np.array_equal(base['y_eval'], extended['y_eval'])
        inner_ext, ext_scopes = _inner_positions(data, extended, extended=True)
        label_function = data.cc.order_residual_labels(data.leaf_raw[target], data.leaf_order)

        def inner_labels(train, evaluation):
            a, b = label_function(train, evaluation)
            return a[train, None], b[evaluation, None]

        models, components = fit_leaf_components(data.rt, data.K['leaf'], base, extended,
                                                 inner, inner_ext, inner_labels)
    else:
        ext_scopes = []
        models, components = fit_kernel_components(data.rt, data.K['kernel'], base, inner)
        if target == FE_TARGET:
            model, component = fit_kernel_fe(data, base, inner, components)
            models['G_stack_FE_oldgrid'] = model
            components['GBLUP_FE'] = component
    for name, model in {**models, **components}.items():
        assert model['pred'].shape == base['y_eval'].shape, name
        assert model['inner_oof'].shape == base['y_train'].shape, name
        assert np.isfinite(model['pred']).all() and np.isfinite(model['inner_oof']).all(), name
    return dict(tissue=tissue, target=target, scheme=scheme, outer_fold=int(outer_fold),
                eval_rows=base['eval_rows'], eval_ids=base['eval_ids'], y_eval=base['y_eval'],
                core_train_rows=base['train_rows'], core_train_ids=base['train_ids'], core_y_train=base['y_train'],
                models=models, components=components,
                audit=dict(seconds=time.monotonic()-tick, partition='effective 7 x 6 seed 20261028',
                           evaluation_labels='shared step12Data L1; byte-identical to fold y_eval',
                           T_tuning_labels='inner fit only; selected OOF fits use outer L1, fixed rule',
                           G_tuning_labels='outer L1 subset, fixed rule',
                           core_inner_scopes=core_scopes, extended_inner_scopes=ext_scopes,
                           training_rows_sha256=row_hash(base['train_rows']),
                           evaluation_rows_sha256=row_hash(base['eval_rows']),
                           frozen_math=True, shared_runtime_caches_unchanged=True))
